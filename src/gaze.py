"""H3 – Göz teması ve baş hareketi modülü (MediaPipe Tasks API, FaceLandmarker).

Ders konusu: MediaPipe yüz + göz bebeği (iris) noktaları -> göz teması, baş hareketi.

Kare başına:
  * Göz bebeği oranları: iris merkezinin göz köşeleri arasındaki konumu (yatay) ve
    üst/alt göz kapağı arasındaki konumu (dikey). 0.5 = ortada.
  * Göz açıklık oranı (EAR): göz kırpma karelerini ayırmak için.
  * Baş pozu: facial_transformation_matrix'ten yaw / pitch / roll (derece).
  * Kameraya bakıyor mu: kalibrasyon dosyası (models/gaze_calib.json) varsa baş + göz
    açılarının doğrusal birleşimiyle, yoksa baş açısı ve göz oranı için ayrı eşiklerle.

Eski mp.solutions API'si kullanılmaz.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass

os.environ.setdefault("GLOG_minloglevel", "2")       # MediaPipe / LiteRT günlüklerini azalt
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "face_landmarker.task")
CALIB_PATH = os.path.join(ROOT, "models", "gaze_calib.json")

# MediaPipe 478 nokta indeksleri. "Görüntü solu" = kişinin sağ gözü.
EYES = {
    # iris merkezi, köşe (görüntü solu), köşe (görüntü sağı), üst kapak, alt kapak
    "img_left":  {"iris": 468, "c1": 33,  "c2": 133, "top": 159, "bot": 145},
    "img_right": {"iris": 473, "c1": 362, "c2": 263, "top": 386, "bot": 374},
}
# Kayıt için seçilen blendshape'ler (H4'te gülümseme karşılaştırması için de kullanılacak)
BLENDSHAPES = ("eyeBlinkLeft", "eyeBlinkRight", "eyeLookInLeft", "eyeLookOutLeft",
               "eyeLookInRight", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookDownLeft",
               "eyeLookUpRight", "eyeLookDownRight", "mouthSmileLeft", "mouthSmileRight")
# Kalibrasyonda kullanılan göz yönü katsayıları (MediaPipe blendshape)
EYE_LOOK = tuple(b for b in BLENDSHAPES if b.startswith("eyeLook"))


@dataclass
class GazeConfig:
    # Kalibrasyonsuz karar (güvenli varsayılanlar)
    yaw_tol: float = 20.0         # derece
    pitch_tol: float = 20.0
    eye_h_tol: float = 0.12       # |oran - 0.5|
    eye_v_tol: float = 0.20
    # Kalibrasyonlu karar: tahmini bakış açısının kameraya uzaklığı
    gaze_tol_deg: float = 12.0
    # Göz kırpma
    ear_blink: float = 0.18
    # Baş hareketi raporu
    head_turn_deg: float = 25.0


def _rot_to_euler(R: np.ndarray):
    """3x3 dönüş matrisinden (pitch, yaw, roll) derece. Eksen: x sağ, y aşağı/yukarı, z kameraya."""
    sy = math.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0
    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def _eye_metrics(pts: np.ndarray, idx: dict):
    """Bir göz için (yatay oran, dikey oran, EAR). pts piksel koordinatlı (N, 2)."""
    iris, c1, c2 = pts[idx["iris"]], pts[idx["c1"]], pts[idx["c2"]]
    top, bot = pts[idx["top"]], pts[idx["bot"]]
    axis = c2 - c1
    width = float(np.linalg.norm(axis)) + 1e-6
    h = float(np.dot(iris - c1, axis) / (width ** 2))
    # Dikey: göz eksenine dik doğrultuda üst kapaktan alt kapağa
    normal = np.array([-axis[1], axis[0]]) / width
    t_top, t_bot, t_iris = (float(np.dot(p - c1, normal)) for p in (top, bot, iris))
    span = t_bot - t_top
    v = (t_iris - t_top) / span if abs(span) > 1e-6 else 0.5
    ear = abs(span) / width
    return h, v, ear


def load_calibration(path: str = CALIB_PATH):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def gaze_angles(row: dict, calib: dict):
    """Kalibrasyon katsayılarıyla tahmini bakış açısı (yatay, dikey), derece.

    Basit model: gaze_h = a_h * yaw + b_h * (eye_h - 0.5) + c_h  (dikey için pitch, eye_v)
    Genişletilmiş model (calib'de "ozellik_h" varsa): ağırlıklı toplam
        gaze_h = Σ w_i * özellik_i + sabit, özellikler: yaw, eye_h, eyeLook* katsayıları
    0, 0 = kameraya bakıyor.
    """
    if "ozellik_h" in calib:
        def lin(feats, w):
            return sum(wi * (row[f] - 0.5 if f in ("eye_h", "eye_v") else row[f])
                       for f, wi in zip(feats, w[:-1])) + w[-1]
        return lin(calib["ozellik_h"], calib["w_h"]), lin(calib["ozellik_v"], calib["w_v"])
    gh = calib["a_h"] * row["yaw"] + calib["b_h"] * (row["eye_h"] - 0.5) + calib["c_h"]
    gv = calib["a_v"] * row["pitch"] + calib["b_v"] * (row["eye_v"] - 0.5) + calib["c_v"]
    return gh, gv


def decide_looking(row: dict, cfg: GazeConfig, calib: dict | None):
    """1 = kameraya bakıyor, 0 = bakmıyor, NaN = karar verilemez (yüz yok / göz kırpma)."""
    if not row.get("face_found") or row.get("blink"):
        return float("nan")
    if calib:
        gh, gv = gaze_angles(row, calib)
        row["gaze_h"], row["gaze_v"] = gh, gv
        return float(math.hypot(gh, gv) <= cfg.gaze_tol_deg)
    ok = (abs(row["yaw"]) <= cfg.yaw_tol and abs(row["pitch"]) <= cfg.pitch_tol and
          abs(row["eye_h"] - 0.5) <= cfg.eye_h_tol and abs(row["eye_v"] - 0.5) <= cfg.eye_v_tol)
    return float(ok)


class GazeAnalyzer:
    """FaceLandmarker'ı bir kez yükler; analyze(kare) ile kare başına ölçüm döndürür."""

    def __init__(self, model_path: str = MODEL_PATH, cfg: GazeConfig | None = None,
                 calib_path: str = CALIB_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"{model_path} yok. MediaPipe face_landmarker.task modelini models/ klasörüne koyun.")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self.cfg = cfg or GazeConfig()
        self.calib = load_calibration(calib_path)

    def close(self):
        self._lm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def analyze(self, frame_bgr: np.ndarray) -> dict:
        H, W = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        row = {"face_found": 0, "yaw": np.nan, "pitch": np.nan, "roll": np.nan,
               "eye_h": np.nan, "eye_v": np.nan, "ear": np.nan, "blink": 0,
               "gaze_h": np.nan, "gaze_v": np.nan}
        row.update({b: np.nan for b in BLENDSHAPES})
        if not res.face_landmarks:
            row["kameraya_bakiyor"] = np.nan
            return row

        lms = res.face_landmarks[0]
        pts = np.array([[p.x * W, p.y * H] for p in lms], dtype=np.float64)
        row["face_found"] = 1
        row["landmarks"] = pts  # çizim / hata ayıklama için (CSV'ye yazılmaz)
        hs, vs, ears = zip(*(_eye_metrics(pts, idx) for idx in EYES.values()))
        row["eye_h"], row["eye_v"], row["ear"] = float(np.mean(hs)), float(np.mean(vs)), float(np.mean(ears))
        row["blink"] = int(row["ear"] < self.cfg.ear_blink)
        if res.facial_transformation_matrixes:
            M = np.asarray(res.facial_transformation_matrixes[0])
            row["pitch"], row["yaw"], row["roll"] = _rot_to_euler(M[:3, :3])
        if res.face_blendshapes:
            scores = {c.category_name: c.score for c in res.face_blendshapes[0]}
            for b in BLENDSHAPES:
                row[b] = float(scores.get(b, np.nan))
        if np.isnan(row["yaw"]):
            row["kameraya_bakiyor"] = np.nan
        else:
            row["kameraya_bakiyor"] = decide_looking(row, self.cfg, self.calib)
        return row


def draw_gaze(frame_bgr: np.ndarray, row: dict) -> np.ndarray:
    """İris ve göz köşelerini, baş açılarını ve kararı kare üzerine çizer."""
    out = frame_bgr.copy()
    pts = row.get("landmarks")
    if pts is None:
        return out
    for idx in EYES.values():
        for k in ("c1", "c2", "top", "bot"):
            cv2.circle(out, tuple(int(v) for v in pts[idx[k]]), 2, (255, 200, 0), -1)
        cv2.circle(out, tuple(int(v) for v in pts[idx["iris"]]), 3, (0, 0, 255), -1)
    look = row.get("kameraya_bakiyor")
    txt = ("Kameraya bakiyor" if look == 1 else "Kameraya bakmiyor" if look == 0 else "Karar yok")
    txt += f" | yaw {row['yaw']:+.0f} pitch {row['pitch']:+.0f} | goz {row['eye_h']:.2f}/{row['eye_v']:.2f}"
    y = out.shape[0] - 15
    cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 220, 0) if look == 1 else (0, 140, 255), 1, cv2.LINE_AA)
    return out
