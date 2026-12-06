"""H2 – Görüntü kalitesi modülü.

Ders konularıyla eşleşme:
  * Histogram / histogram eşitleme -> yüz bölgesinde ışık analizi, düşük ışıkta iyileştirme
  * Laplace filtresi (varyans)     -> netlik ölçümü
  * Haar Cascade                   -> yüz tespiti, kadraj kontrolü

Tek bir kareyi analiz eder; video düzeyindeki işler analyze_video.py içindedir.
Raporlar iç duygu değil, gözlenebilir görüntü özellikleri üzerinedir.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASCADE_NAME = "haarcascade_frontalface_default.xml"


@dataclass
class QualityConfig:
    # --- Işık (yüz bölgesinin gri ton histogramı, 0-255)
    dark_mean: float = 70.0          # yüz ortalaması bunun altındaysa karanlık
    bright_mean: float = 205.0       # yüz ortalaması bunun üstündeyse aşırı parlak
    clipped_ratio: float = 0.12      # yüzde >=250 piksel oranı bunu aşarsa "patlamış"
    backlight_diff: float = 45.0     # arka plan yüzden bu kadar parlaksa "arkadan ışık"
    uneven_diff: float = 40.0        # yüzün sol/sağ yarısı arasındaki fark
    # --- Netlik (Laplace varyansı, yüz 200 px genişliğe ölçeklenerek)
    face_norm_width: int = 200
    blur_var: float = 60.0
    frame_blur_var: float = 25.0     # yüz yoksa tüm karede bulanıklık eşiği
    # --- Kadraj (oranlar kare boyutuna göre)
    face_min_h: float = 0.18         # yüz yüksekliği / kare yüksekliği
    face_max_h: float = 0.60
    center_x: float = 0.50
    center_y: float = 0.42           # Haar kutusu yalnız yüzü kapsar; iyi kadrajda yüz merkezi biraz yukarıdadır
    center_tol_x: float = 0.17
    center_tol_y: float = 0.17
    # --- Haar
    haar_scale: float = 1.1
    haar_neighbors: int = 5
    haar_min_rel: float = 0.10       # en küçük yüz = kare yüksekliğinin %10'u


# Uyarı kodu -> (kategori, kullanıcıya gösterilecek metin)
WARNINGS = {
    "NO_FACE":   ("kadraj", "Yüz bulunamadı"),
    "TOO_SMALL": ("kadraj", "Kameraya çok uzaksın (yüz küçük)"),
    "TOO_LARGE": ("kadraj", "Kameraya çok yakınsın"),
    "OFF_LEFT":  ("kadraj", "Yüz karenin solunda kalıyor"),
    "OFF_RIGHT": ("kadraj", "Yüz karenin sağında kalıyor"),
    "OFF_UP":    ("kadraj", "Yüz karenin çok üstünde"),
    "OFF_DOWN":  ("kadraj", "Yüz karenin çok altında"),
    "DARK":      ("isik", "Yüz bölgesi çok karanlık"),
    "BRIGHT":    ("isik", "Yüz bölgesi aşırı parlak"),
    "BACKLIGHT": ("isik", "Arkadan ışık var: yüz arka plandan karanlık"),
    "UNEVEN_L":  ("isik", "Işık yüzün sol tarafında (görüntüde) yetersiz"),
    "UNEVEN_R":  ("isik", "Işık yüzün sağ tarafında (görüntüde) yetersiz"),
    "BLUR":      ("netlik", "Görüntü bulanık"),
}
CATEGORIES = ("isik", "netlik", "kadraj")


def load_cascade() -> cv2.CascadeClassifier:
    """Haar dosyasını önce OpenCV paketinden, yoksa models/ klasöründen yükler."""
    candidates = []
    if hasattr(cv2, "data"):
        candidates.append(os.path.join(cv2.data.haarcascades, CASCADE_NAME))
    candidates.append(os.path.join(ROOT, "models", CASCADE_NAME))
    for path in candidates:
        if os.path.exists(path):
            cascade = cv2.CascadeClassifier(path)
            if not cascade.empty():
                return cascade
    raise FileNotFoundError(f"{CASCADE_NAME} bulunamadı. models/ klasörüne koyun.")


def detect_face(gray: np.ndarray, cascade: cv2.CascadeClassifier, cfg: QualityConfig):
    """En büyük yüzü (x, y, w, h) döndürür, yoksa None.

    Tespit histogramı eşitlenmiş görüntüde yapılır; karanlık karelerde yüzü
    kaçırmamak için (ölçümler yine orijinal görüntü üzerinden alınır).
    """
    eq = cv2.equalizeHist(gray)
    min_side = max(24, int(gray.shape[0] * cfg.haar_min_rel))
    faces = cascade.detectMultiScale(eq, scaleFactor=cfg.haar_scale,
                                     minNeighbors=cfg.haar_neighbors,
                                     minSize=(min_side, min_side))
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


def laplace_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def analyze_frame(frame_bgr: np.ndarray, cascade: cv2.CascadeClassifier,
                  cfg: QualityConfig | None = None) -> dict:
    """Bir kare için ölçümler + uyarı kodları + kategori bayrakları."""
    cfg = cfg or QualityConfig()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    r = {"face": None, "brightness": np.nan, "brightness_std": np.nan,
         "clipped": np.nan, "bg_brightness": float(gray.mean()),
         "lr_diff": np.nan, "laplace": np.nan,
         "frame_laplace": laplace_var(cv2.resize(gray, (320, int(320 * H / W)))),
         "face_h": np.nan, "dx": np.nan, "dy": np.nan}
    codes: list[str] = []

    face = detect_face(gray, cascade, cfg)
    if face is None:
        # Öncelik: karanlık ve bulanıklık, yüzü bulamamamızın sebebi olabilir.
        # Çok karanlık karede Laplace varyansı zaten düşüktür; o zaman bulanıklık denmez.
        if r["bg_brightness"] < cfg.dark_mean * 0.7:
            codes.append("DARK")
        elif r["frame_laplace"] < cfg.frame_blur_var:
            codes.append("BLUR")
        codes.append("NO_FACE")
    else:
        x, y, w, h = face
        r["face"] = face
        roi = gray[y:y + h, x:x + w]
        # Işık: yüz histogramı
        r["brightness"] = float(roi.mean())
        r["brightness_std"] = float(roi.std())
        r["clipped"] = float((roi >= 250).mean())
        mask = np.ones_like(gray, dtype=bool)
        mask[y:y + h, x:x + w] = False
        r["bg_brightness"] = float(gray[mask].mean()) if mask.any() else r["brightness"]
        left, right = roi[:, : w // 2], roi[:, w // 2:]
        r["lr_diff"] = float(left.mean() - right.mean())
        # Netlik: yüz sabit genişliğe ölçeklenir ki mesafe sonucu etkilemesin
        scale = cfg.face_norm_width / w
        roi_n = cv2.resize(roi, (cfg.face_norm_width, max(1, int(h * scale))))
        r["laplace"] = laplace_var(roi_n)
        # Kadraj
        r["face_h"] = h / H
        r["dx"] = (x + w / 2) / W - cfg.center_x
        r["dy"] = (y + h / 2) / H - cfg.center_y

        if r["brightness"] < cfg.dark_mean:
            codes.append("DARK")
        elif r["brightness"] > cfg.bright_mean or r["clipped"] > cfg.clipped_ratio:
            codes.append("BRIGHT")
        if r["bg_brightness"] - r["brightness"] > cfg.backlight_diff:
            codes.append("BACKLIGHT")
        if r["lr_diff"] < -cfg.uneven_diff:
            codes.append("UNEVEN_L")
        elif r["lr_diff"] > cfg.uneven_diff:
            codes.append("UNEVEN_R")
        if r["laplace"] < cfg.blur_var:
            codes.append("BLUR")
        if r["face_h"] < cfg.face_min_h:
            codes.append("TOO_SMALL")
        elif r["face_h"] > cfg.face_max_h:
            codes.append("TOO_LARGE")
        if r["dx"] < -cfg.center_tol_x:
            codes.append("OFF_LEFT")
        elif r["dx"] > cfg.center_tol_x:
            codes.append("OFF_RIGHT")
        if r["dy"] < -cfg.center_tol_y:
            codes.append("OFF_UP")
        elif r["dy"] > cfg.center_tol_y:
            codes.append("OFF_DOWN")

    r["codes"] = codes
    for cat in CATEGORIES:
        r[f"{cat}_sorun"] = int(any(WARNINGS[c][0] == cat for c in codes))
    return r


def enhance_low_light(frame_bgr: np.ndarray, method: str = "equalize") -> np.ndarray:
    """Düşük ışıkta iyileştirme: YCrCb'nin parlaklık (Y) kanalına histogram eşitleme.

    Renk kanallarına dokunulmadığı için ten rengi bozulmaz.
    method="clahe" ile yerel (uyarlamalı) eşitleme kullanılır.
    """
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    if method == "clahe":
        y = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(y)
    else:
        y = cv2.equalizeHist(y)
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)


def draw_overlay(frame_bgr: np.ndarray, result: dict) -> np.ndarray:
    """Kare üzerine yüz kutusu ve uyarıları çizer (örnek kareler ve canlı önizleme için)."""
    out = frame_bgr.copy()
    if result["face"] is not None:
        x, y, w, h = result["face"]
        color = (0, 200, 0) if not result["codes"] else (0, 165, 255)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
    msgs = [ascii_tr(WARNINGS[c][1]) for c in result["codes"]] or ["Goruntu kalitesi iyi"]
    for i, m in enumerate(msgs):
        cv2.putText(out, m, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, m, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


_TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def ascii_tr(s: str) -> str:
    """cv2.putText Türkçe karakter çizemez; ASCII karşılıklarına çevirir."""
    return s.translate(_TR)
