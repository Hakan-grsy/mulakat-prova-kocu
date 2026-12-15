"""H3 – Klasik yöntemle göz ve göz bebeği tespiti (MediaPipe ile karşılaştırma için).

Ders konularıyla eşleşme:
  * Ders 12 Haar Cascade : yüz kutusunun üst kısmında haarcascade_eye ile göz tespiti
                           (derste "yüz içinde göz tespiti" uygulaması)
  * Ders 6  histogram    : göz bölgesinde histogram eşitleme
  * Ders 8  filtreleme   : Gauss ile yumuşatma
  * Ders 10 Otsu         : koyu bölgenin (iris + göz bebeği) eşiklenmesi
  * Ders 11 morfoloji    : açma (kirpikleri sil) + kapama (ışık yansımasını doldur)

Çıktı: göz bebeğinin göz kutusu içindeki yatay/dikey konumu (0.5 = ortada) ve buna
göre basit bir "kameraya bakıyor" kararı. MediaPipe'ın derin öğrenme tabanlı iris
noktalarıyla aynı karelerde karşılaştırılır (tools/h3_accuracy.py).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EYE_CASCADE = "haarcascade_eye.xml"


@dataclass
class EyeConfig:
    roi_top: float = 0.15        # gözler yüz kutusunun %15-%60 yüksekliği arasında aranır
    roi_bottom: float = 0.60
    scale: float = 1.1
    neighbors: int = 5
    face_width: int = 240        # göz araması bu genişliğe ölçeklenmiş yüzde yapılır
    min_rel: float = 0.12        # en küçük göz = yüz genişliğinin %12'si
    brow_cut: float = 0.25       # göz kutusunun üst %25'i (kaş) göz bebeği aramasına girmez
    look_tol_h: float = 0.12     # |göz bebeği yatay - 0.5| bu değerin altındaysa kameraya bakıyor


def load_eye_cascade() -> cv2.CascadeClassifier:
    paths = []
    if hasattr(cv2, "data"):
        paths.append(os.path.join(cv2.data.haarcascades, EYE_CASCADE))
    paths.append(os.path.join(ROOT, "models", EYE_CASCADE))
    for p in paths:
        if os.path.exists(p):
            c = cv2.CascadeClassifier(p)
            if not c.empty():
                return c
    raise FileNotFoundError(f"{EYE_CASCADE} bulunamadı. models/ klasörüne koyun.")


def detect_eyes(gray: np.ndarray, face, cascade, cfg: EyeConfig | None = None):
    """Yüz kutusu içinde en fazla 2 göz kutusu (görüntü koordinatlarında), soldan sağa."""
    cfg = cfg or EyeConfig()
    x, y, w, h = face
    y0, y1 = y + int(h * cfg.roi_top), y + int(h * cfg.roi_bottom)
    roi = gray[y0:y1, x:x + w]
    if roi.size == 0:
        return []
    # Yüz sabit genişliğe ölçeklenir: küçük yüzlerde gözler Haar'ın 20x20 penceresinin
    # altında kalmasın, büyük yüzlerde gereksiz hesap olmasın.
    s = cfg.face_width / w
    roi = cv2.equalizeHist(cv2.resize(roi, (cfg.face_width, max(1, int(roi.shape[0] * s))),
                                      interpolation=cv2.INTER_LINEAR))
    W = cfg.face_width
    m = max(12, int(W * cfg.min_rel))
    eyes = list(cascade.detectMultiScale(roi, cfg.scale, cfg.neighbors,
                                         minSize=(m, m), maxSize=(W // 2, W // 2)))
    eyes = sorted((tuple(int(v / s) for v in e) for e in eyes), key=lambda e: -e[2] * e[3])
    picked = []
    for ex, ey, ew, eh in eyes:
        cx = ex + ew / 2
        # aynı yarıda ikinci göz olamaz (sol göz – sağ göz)
        if any((cx < w / 2) == (px + pw / 2 < w / 2) for px, _, pw, _ in picked):
            continue
        picked.append((ex, ey, ew, eh))
        if len(picked) == 2:
            break
    return sorted(((ex + x, ey + y0, ew, eh) for ex, ey, ew, eh in picked), key=lambda e: e[0])


def pupil_position(eye_gray: np.ndarray, cfg: EyeConfig | None = None):
    """Göz kutusunda Otsu + morfolojiyle koyu bölgeyi bulur.

    Döndürür: (yatay oran, dikey oran, maske) – oranlar 0..1, bulunamazsa (nan, nan, maske).
    """
    cfg = cfg or EyeConfig()
    h, w = eye_gray.shape
    cut = int(h * cfg.brow_cut)
    g = eye_gray[cut:, :]
    g = cv2.equalizeHist(g)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    _, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = max(3, (w // 12) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se)
    # Kenara yapışık bölgeler (göz kapağı gölgesi, kutu kenarı) genelde göz bebeği değildir
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
    best, best_score = None, 0.0
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.01 * mask.size:
            continue
        touches = (x == 0) + (x + bw >= w) + (y + bh >= mask.shape[0])
        score = area / (1 + 2 * touches)
        if score > best_score:
            best, best_score = i, score
    full = np.zeros((h, w), np.uint8)
    full[cut:, :] = mask
    if best is None:
        return np.nan, np.nan, full
    cx, cy = cents[best]
    return float(cx / w), float((cy + cut) / h), full


class ClassicEyeAnalyzer:
    """Haar göz + Otsu göz bebeği. analyze(gray, face) -> sözlük."""

    def __init__(self, cfg: EyeConfig | None = None):
        self.cfg = cfg or EyeConfig()
        self.cascade = load_eye_cascade()

    def analyze(self, gray: np.ndarray, face) -> dict:
        r = {"haar_goz": 0, "klasik_goz_h": np.nan, "klasik_goz_v": np.nan,
             "klasik_bakiyor": np.nan, "eyes": []}
        if face is None:
            return r
        eyes = detect_eyes(gray, face, self.cascade, self.cfg)
        r["haar_goz"] = len(eyes)
        hs, vs = [], []
        for ex, ey, ew, eh in eyes:
            ph, pv, _ = pupil_position(gray[ey:ey + eh, ex:ex + ew], self.cfg)
            r["eyes"].append(((ex, ey, ew, eh), ph, pv))
            if not np.isnan(ph):
                hs.append(ph)
                vs.append(pv)
        if hs:
            r["klasik_goz_h"] = float(np.mean(hs))
            r["klasik_goz_v"] = float(np.mean(vs))
            # İki göz de bulunduysa karar ver; tek göz genelde baş dönük demektir
            if len(eyes) == 2:
                r["klasik_bakiyor"] = int(abs(r["klasik_goz_h"] - 0.5) <= self.cfg.look_tol_h)
            else:
                r["klasik_bakiyor"] = 0
        return r


def draw_eyes(frame_bgr: np.ndarray, result: dict, scale: float = 1.0) -> np.ndarray:
    out = frame_bgr.copy()
    for (ex, ey, ew, eh), ph, pv in result.get("eyes", []):
        ex, ey, ew, eh = (int(v * scale) for v in (ex, ey, ew, eh))
        cv2.rectangle(out, (ex, ey), (ex + ew, ey + eh), (255, 200, 0), 1)
        if not np.isnan(ph):
            cv2.circle(out, (int(ex + ph * ew), int(ey + pv * eh)), max(2, ew // 10),
                       (0, 0, 255), -1)
    return out
