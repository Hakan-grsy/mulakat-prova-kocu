"""Görüntü iyileştirme – klasik ders yöntemleri.

Ders konularıyla eşleşme:
  * Ders 5 – yoğunluk dönüşümleri : gama (kuvvet) dönüşümü, doğrusal kontrast germe
  * Ders 6 – histogram eşitleme    : global eşitleme ve CLAHE (quality.enhance_low_light)
  * Ders 7 – konvolüsyon           : keskinleştirme maskesi (unsharp masking)
  * Ders 8 – filtreleme            : Gauss ve medyan filtresiyle gürültü giderme,
                                     Gauss ile yüz anonimleştirme
Hepsi yalnızca parlaklık (YCrCb'nin Y) kanalına uygulanır; ten rengi bozulmaz.

Bu iyileştirmeler adaya gösterilen videoyu değiştirmek için değil, analiz modellerine
(MediaPipe, ifade CNN'i) daha okunabilir kare vermek için kullanılır.
"""
from __future__ import annotations

import cv2
import numpy as np

from quality import enhance_low_light


def _on_y(frame_bgr: np.ndarray, fn) -> np.ndarray:
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y = fn(y)
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)


# --- Ders 5: yoğunluk dönüşümleri -------------------------------------------------

def gamma_lut(gamma: float) -> np.ndarray:
    """s = 255 * (r/255)^gamma. gamma < 1 karanlık bölgeleri açar."""
    r = np.arange(256) / 255.0
    return np.clip(255 * r ** gamma, 0, 255).astype(np.uint8)


def gamma_correct(frame_bgr: np.ndarray, gamma: float | None = None,
                  target_mean: float = 120.0) -> np.ndarray:
    """Gama dönüşümü. gamma verilmezse ortalama parlaklığı target_mean'e taşıyan
    gama seçilir: (m/255)^g = target/255  ->  g = log(target/255) / log(m/255)."""
    def fn(y):
        g = gamma
        if g is None:
            m = float(np.clip(y.mean(), 1, 254))
            g = float(np.clip(np.log(target_mean / 255) / np.log(m / 255), 0.25, 2.5))
        return cv2.LUT(y, gamma_lut(g))
    return _on_y(frame_bgr, fn)


def contrast_stretch(frame_bgr: np.ndarray, low_pct: float = 1.0,
                     high_pct: float = 99.0) -> np.ndarray:
    """Doğrusal (min-maks) kontrast germe. Uç değerlere dayanıklı olsun diye
    min/maks yerine %1 ve %99 yüzdelikleri kullanılır."""
    def fn(y):
        lo, hi = np.percentile(y, [low_pct, high_pct])
        if hi - lo < 1:
            return y
        return np.clip((y.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return _on_y(frame_bgr, fn)


# --- Ders 8: gürültü giderme ------------------------------------------------------

def denoise(frame_bgr: np.ndarray, method: str = "gauss", k: int = 3) -> np.ndarray:
    """Gauss (genel gürültü) veya medyan (tuz-biber gürültüsü) filtresi."""
    if method == "median":
        return cv2.medianBlur(frame_bgr, k)
    return cv2.GaussianBlur(frame_bgr, (k, k), 0)


# --- Ders 7: keskinleştirme -------------------------------------------------------

def unsharp_mask(frame_bgr: np.ndarray, amount: float = 1.0, sigma: float = 2.0,
                 threshold: int = 2) -> np.ndarray:
    """Keskinleştirme maskesi: g = f + amount * (f - Gauss(f)).

    f - Gauss(f) görüntünün yüksek frekanslı kısmıdır (kenarlar). Küçük farklar
    (threshold altı) gürültü sayılıp güçlendirilmez.
    """
    def fn(y):
        yf = y.astype(np.float32)
        blur = cv2.GaussianBlur(yf, (0, 0), sigma)
        detail = yf - blur
        detail[np.abs(detail) < threshold] = 0
        return np.clip(yf + amount * detail, 0, 255).astype(np.uint8)
    return _on_y(frame_bgr, fn)


def sharpen_kernel(frame_bgr: np.ndarray) -> np.ndarray:
    """Derste gösterilen 3x3 keskinleştirme maskesiyle konvolüsyon."""
    k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
    return _on_y(frame_bgr, lambda y: cv2.filter2D(y, -1, k))


# --- Otomatik seçim ---------------------------------------------------------------

def auto_enhance(frame_bgr: np.ndarray, codes) -> tuple[np.ndarray, str]:
    """Kalite modülünün uyarı kodlarına göre iyileştirme uygular.

    DARK / BACKLIGHT -> CLAHE + gama (yüzü aydınlat)
    BLUR             -> Gauss ile hafif gürültü giderme + keskinleştirme maskesi
    Döndürür: (iyileştirilmiş kare, uygulanan adımlar "clahe+gama+keskin" gibi)
    """
    codes = set(codes or [])
    steps = []
    out = frame_bgr
    if codes & {"DARK", "BACKLIGHT"}:
        out = enhance_low_light(out, "clahe")
        out = gamma_correct(out)
        steps += ["clahe", "gama"]
    if "BLUR" in codes:
        out = unsharp_mask(denoise(out, "gauss", 3), amount=1.5, sigma=2.0)
        steps.append("keskin")
    return out, "+".join(steps)


# --- Ders 8 + 12: anonimleştirme --------------------------------------------------

def anonymize_face(frame_bgr: np.ndarray, face, k_frac: float = 0.5) -> np.ndarray:
    """Yüz kutusunu güçlü Gauss bulanıklığıyla gizler (paylaşılan örnek görseller için)."""
    if face is None:
        return frame_bgr
    x, y, w, h = (int(v) for v in face)
    out = frame_bgr.copy()
    roi = out[y:y + h, x:x + w]
    if roi.size == 0:
        return out
    k = max(3, int(min(w, h) * k_frac) | 1)
    out[y:y + h, x:x + w] = cv2.GaussianBlur(roi, (k, k), 0)
    return out
