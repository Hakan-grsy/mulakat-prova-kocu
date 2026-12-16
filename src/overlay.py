"""Canlı takip görüntüsü: bir karede bütün modüllerin ne gördüğünü üst üste çizer.

Çizilenler (renkler kare altındaki açıklamada da yazar):
  * Yeşil / turuncu kutu  – Haar Cascade yüz (turuncu: kalite uyarısı var)
  * Mavi kutu + kırmızı nokta – Haar göz + Otsu ile bulunan göz bebeği (klasik yöntem)
  * Sarı çizgi + pembe halka – MediaPipe göz konturu ve iris; beyaz noktalar yüz ovali, dudaklar
  * Mor noktalar / çizgi – YOLO26-pose: burun, gözler, kulaklar, omuzlar ve omuz çizgisi
  * Üst satırlar – görüntü kalitesi uyarıları; alt panel – göz teması, baş açısı, ifade

OpenCV putText Türkçe karakter çizemediği için yazılar PIL ile basılır (font yoksa ASCII'ye düşer).
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from quality import WARNINGS, ascii_tr

# MediaPipe yüz noktası indeksleri
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
             377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
EYE_RINGS = [[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
             [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
IRIS = [(468, 469), (473, 474)]           # (merkez, halkadaki bir nokta)

C_FACE_OK, C_FACE_WARN = (60, 200, 60), (0, 165, 255)
C_HAAR_EYE, C_PUPIL = (255, 170, 0), (0, 0, 255)
C_MP_EYE, C_IRIS, C_MP = (0, 220, 255), (200, 80, 255), (235, 235, 235)
C_YOLO = (200, 60, 200)
GRUP_TR = {"gulumseme": "gülümseme", "notr": "nötr", "gergin": "gergin ifade"}

_FONT_CACHE: dict = {}


def _font(size: int):
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    font = None
    try:
        from PIL import ImageFont
        for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf", "Arial.ttf"):
            for d in ("C:/Windows/Fonts", "/usr/share/fonts/truetype/dejavu", "/Library/Fonts", ""):
                path = os.path.join(d, name) if d else name
                try:
                    font = ImageFont.truetype(path, size)
                    break
                except OSError:
                    continue
            if font:
                break
    except ImportError:
        pass
    _FONT_CACHE[size] = font
    return font


def _texts(img: np.ndarray, items) -> np.ndarray:
    """items: [(metin, (x, y), BGR renk, boyut)]. Gölgeli yazı basar."""
    if not items:
        return img
    font0 = _font(16)
    if font0 is None:                                   # PIL / font yoksa OpenCV + ASCII
        for text, (x, y), col, size in items:
            sc = size / 30
            cv2.putText(img, ascii_tr(text), (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, ascii_tr(text), (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, sc, col, 1, cv2.LINE_AA)
        return img
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    for text, (x, y), col, size in items:
        f = _font(size)
        rgb = (col[2], col[1], col[0])
        dr.text((x, y), text, font=f, fill=rgb, stroke_width=max(1, size // 9), stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def annotate(frame_bgr: np.ndarray, info: dict, max_width: int = 960) -> np.ndarray:
    """info anahtarları (hepsi isteğe bağlı): t, face, codes, eyes, landmarks, kameraya_bakiyor,
    blink, yaw, pitch, yolo_kutu, yolo_kp, yolo_kisi, omuz_egim, ifade_grup, p_gulumseme,
    iyilestirme. Koordinatlar orijinal kareye göredir; çıktı en fazla max_width genişliğindedir."""
    H, W = frame_bgr.shape[:2]
    s = min(1.0, max_width / W)
    out = cv2.resize(frame_bgr, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame_bgr.copy()
    h, w = out.shape[:2]
    P = lambda x, y: (int(round(x * s)), int(round(y * s)))   # noqa: E731
    th = max(1, int(round(w / 480)))
    fs = max(13, w // 52)
    texts = []

    # YOLO-pose (en alttaki katman): kişi kutusu, baş ve omuz noktaları
    kp = info.get("yolo_kp")
    if info.get("yolo_kutu") is not None:
        x0, y0, x1, y1 = info["yolo_kutu"]
        cv2.rectangle(out, P(x0, y0), P(x1, y1), C_YOLO, th)
    if kp is not None:
        ok = kp[:, 2] >= 0.5
        if ok[5] and ok[6]:
            cv2.line(out, P(*kp[5, :2]), P(*kp[6, :2]), C_YOLO, th + 1, cv2.LINE_AA)
        for i in (0, 1, 2, 3, 4, 5, 6):
            if ok[i]:
                cv2.circle(out, P(*kp[i, :2]), th + 3, C_YOLO, -1, cv2.LINE_AA)

    # MediaPipe: yüz ovali, dudaklar, göz konturu, iris
    pts = info.get("landmarks")
    if pts is not None:
        for i in FACE_OVAL:
            cv2.circle(out, P(*pts[i]), max(1, th), C_MP, -1, cv2.LINE_AA)
        lip = np.array([P(*pts[i]) for i in LIPS], np.int32)
        cv2.polylines(out, [lip], True, (180, 105, 255), th, cv2.LINE_AA)
        for ring in EYE_RINGS:
            cv2.polylines(out, [np.array([P(*pts[i]) for i in ring], np.int32)], True, C_MP_EYE, th, cv2.LINE_AA)
        if len(pts) > 474:
            for c, e in IRIS:
                r = max(2, int(np.linalg.norm(pts[c] - pts[e]) * s))
                cv2.circle(out, P(*pts[c]), r, C_IRIS, th, cv2.LINE_AA)
                cv2.circle(out, P(*pts[c]), max(1, th), C_IRIS, -1, cv2.LINE_AA)

    # Haar yüz + klasik göz (Haar göz + Otsu göz bebeği)
    codes = info.get("codes") or []
    face = info.get("face")
    if face is not None:
        x, y, fw, fh = face
        col = C_FACE_WARN if codes else C_FACE_OK
        cv2.rectangle(out, P(x, y), P(x + fw, y + fh), col, th + 1)
        g = info.get("ifade_grup")
        if g:
            lab = f"{GRUP_TR.get(g, g)}"
            if info.get("p_gulumseme") is not None and not np.isnan(info["p_gulumseme"]):
                lab += f"  (mutlu %{100 * info['p_gulumseme']:.0f})"
            texts.append((lab, (P(x, y)[0], max(0, P(x, y)[1] - fs - 8)), (255, 255, 255), fs))
    for (ex, ey, ew, eh), ph, pv in info.get("eyes") or []:
        cv2.rectangle(out, P(ex, ey), P(ex + ew, ey + eh), C_HAAR_EYE, th)
        if not np.isnan(ph):
            cv2.circle(out, P(ex + ph * ew, ey + pv * eh), th + 2, C_PUPIL, -1, cv2.LINE_AA)

    # Üst: kalite uyarıları ve zaman
    msgs = [WARNINGS[c][1] for c in codes if c in WARNINGS]
    if msgs:
        for i, m in enumerate(msgs[:4]):
            texts.append(("Uyarı: " + m, (10, 8 + i * (fs + 8)), (80, 180, 255), fs))
    else:
        texts.append(("Görüntü kalitesi iyi", (10, 8), (120, 230, 120), fs))
    top_r = []
    if info.get("t") is not None:
        t = int(round(info["t"]))
        top_r.append(f"{t // 60}:{t % 60:02d}")
    if info.get("iyilestirme"):
        top_r.append(f"iyileştirme: {info['iyilestirme']}")
    if top_r:
        txt = "   ".join(top_r)
        texts.append((txt, (w - int(len(txt) * fs * 0.55) - 12, 8), (255, 255, 255), fs))

    # Alt panel: göz teması, baş açısı, kişi sayısı / omuz, açıklama
    panel_h = 3 * fs + 30
    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), (0, 0, 0), -1)
    out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)
    look = info.get("kameraya_bakiyor")
    if look is None or (isinstance(look, float) and np.isnan(look)):
        gaze_txt, gcol = ("Göz teması: karar yok (göz kırpma)" if info.get("blink")
                          else "Göz teması: yüz noktaları bulunamadı"), (200, 200, 200)
    elif look == 1:
        gaze_txt, gcol = "Göz teması: KAMERAYA BAKIYOR", (120, 230, 120)
    else:
        gaze_txt, gcol = "Göz teması: başka yere bakıyor", (80, 180, 255)
    line1 = [(gaze_txt, gcol)]
    yaw, pitch = info.get("yaw"), info.get("pitch")
    if yaw is not None and not np.isnan(yaw):
        line1.append((f"Baş: yatay {yaw:+.0f}°, dikey {pitch:+.0f}°", (255, 255, 255)))
    x = 10
    for txt, col in line1:
        texts.append((txt, (x, h - panel_h + 6), col, fs))
        x += int(len(txt) * fs * 0.55) + 30
    line2 = []
    if info.get("yolo_kisi") is not None:
        n = int(info["yolo_kisi"])
        line2.append(f"YOLO: {n} kişi")
        og = info.get("omuz_egim")
        if og is not None and not np.isnan(og):
            line2.append(f"omuz eğimi {og:+.0f}°")
    if info.get("ifade_grup"):
        line2.append(f"İfade: {GRUP_TR.get(info['ifade_grup'], info['ifade_grup'])}")
    if line2:
        texts.append(("   ·   ".join(line2), (10, h - panel_h + 10 + fs), (255, 255, 255), fs))
    legend = ("Yeşil kutu: Haar yüz   Mavi: Haar göz + Otsu göz bebeği   Sarı/pembe: MediaPipe göz, iris   "
              "Mor: YOLO-pose")
    texts.append((legend, (10, h - fs - 6), (200, 200, 200), max(11, int(fs * 0.72))))
    return _texts(out, texts)
