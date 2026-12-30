"""H2 – Görüntü kalitesi modülü.

Ders konularıyla eşleşme:
  * Ders 2/4 renk uzayları         -> Lab'da renk sıcaklığı (sarı/mavi baskın) uyarısı,
                                      YCrCb'de ten rengi oranı (Haar yanlış pozitif elemesi)
  * Ders 6 histogram / eşitleme    -> yüz bölgesinde ışık analizi, düşük ışıkta iyileştirme
  * Ders 9 kenar (Laplace, Sobel)  -> netlik ölçümü (Laplace varyansı, Tenengrad)
  * Ders 10 eşikleme (Otsu)        -> arka plandaki parlak bölge / pencere tespiti
  * Ders 11 morfoloji              -> parlak bölge maskesinin açma/kapama ile temizlenmesi
  * Ders 12 Haar Cascade           -> yüz tespiti, kadraj kontrolü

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
    # --- Arka planda parlak bölge (Otsu + morfoloji)
    window_min_t: int = 230          # Otsu eşiği bundan düşükse bu kullanılır (yalnız gerçekten parlak alan)
    window_ratio: float = 0.08       # parlak bölge / arka plan alanı
    # --- Renk sıcaklığı (Lab, tüm karenin ortalama b* ve a* sapması; 0 = nötr)
    warm_b: float = 22.0             # b* > +22 -> sarı/turuncu baskın
    cool_b: float = -12.0            # b* < -12 -> mavi baskın
    # --- Ten rengi (YCrCb) – Haar adaylarını seçerken
    skin_min_ratio: float = 0.15
    # --- Haar
    haar_scale: float = 1.1
    haar_neighbors: int = 5
    haar_min_rel: float = 0.06       # en küçük yüz = kare yüksekliğinin %6'sı (uzaktaki yüz de bulunsun)

    @classmethod
    def from_file(cls, path: str) -> "QualityConfig":
        """Kalibre edilmiş eşikleri (models/quality_calib.json) yükler."""
        import json
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        names = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in names})

    @classmethod
    def default(cls) -> "QualityConfig":
        """models/quality_calib.json varsa kalibre eşikler, yoksa varsayılanlar."""
        p = os.path.join(ROOT, "models", "quality_calib.json")
        return cls.from_file(p) if os.path.exists(p) else cls()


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
    "WINDOW":    ("isik", "Arka planda çok parlak bir alan var (pencere / lamba)"),
    "WARM":      ("isik", "Görüntü sarı/turuncu tonlu (sıcak ışık)"),
    "COOL":      ("isik", "Görüntü mavi tonlu (soğuk ışık)"),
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


def skin_ratio(frame_bgr: np.ndarray, box=None) -> float:
    """YCrCb uzayında ten rengi aralığındaki piksel oranı (Cr 133-173, Cb 77-127)."""
    if box is not None:
        x, y, w, h = box
        frame_bgr = frame_bgr[y:y + h, x:x + w]
    if frame_bgr.size == 0:
        return 0.0
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    return float((mask > 0).mean())


def lr_balance(gray_roi: np.ndarray, bgr_roi: np.ndarray, min_skin: float = 0.15) -> float:
    """Yüzün sol ve sağ yarısının parlaklık farkı (sol - sağ), yalnız ten pikselleriyle.

    Baş döndüğünde yüz kutusunun bir yanına saç / arka plan girer; düz ortalama bunu
    "tek taraflı ışık" sanar. Bu yüzden YCrCb ten maskesi uygulanır ve alnın saç
    olabilecek üst %20'si atılır. Bir yarıda yeterli ten pikseli yoksa (karanlık, renkli
    ışık) düz ortalamaya dönülür."""
    h, w = gray_roi.shape
    g, c = gray_roi[h // 5:], bgr_roi[h // 5:]
    skin = cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2YCrCb), (0, 133, 77), (255, 173, 127)) > 0
    halves = []
    for sl in (slice(0, w // 2), slice(w // 2, w)):
        m = skin[:, sl]
        halves.append(g[:, sl][m].mean() if m.mean() >= min_skin else None)
    if None in halves:
        return float(g[:, : w // 2].mean() - g[:, w // 2:].mean())
    return float(halves[0] - halves[1])


def detect_face(gray: np.ndarray, cascade: cv2.CascadeClassifier, cfg: QualityConfig,
                frame_bgr: np.ndarray | None = None):
    """En büyük yüzü (x, y, w, h) döndürür, yoksa None.

    Tespit histogramı eşitlenmiş görüntüde yapılır; karanlık karelerde yüzü
    kaçırmamak için (ölçümler yine orijinal görüntü üzerinden alınır).
    Renkli kare verilirse, ten rengi oranı yeterli olan adaylar tercih edilir
    (Haar'ın yüze benzeyen dokulardaki yanlış pozitiflerini azaltmak için). Hiçbir
    aday yeterli değilse (ör. çok karanlık / renksiz ışık) en büyük aday kullanılır.
    """
    # Arama en çok 540 satırda yapılır: eşikler bu boyutta kalibre edildi ve 1080p karede
    # tam boy arama kare başına ~0,4 sn sürüyordu.
    olcek = min(1.0, 540 / gray.shape[0])
    kucuk = cv2.resize(gray, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA) if olcek < 1 else gray
    eq = cv2.equalizeHist(kucuk)
    min_side = max(24, int(kucuk.shape[0] * cfg.haar_min_rel))
    faces = cascade.detectMultiScale(eq, scaleFactor=cfg.haar_scale,
                                     minNeighbors=cfg.haar_neighbors,
                                     minSize=(min_side, min_side))
    if len(faces) == 0:
        return None
    faces = [tuple(int(v / olcek) for v in f) for f in faces]
    if frame_bgr is not None and len(faces) > 1:
        skin = [f for f in faces if skin_ratio(frame_bgr, f) >= cfg.skin_min_ratio]
        faces = skin or faces
    return max(faces, key=lambda f: f[2] * f[3])


def laplace_var(gray: np.ndarray) -> float:
    """Laplace (ikinci türev) yanıtının varyansı: kenar az -> bulanık."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def netlik_norm(laplace, parlaklik, ref: float = 110.0):
    """Laplace varyansını parlaklığa göre normalize eder: piksel değerleri k katına inince varyans
    k² katına iner; düzeltilmezse karanlık ama net kare "bulanık" sanılır. Yalnız karanlık
    kareler (ortalama < ref) yukarı ölçeklenir; gürültüyü şişirmemek için katsayı 5² ile sınırlı."""
    return laplace * np.clip(ref / np.maximum(parlaklik, 1.0), 1.0, 5.0) ** 2


def tenengrad(gray: np.ndarray) -> float:
    """Sobel gradyan büyüklüğünün karesinin ortalaması (birinci türev tabanlı netlik)."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float((gx * gx + gy * gy).mean())


def bright_region_mask(gray: np.ndarray, cfg: QualityConfig) -> tuple[np.ndarray, int]:
    """Otsu eşiklemesiyle parlak bölge maskesi; açma + kapama ile temizlenir.

    Otsu iki sınıfı (koyu / açık) en iyi ayıran eşiği bulur. Sadece gerçekten
    parlak alanları (pencere, lamba) almak için eşik en az window_min_t yapılır.
    Açma küçük parlak lekeleri siler, kapama pencere içindeki boşlukları doldurur.
    """
    small = cv2.resize(gray, (160, max(1, int(160 * gray.shape[0] / gray.shape[1]))))
    t_otsu, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(int(t_otsu), cfg.window_min_t)
    _, mask = cv2.threshold(small, t, 255, cv2.THRESH_BINARY)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se)
    mask = cv2.resize(mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask, int(t_otsu)


def color_cast(frame_bgr: np.ndarray, face=None) -> tuple[float, float]:
    """Lab uzayında ortalama a* (yeşil-kırmızı) ve b* (mavi-sarı) sapması.
    OpenCV 8 bit Lab'da a ve b 128 merkezlidir; 0 nötr (gri dünya varsayımı).
    Ten rengi doğal olarak sıcak (b* > 0) olduğundan yüz (genişletilmiş kutu) hesaba
    katılmaz; kalan alan karenin %25'inden azsa (yüz çok yakın) tüm kare kullanılır.
    Yalnız yeterince aydınlık pikseller (L > 60) ortalamaya girer."""
    H, W = frame_bgr.shape[:2]
    lab = cv2.cvtColor(cv2.resize(frame_bgr, (160, 120)), cv2.COLOR_BGR2LAB)
    mask = np.ones((120, 160), bool)
    if face is not None:
        x, y, w, h = face
        sx, sy = 160 / W, 120 / H
        x0, x1 = int((x - 0.3 * w) * sx), int((x + 1.3 * w) * sx)
        y0, y1 = int((y - 0.4 * h) * sy), int((y + 1.3 * h) * sy)
        mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
        if mask.mean() < 0.25:
            mask[:] = True
    # Koyu pikseller renk sapmasını göstermez (çarpımsal renkli ışık siyahı değiştirmez)
    lit = mask & (lab[:, :, 0] > 60)
    if lit.sum() >= 0.05 * mask.size:
        mask = lit
    return float(lab[:, :, 1][mask].mean() - 128), float(lab[:, :, 2][mask].mean() - 128)


def decide_codes(r: dict, face_found: bool, cfg: QualityConfig) -> list[str]:
    """Ölçümlerden (r) uyarı kodlarını üretir. Ölçüm ile karar ayrı tutulur ki eşikler
    kaydedilmiş ölçümler (kalite.csv) üzerinde yeniden kalibre edilebilsin."""
    codes: list[str] = []
    if not face_found:
        # Öncelik: karanlık ve bulanıklık, yüzü bulamamamızın sebebi olabilir.
        # Çok karanlık karede Laplace varyansı zaten düşüktür; o zaman bulanıklık denmez.
        # Yüz görülmeden "yüz karanlık" denemez; yalnız karenin tamamı neredeyse siyahsa uyarılır.
        if r["bg_brightness"] < cfg.dark_mean * 0.35:
            codes.append("DARK")
        elif netlik_norm(r["frame_laplace"], r["bg_brightness"]) < cfg.frame_blur_var:
            codes.append("BLUR")
        codes.append("NO_FACE")
    else:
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
        if netlik_norm(r["laplace"], r["brightness"]) < cfg.blur_var:
            codes.append("BLUR")
        if r["window_ratio"] > cfg.window_ratio:
            codes.append("WINDOW")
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
    # Renk sıcaklığı yüz olsun olmasın tüm kareden (Lab b*)
    if r["lab_b"] > cfg.warm_b:
        codes.append("WARM")
    elif r["lab_b"] < cfg.cool_b:
        codes.append("COOL")
    return codes


def analyze_frame(frame_bgr: np.ndarray, cascade: cv2.CascadeClassifier,
                  cfg: QualityConfig | None = None, yedek_yuz=None) -> dict:
    """Bir kare için ölçümler + uyarı kodları + kategori bayrakları.

    yedek_yuz: Haar yüzü bulamazsa çağrılan fonksiyon (kare -> (x, y, w, h) ya da None);
    video hattında MediaPipe yüz kutusu verilir. Kullanılan yöntem r["yuz_kaynak"]ta yazar."""
    cfg = cfg or QualityConfig()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    r = {"face": None, "brightness": np.nan, "brightness_std": np.nan,
         "clipped": np.nan, "bg_brightness": float(gray.mean()),
         "lr_diff": np.nan, "laplace": np.nan,
         "frame_laplace": laplace_var(cv2.resize(gray, (320, int(320 * H / W)))),
         "face_h": np.nan, "dx": np.nan, "dy": np.nan,
         "tenengrad": np.nan, "skin": np.nan, "window_ratio": 0.0, "otsu_t": np.nan}
    face = detect_face(gray, cascade, cfg, frame_bgr)
    r["yuz_kaynak"] = "haar" if face is not None else ""
    if face is None and yedek_yuz is not None:
        face = yedek_yuz(frame_bgr)
        if face is not None:
            r["yuz_kaynak"] = "mediapipe"
    r["lab_a"], r["lab_b"] = color_cast(frame_bgr, face)
    # Parlak bölge (pencere / lamba): yüz dışındaki alanda
    bmask, r["otsu_t"] = bright_region_mask(gray, cfg)
    bg = np.ones_like(gray, dtype=bool)
    if face is not None:
        x, y, w, h = face
        bg[y:y + h, x:x + w] = False
    r["window_ratio"] = float((bmask[bg] > 0).mean()) if bg.any() else 0.0
    if face is not None:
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
        r["lr_diff"] = lr_balance(roi, frame_bgr[y:y + h, x:x + w])
        # Netlik: yüz sabit genişliğe ölçeklenir ki mesafe sonucu etkilemesin
        scale = cfg.face_norm_width / w
        roi_n = cv2.resize(roi, (cfg.face_norm_width, max(1, int(h * scale))))
        r["laplace"] = laplace_var(roi_n)
        r["tenengrad"] = tenengrad(roi_n)
        r["skin"] = skin_ratio(frame_bgr, face)
        # Kadraj
        r["face_h"] = h / H
        r["dx"] = (x + w / 2) / W - cfg.center_x
        r["dy"] = (y + h / 2) / H - cfg.center_y
    codes = decide_codes(r, face is not None, cfg)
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
