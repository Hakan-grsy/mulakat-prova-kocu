"""H5 – Prova modu: canlı kamera kontrolü, sırayla mülakat soruları, yerel kayıt, soru bazlı özet.

Kamera ayrı bir iş parçacığında okunur; arayüz (app.py) yalnız son kareyi ve durumu gösterir.
Aşamalar:
    kontrol : kayıt yok; hafif kalite modülü (ışık, netlik, kadraj) canlı uyarır
    kayit   : sorular sırayla gösterilir, video yerelde dosyaya yazılır
    bitti   : son sorunun süresi dolunca ya da "bitir" denince
Ağır modeller (MediaPipe, CNN, YOLO) canlıda çalışmaz; analiz kayıttan sonra yapılır.
"""
from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np
import pandas as pd

from quality import WARNINGS, QualityConfig, analyze_frame, load_cascade

SORULAR = [
    "Kendinden bahseder misin?",
    "Neden bu pozisyona başvurdun?",
    "Güçlü ve geliştirmek istediğin yönlerin neler?",
    "Zorlandığın bir durumu ve nasıl çözdüğünü anlatır mısın?",
    "Bize sormak istediğin bir şey var mı?",
]
KAYIT_FPS = 15
KONTROL_SINIRI = 180.0        # sn; kontrol ekranı açık unutulursa kamera kendiliğinden kapanır


class ProvaKaydi:
    """kaynak: kamera numarası ya da (deneme için) video dosyası yolu."""

    def __init__(self, yol: str, sorular: list[str], soru_suresi: float = 45, kaynak=0):
        self.yol, self.sorular, self.soru_suresi, self.kaynak = yol, sorular, float(soru_suresi), kaynak
        self.asama, self.hata, self.kare, self.uyarilar = "kontrol", "", None, []
        self.baslangiclar: list[float] = []      # her sorunun kayıttaki başlangıç saniyesi
        self._t0, self._soru_t, self._sure = 0.0, 0.0, 0.0
        self._kilit, self._dur = threading.Lock(), threading.Event()
        self._is = threading.Thread(target=self._calis, daemon=True)
        self._is.start()

    # --- arayüzün çağırdıkları ---
    @property
    def soru_no(self) -> int:
        return len(self.baslangiclar) - 1

    @property
    def kalan(self) -> float:
        return max(0.0, self.soru_suresi - (time.perf_counter() - self._soru_t))

    def basla(self):
        with self._kilit:
            if self.asama == "kontrol":
                self._t0 = self._soru_t = time.perf_counter()
                self.baslangiclar = [0.0]
                self.asama = "kayit"

    def sonraki(self):
        with self._kilit:
            self._sonraki()

    def _sonraki(self):
        if self.asama != "kayit":
            return
        if len(self.baslangiclar) >= len(self.sorular):
            self._dur.set()
        else:
            self._soru_t = time.perf_counter()
            self.baslangiclar.append(round(self._soru_t - self._t0, 2))

    def bitir(self, bekle: float = 5.0):
        self._dur.set()
        self._is.join(bekle)

    # --- iş parçacığı ---
    def _calis(self):
        dosya = isinstance(self.kaynak, str)
        cap = (cv2.VideoCapture(self.kaynak) if dosya else
               cv2.VideoCapture(self.kaynak, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY))
        yazici = None
        try:
            if not cap.isOpened():
                self.hata = "Kamera açılamadı. Başka bir uygulama kullanıyor olabilir ya da bağlantısı kopmuş olabilir."
                return
            if not dosya:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cfg, cascade = QualityConfig.default(), load_cascade()
            n = yazilan = bos = 0
            t_ac = time.perf_counter()
            while not self._dur.is_set():
                ok, kare = cap.read()
                if not ok:
                    if dosya:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    bos += 1
                    if bos > 40:
                        self.hata = "Kameradan görüntü gelmiyor (bağlantı koptu)."
                        break
                    time.sleep(0.05)
                    continue
                bos = 0
                self.kare = kare
                if dosya:
                    time.sleep(1 / 25)
                if self.asama == "kontrol":
                    if n % 6 == 0:
                        self.uyarilar = [WARNINGS[k][1] for k in analyze_frame(kare, cascade, cfg)["codes"]]
                    if time.perf_counter() - t_ac > KONTROL_SINIRI:
                        break
                n += 1
                with self._kilit:
                    if self.asama != "kayit":
                        continue
                    if yazici is None:
                        os.makedirs(os.path.dirname(os.path.abspath(self.yol)), exist_ok=True)
                        boy = (kare.shape[1], kare.shape[0])
                        for kod in ("mp4v", "avc1"):   # mp4v: hızlı açılır, dosya küçük kalır
                            yazici = cv2.VideoWriter(self.yol, cv2.VideoWriter_fourcc(*kod), KAYIT_FPS, boy)
                            if yazici.isOpened():
                                break
                        # Yazıcının açılması ~1 sn sürebilir; süre ilk sorudan gitmesin
                        self._t0 = self._soru_t = time.perf_counter()
                    # Kamera hızı değişse de video gerçek zamanlı kalsın: saate göre kare yazılır
                    self._sure = time.perf_counter() - self._t0
                    while yazilan < self._sure * KAYIT_FPS:
                        yazici.write(kare)
                        yazilan += 1
                    if self.kalan <= 0:
                        self._sonraki()
        except Exception as e:  # noqa: BLE001 – iş parçacığındaki hata arayüzde gösterilir
            self.hata = str(e)
        finally:
            cap.release()
            if yazici is not None:
                yazici.release()
            self.asama = "bitti"


def soru_ozeti(df: pd.DataFrame, baslangiclar: list[float], sorular: list[str]) -> pd.DataFrame:
    """Analiz tablosunu soru başlangıçlarına göre böler; her soru için yüzde değerler."""
    from analyze_video import fmt_t
    rows = []
    for i, b in enumerate(baslangiclar):
        son = baslangiclar[i + 1] if i + 1 < len(baslangiclar) else float("inf")
        d = df[(df.t >= b - 1e-6) & (df.t < son)]
        if d.empty:
            continue
        r = {"Soru": sorular[i], "Aralık": f"{fmt_t(b)}–{fmt_t(d.t.iloc[-1])}"}
        bak = d["kameraya_bakiyor"].dropna() if "kameraya_bakiyor" in d else pd.Series(dtype=float)
        r["Kameraya bakma"] = 100 * bak.mean() if len(bak) else np.nan
        g = d["ifade_grup"].fillna("") if "ifade_grup" in d else pd.Series(dtype=str)
        g = g[g != ""]
        for ad, k in (("Gülümseme", "gulumseme"), ("Gergin ifade", "gergin")):
            r[ad] = 100 * (g == k).mean() if len(g) else np.nan
        r["Görüntü sorunu"] = 100 * d[["isik_sorun", "netlik_sorun", "kadraj_sorun"]].max(axis=1).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def soru_yorumu(t: pd.DataFrame) -> str:
    """Kameraya bakmanın belirgin düştüğü soruyu tek cümleyle söyler (fark ≥ 15 puan)."""
    if len(t) < 2 or t["Kameraya bakma"].notna().sum() < 2:
        return ""
    i = t["Kameraya bakma"].idxmin()
    diger = t["Kameraya bakma"].drop(i).mean()
    en_az = t.loc[i, "Kameraya bakma"]
    if diger - en_az < 15:
        return ""
    return (f"“{t.loc[i, 'Soru']}” sorusunda kameraya bakma oranın %{en_az:.0f}; "
            f"diğer sorularda ortalama %{diger:.0f}.")
