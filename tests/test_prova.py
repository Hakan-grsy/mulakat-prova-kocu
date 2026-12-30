"""Prova modu testleri: kamera yerine yapay video kullanılır (kamera açılmaz).

    python tests/test_prova.py
"""
import os
import sys
import tempfile
import time

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from prova import KAYIT_FPS, ProvaKaydi, soru_ozeti, soru_yorumu  # noqa: E402


def _video(yol):
    w = cv2.VideoWriter(yol, cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for i in range(25):
        w.write(np.full((240, 320, 3), 40 + 5 * i, np.uint8))
    w.release()


def _sure(yol):
    c = cv2.VideoCapture(yol)
    s = c.get(cv2.CAP_PROP_FRAME_COUNT) / c.get(cv2.CAP_PROP_FPS)
    c.release()
    return s


def _hazir(p):
    for _ in range(100):
        if p.uyarilar or p.asama == "bitti":
            return
        time.sleep(0.05)


def test_sureli_sorular_kendiliginden_ilerler(d):
    p = ProvaKaydi(os.path.join(d, "a.mp4"), ["s1", "s2"], 1.0, os.path.join(d, "kaynak.mp4"))
    _hazir(p)
    assert p.asama == "kontrol" and p.kare is not None and p.uyarilar
    assert not os.path.exists(p.yol), "kontrol aşamasında kayıt yapılmamalı"
    p.basla()
    p._is.join(6)
    assert p.asama == "bitti" and not p.hata, p.hata
    assert len(p.baslangiclar) == 2 and abs(p.baslangiclar[1] - 1.0) < 0.3, p.baslangiclar
    assert abs(_sure(p.yol) - 2.0) < 0.4, _sure(p.yol)


def test_sonraki_ve_bitir(d):
    p = ProvaKaydi(os.path.join(d, "b.mp4"), ["s1", "s2", "s3"], 30, os.path.join(d, "kaynak.mp4"))
    _hazir(p)
    p.basla()
    while p._sure == 0 and p.asama == "kayit":      # yazıcı hazır olsun
        time.sleep(0.01)
    time.sleep(0.6)
    p.sonraki()
    time.sleep(0.6)
    p.bitir()
    assert p.asama == "bitti" and p.soru_no == 1
    assert abs(_sure(p.yol) - 1.2) < 0.4, _sure(p.yol)


def test_kamera_yoksa_hata(d):
    p = ProvaKaydi(os.path.join(d, "c.mp4"), ["s1"], 1, os.path.join(d, "olmayan.mp4"))
    p._is.join(5)
    assert p.asama == "bitti" and "açılamadı" in p.hata


def test_soru_ozeti(d):
    df = pd.DataFrame({"t": np.arange(20.0), "kameraya_bakiyor": [1.0] * 10 + [0.0] * 8 + [1.0, np.nan],
                       "ifade_grup": ["gulumseme"] * 5 + ["notr"] * 15,
                       "isik_sorun": [0] * 20, "netlik_sorun": [0] * 20, "kadraj_sorun": [1] * 4 + [0] * 16})
    t = soru_ozeti(df, [0.0, 10.0], ["Bir", "İki", "Sorulmadı"])
    assert len(t) == 2 and t["Kameraya bakma"].round(1).tolist() == [100.0, 11.1]
    assert t["Gülümseme"].tolist() == [50.0, 0.0] and t["Görüntü sorunu"].tolist() == [40.0, 0.0]
    assert "“İki”" in soru_yorumu(t)
    assert soru_yorumu(t.iloc[:1]) == ""


if __name__ == "__main__":
    assert KAYIT_FPS > 0
    testler = [v for k, v in list(globals().items()) if k.startswith("test_")]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        _video(os.path.join(d, "kaynak.mp4"))
        for t in testler:
            t(d)
            print("  OK  ", t.__name__)
    print(f"\n{len(testler)}/{len(testler)} test geçti")
