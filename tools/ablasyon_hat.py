"""Hat ablasyonu: görüntü iyileştirme ve yüz kesiti gerçekten işe yarıyor mu?

GENKI-4K'nın gülümseme etiketli fotoğrafları yapay olarak karartılır / bulanıklaştırılır; uygulamadaki
otomatik iyileştirme (enhance.auto_enhance) açık ve kapalıyken yüz bulma oranı ve gülümseme
doğruluğu ölçülür. Ayrıca ifade CNN'ine verilen kesit (Haar / MediaPipe kutusu) karşılaştırılır.
Modeller GENKI ile eğitilmemiştir. Görüntüler süreçlere bölünür (~1 dk).

    python tools/ablasyon_hat.py [--n 2000] [--is 8]
Çıktı: sonuclar/h4/ablasyon_hat.csv
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
GENKI = os.path.join(ROOT, "data", "genki4k")


def karart(img):
    return np.clip(255 * 0.5 * (img / 255.0) ** 2.2, 0, 255).astype(np.uint8)


def bulaniklastir(img):
    return cv2.GaussianBlur(img, (0, 0), 0.02 * img.shape[1])      # genişliğin %2'si


def kosullar(img):
    from enhance import auto_enhance, gamma_correct
    from quality import enhance_low_light
    k, b = karart(img), bulaniklastir(img)
    return {"Orijinal": img, "Karanlık": k, "Karanlık + gama": gamma_correct(k),
            "Karanlık + CLAHE": enhance_low_light(k, "clahe"),
            "Karanlık + CLAHE + gama (uygulama)": auto_enhance(k, ["DARK"])[0],
            "Bulanık": b, "Bulanık + Gauss + keskinleştirme (uygulama)": auto_enhance(b, ["BLUR"])[0]}


def isle(parca):
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    from expression import CLASSES, MODEL_DIR, ExpressionPredictor
    from gaze import GazeAnalyzer
    from quality import QualityConfig, detect_face, load_cascade
    ep = ExpressionPredictor(os.path.join(MODEL_DIR, "cnn.pt"), device="cpu")
    cas, cfg, H = load_cascade(), QualityConfig(haar_min_rel=0.2), CLASSES.index("happy")
    rows = []
    with GazeAnalyzer() as ga:
        for dosya, y in parca:
            img = cv2.imread(dosya)
            if img is None:
                continue
            for ad, im in kosullar(img).items():
                pts = ga.analyze(im).get("landmarks")
                haar = detect_face(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cas, cfg, im)
                r = {"kosul": ad, "y": y, "mp_yuz": pts is not None, "haar_yuz": haar is not None,
                     "mp_p": np.nan, "haar_p": np.nan}
                if pts is not None:
                    (x0, y0), (x1, y1) = pts.min(0).astype(int), pts.max(0).astype(int)
                    r["mp_p"] = ep.predict_face(im, (max(0, x0), max(0, y0), x1 - x0, y1 - y0))[H]
                if haar is not None:
                    r["haar_p"] = ep.predict_face(im, haar)[H]
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--is", dest="isci", type=int, default=8)
    a = ap.parse_args()
    y = [int(l.split()[0]) for l in open(os.path.join(GENKI, "labels.txt")) if l.strip()]
    f = sorted(os.listdir(os.path.join(GENKI, "files")))
    sec = np.sort(np.random.default_rng(0).permutation(len(y))[:a.n])
    isler = [(os.path.join(GENKI, "files", f[i]), y[i]) for i in sec]
    with ProcessPoolExecutor(a.isci) as ex:
        rows = [r for p in ex.map(isle, [isler[i::a.isci] for i in range(a.isci)]) for r in p]
    d = pd.DataFrame(rows)
    out = []
    for ad, g in d.groupby("kosul", sort=False):
        m, h = g[g.mp_yuz], g[g.haar_yuz]
        ortak = g[g.mp_yuz & g.haar_yuz]
        out.append({"kosul": ad, "n": len(g), "mediapipe_yuz_bulma": g.mp_yuz.mean(), "haar_yuz_bulma": g.haar_yuz.mean(),
                    "gulumseme_dogruluk_mp_kesit": ((m.mp_p > .5) == (m.y == 1)).mean(),
                    "ortak_mp_kesit": ((ortak.mp_p > .5) == (ortak.y == 1)).mean(),
                    "ortak_haar_kesit": ((ortak.haar_p > .5) == (ortak.y == 1)).mean()})
    o = pd.DataFrame(out)
    o.to_csv(os.path.join(ROOT, "sonuclar", "h4", "ablasyon_hat.csv"), index=False, float_format="%.4f")
    print(o.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
