"""H4 başarı ölçütü – gerçek ortam fotoğraflarında gülümseme / gülümsememe ayrımı (hedef ≥ %80).

GENKI-4K (UCSD MPLab): 4.000 farklı kişi, farklı ışık ve kamera; labels.txt'nin ilk
sütunu 1 = gülümsüyor, 0 = gülümsemiyor. Modeller bu veriyle EĞİTİLMEZ, yalnızca test edilir
(FER-2013'te öğrenilenin başka veriye genellenip genellenmediğini gösterir).

Yöntem: yüz Haar ile bulunur (bulunamazsa MediaPipe kutusu), kesilip 48x48 griye çevrilir,
model "mutlu" (happy) olasılığı > 0.5 ise gülümsüyor denir.
Karşılaştırma için eğitimsiz bir taban çizgisi de ölçülür: MediaPipe'ın mouthSmile
blendshape katsayısı (eşik doğrulama yarısında seçilir, test yarısında ölçülür).

Kullanım:
    python tools/eval_genki.py --root data/genki4k
Çıktı: sonuclar/h4/genki_gulumseme.csv
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from expression import CLASSES, MODEL_DIR  # noqa: E402
from quality import QualityConfig, detect_face, load_cascade  # noqa: E402

HAPPY = CLASSES.index("happy")


def faces_48(root, limit=0):
    labels = [int(l.split()[0]) for l in open(os.path.join(root, "labels.txt")) if l.strip()]
    files = sorted(os.listdir(os.path.join(root, "files")))
    n = len(labels) if not limit else min(limit, len(labels))
    cas = load_cascade()
    cfg = QualityConfig(haar_min_rel=0.2)
    from gaze import GazeAnalyzer
    ga = GazeAnalyzer()
    X, y, smile_bs, src = [], [], [], []
    for i in range(n):
        img = cv2.imread(os.path.join(root, "files", files[i]))
        if img is None:
            continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face = detect_face(g, cas, cfg, img)
        mp = ga.analyze(img)
        if face is None and mp.get("landmarks") is not None:
            pts = mp["landmarks"]
            x0, y0 = pts.min(0).astype(int)
            x1, y1 = pts.max(0).astype(int)
            face = (max(0, x0), max(0, y0), x1 - x0, y1 - y0)
            src.append("mediapipe")
        elif face is None:
            continue
        else:
            src.append("haar")
        x, yy, w, h = face
        pad = int(0.1 * w)
        crop = g[max(0, yy - pad):yy + h + pad, max(0, x - pad):x + w + pad]
        X.append(cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA))
        y.append(labels[i])
        smile_bs.append((mp.get("mouthSmileLeft", np.nan) + mp.get("mouthSmileRight", np.nan)) / 2)
    ga.close()
    return np.stack(X), np.array(y), np.array(smile_bs, float), src, n


def metrics(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, tn = (p & y).sum(), (~p & ~y).sum()
    return {"dogruluk": (p == y).mean(), "duyarlilik": tp / max(1, y.sum()),
            "ozgulluk": tn / max(1, (~y).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(ROOT, "data", "genki4k"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    X, y, bs, src, n = faces_48(args.root, args.limit)
    print(f"{n} görüntüden {len(X)} yüz kesildi (Haar {src.count('haar')}, "
          f"MediaPipe {src.count('mediapipe')}); gülümseyen oranı %{100 * y.mean():.1f}")
    rows = []
    # Eğitimsiz taban çizgisi: MediaPipe blendshape, eşik ilk yarıda seçilir
    ok = ~np.isnan(bs)
    half = np.arange(len(y)) % 2 == 0
    cand = np.linspace(0.05, 0.9, 86)
    best = max(cand, key=lambda t: ((bs[ok & half] > t) == y[ok & half]).mean())
    m = metrics(y[ok & ~half], bs[ok & ~half] > best)
    rows.append({"yontem": f"MediaPipe mouthSmile (eşik {best:.2f}, eğitimsiz)", **m,
                 "kare": int((ok & ~half).sum())})
    from eval_expression import LABEL, ORDER, predictor
    for name in ORDER:
        if not os.path.exists(os.path.join(MODEL_DIR, f"{name}.pt")):
            continue
        probs = predictor(name)(X)
        m = metrics(y, probs[:, HAPPY] > 0.5)
        rows.append({"yontem": f"{LABEL[name]} (FER-2013 ile eğitildi)", **m, "kare": len(y)})
    df = pd.DataFrame(rows)
    out = os.path.join(ROOT, "sonuclar", "h4", "genki_gulumseme.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nHedef: gülümseme / nötr ayrımı ≥ %80. Kaydedildi: {out}")


if __name__ == "__main__":
    main()
