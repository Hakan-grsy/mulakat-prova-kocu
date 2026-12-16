"""H4 – YOLO26-cls ile ifade sınıflandırma (Ultralytics; derste kullanılan kütüphane).

Derste YOLO tespit için eğitildi (09_kucuk_veri_egitim.py). Aynı kütüphanenin sınıflandırma
modeli FER-2013'ün klasör yapısını (train/val/test/<sınıf>/) doğrudan okur. ImageNet'te
önceden eğitilmiş yolo26n-cls ağırlıklarıyla transfer öğrenme yapılır.

Kullanım:
    python tools/train_yolo_cls.py --epochs 30
Çıktılar:
    models/ifade/yolo_cls.pt, sonuclar/h4/yolo_cls/{test.json, karmasiklik.png, egriler.png}
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from expression import CLASSES, MODEL_DIR, load_split  # noqa: E402


def predict_probs(model, X, imgsz, bs=256):
    """X: uint8 [N,48,48] gri -> [N,7] olasılık (sınıf sırası CLASSES)."""
    import cv2
    names = model.names
    order = [list(names.values()).index(c) for c in CLASSES]
    out = []
    for i in range(0, len(X), bs):
        batch = [cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) for x in X[i:i + bs]]
        res = model.predict(batch, imgsz=imgsz, verbose=False)
        out += [r.probs.data.cpu().numpy()[order] for r in res]
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "fer2013_split"))
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "yolo", "yolo26n-cls.pt"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=96)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    from ultralytics import YOLO
    import torch
    proj = os.path.join(ROOT, "sonuclar", "h4", "yolo_runs")
    t0 = time.perf_counter()
    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                patience=args.patience, project=proj, name="fer", exist_ok=True,
                seed=42, deterministic=False, fliplr=0.5, degrees=10, translate=0.08,
                scale=0.1, erasing=0.3, dropout=0.4, workers=4,
                device=0 if torch.cuda.is_available() else "cpu", plots=True)
    train_time = time.perf_counter() - t0
    run = os.path.join(proj, "fer")
    best = os.path.join(run, "weights", "best.pt")
    os.makedirs(MODEL_DIR, exist_ok=True)
    dst = os.path.join(MODEL_DIR, "yolo_cls.pt")
    shutil.copy2(best, dst)

    # Test kümesinde kendi ölçümümüz (diğer modellerle aynı)
    model = YOLO(dst)
    Xte, Yte = load_split(args.data, "test")
    probs = predict_probs(model, Xte, args.imgsz)
    pred = probs.argmax(1)
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    from train_expression import plot_cm
    acc = float((pred == Yte).mean())
    rep = classification_report(Yte, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    out_dir = os.path.join(ROOT, "sonuclar", "h4", "yolo_cls")
    os.makedirs(out_dir, exist_ok=True)
    plot_cm(confusion_matrix(Yte, pred, labels=range(7)), "yolo_cls", acc,
            os.path.join(out_dir, "karmasiklik.png"))
    if os.path.exists(os.path.join(run, "results.png")):
        shutil.copy2(os.path.join(run, "results.png"), os.path.join(out_dir, "egriler.png"))
    # CPU süresi
    import cv2
    cpu = YOLO(dst)
    img = cv2.cvtColor(Xte[0], cv2.COLOR_GRAY2BGR)
    for _ in range(3):
        cpu.predict(img, imgsz=args.imgsz, device="cpu", verbose=False)
    t = time.perf_counter()
    for _ in range(30):
        cpu.predict(img, imgsz=args.imgsz, device="cpu", verbose=False)
    cpu_ms = (time.perf_counter() - t) / 30 * 1000
    hist = pd.read_csv(os.path.join(run, "results.csv"))
    res = {"model": "yolo_cls", "test_dogruluk": acc,
           "makro_f1": float(f1_score(Yte, pred, average="macro")),
           "sinif_f1": {c: rep[c]["f1-score"] for c in CLASSES},
           "en_iyi_epoch": int(hist.iloc[:, 0].iloc[hist.filter(like="val/loss").iloc[:, 0].idxmin()])
           if len(hist.filter(like="val/loss").columns) else None,
           "epoch_sayisi": len(hist), "egitim_suresi_dk": train_time / 60,
           "parametre_milyon": sum(p.numel() for p in model.model.parameters()) / 1e6,
           "dosya_mb": os.path.getsize(dst) / 1e6, "cpu_ms_kare": cpu_ms,
           "giris": f"{args.imgsz}x{args.imgsz}x3"}
    with open(os.path.join(out_dir, "test.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    summ = os.path.join(ROOT, "sonuclar", "h4", "karsilastirma.csv")
    old = pd.read_csv(summ) if os.path.exists(summ) else pd.DataFrame()
    if len(old):
        old = old[old.model != "yolo_cls"]
    new = pd.DataFrame([{k: v for k, v in res.items() if k != "sinif_f1"}])
    pd.concat([old, new]).to_csv(summ, index=False, float_format="%.4f")
    print(f"[yolo_cls] TEST doğruluğu %{100 * acc:.1f}, makro F1 {res['makro_f1']:.3f}, "
          f"CPU {cpu_ms:.1f} ms/kare")


if __name__ == "__main__":
    main()
