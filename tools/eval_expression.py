"""H4 – Eğitilmiş ifade modellerinin karşılaştırması, düşük ışık deneyi ve Grad-CAM.

Kullanım (eğitimlerden sonra):
    python tools/eval_expression.py

Yapılanlar:
  1. Düşük ışık deneyi: test görüntüleri yapay olarak karartılır (gama 2.2 + %50 parlaklık).
     Her model 5 koşulda ölçülür: orijinal, karanlık, karanlık + histogram eşitleme,
     karanlık + CLAHE, karanlık + gama düzeltme (ders 5-6 yöntemleri).
  2. Grad-CAM: her model için her sınıftan doğru tahmin edilmiş bir örnekte modelin
     yüzün neresine baktığını gösteren ısı haritası.
  3. Karşılaştırma grafiği: doğruluk, makro F1, CPU süresi.

Çıktılar: sonuclar/h4/{dusuk_isik.csv, dusuk_isik.png, gradcam.png, karsilastirma.png}
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from expression import (CLASSES, CLASSES_TR, MODEL_DIR, ExpressionPredictor,  # noqa: E402
                        build_model, load_split, to_model_input)

OUT = os.path.join(ROOT, "sonuclar", "h4")
ORDER = ["cnn", "yolo_cls", "mobilenet_v3", "efficientnet_b0", "resnet50"]
LABEL = {"cnn": "Kendi CNN", "yolo_cls": "YOLO26-cls", "mobilenet_v3": "MobileNetV3",
         "efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50"}


def darken(X, gamma=2.2, gain=0.5):
    lut = np.clip(255 * gain * (np.arange(256) / 255.0) ** gamma, 0, 255).astype(np.uint8)
    return lut[X]


def conditions(X):
    dark = darken(X)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

    def gamma_fix(img):
        m = float(np.clip(img.mean(), 1, 254))
        g = np.clip(np.log(120 / 255) / np.log(m / 255), 0.25, 2.5)
        return cv2.LUT(img, np.clip(255 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8))
    return {
        "Orijinal": X,
        "Karanlık": dark,
        "Karanlık + hist. eşitleme": np.stack([cv2.equalizeHist(x) for x in dark]),
        "Karanlık + CLAHE": np.stack([clahe.apply(x) for x in dark]),
        "Karanlık + gama düzeltme": np.stack([gamma_fix(x) for x in dark]),
    }


def available():
    return [m for m in ORDER if os.path.exists(os.path.join(MODEL_DIR, f"{m}.pt"))]


def predictor(name):
    path = os.path.join(MODEL_DIR, f"{name}.pt")
    if name == "yolo_cls":
        from ultralytics import YOLO
        from train_yolo_cls import predict_probs
        m = YOLO(path)
        return lambda X: predict_probs(m, X, 96)
    p = ExpressionPredictor(path)
    return lambda X: np.concatenate([p.predict_gray48(X[i:i + 256]) for i in range(0, len(X), 256)])


def low_light(models, X, Y):
    conds = conditions(X)
    rows = []
    for m in models:
        f = predictor(m)
        for cname, Xc in conds.items():
            acc = float((f(Xc).argmax(1) == Y).mean())
            rows.append({"model": m, "kosul": cname, "dogruluk": acc})
            print(f"  {LABEL[m]:<16} {cname:<28} %{100 * acc:.1f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "dusuk_isik.csv"), index=False, float_format="%.4f")
    piv = df.pivot(index="model", columns="kosul", values="dogruluk").loc[models, list(conds)]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.8 / len(conds)
    for i, c in enumerate(conds):
        ax.bar(np.arange(len(models)) + i * w, 100 * piv[c], w, label=c)
    ax.set_xticks(np.arange(len(models)) + w * (len(conds) - 1) / 2, [LABEL[m] for m in models])
    ax.set_ylabel("Test doğruluğu (%)")
    ax.set_title("Düşük ışık deneyi: karartılmış test görüntüleri ve klasik iyileştirmeler")
    ax.legend(fontsize=8, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "dusuk_isik.png"), dpi=120)
    plt.close(fig)
    # örnek görüntüler
    fig, axes = plt.subplots(1, len(conds), figsize=(2.2 * len(conds), 2.6))
    for ax, (c, Xc) in zip(axes, conds.items()):
        ax.imshow(Xc[0], cmap="gray", vmin=0, vmax=255)
        ax.set_title(c, fontsize=7)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "dusuk_isik_ornek.png"), dpi=120)
    plt.close(fig)


def gradcam(models, X, Y):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    torch_models = [m for m in models if m != "yolo_cls"]
    if not torch_models:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    picks = []
    p0 = ExpressionPredictor(os.path.join(MODEL_DIR, f"{torch_models[-1]}.pt"))
    probs = p0.predict_gray48(X[:3000])
    for ci in range(len(CLASSES)):
        idx = np.where((Y[:3000] == ci) & (probs.argmax(1) == ci))[0]
        picks.append(int(idx[0]) if len(idx) else int(np.where(Y == ci)[0][0]))
    fig, axes = plt.subplots(len(torch_models) + 1, len(CLASSES),
                             figsize=(1.9 * len(CLASSES), 2.0 * (len(torch_models) + 1)))
    for j, i in enumerate(picks):
        axes[0, j].imshow(X[i], cmap="gray")
        axes[0, j].set_title(CLASSES_TR[j], fontsize=9)
        axes[0, j].axis("off")
    for r, m in enumerate(torch_models, start=1):
        ck = torch.load(os.path.join(MODEL_DIR, f"{m}.pt"), map_location=dev, weights_only=False)
        model, _, layer = build_model(m, pretrained=False)
        model.load_state_dict(ck["state_dict"])
        model.to(dev).eval()
        with GradCAM(model=model, target_layers=[layer]) as cam:
            for j, i in enumerate(picks):
                x = to_model_input(torch.from_numpy(X[i:i + 1]).to(dev), m)
                heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(j)])[0]
                heat = cv2.resize(heat, (48, 48))
                ax = axes[r, j]
                ax.imshow(X[i], cmap="gray")
                ax.imshow(heat, cmap="jet", alpha=0.45)
                ax.axis("off")
        axes[r, 0].text(-6, 24, LABEL[m], rotation=90, va="center", ha="right", fontsize=9)
    fig.suptitle("Grad-CAM: modelin karar verirken baktığı bölgeler", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gradcam.png"), dpi=130)
    plt.close(fig)


def comparison_plot():
    path = os.path.join(OUT, "karsilastirma.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    df = df.set_index("model").loc[[m for m in ORDER if m in set(df.model)]]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(df))
    ax[0].bar(x - 0.2, 100 * df.test_dogruluk, 0.4, label="Doğruluk")
    ax[0].bar(x + 0.2, 100 * df.makro_f1, 0.4, label="Makro F1")
    ax[0].axhline(65, color="#d62728", ls=":", label="Hedef %65")
    ax[0].set_xticks(x, [LABEL[m] for m in df.index], rotation=15)
    ax[0].set_ylabel("%")
    ax[0].set_title("FER-2013 test kümesi")
    ax[0].legend(fontsize=8)
    ax[1].bar(x, df.cpu_ms_kare, color="#8c564b")
    ax[1].set_xticks(x, [LABEL[m] for m in df.index], rotation=15)
    ax[1].set_ylabel("ms / yüz (CPU)")
    ax[1].set_title("CPU'da tahmin süresi")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "karsilastirma.png"), dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "fer2013_split"))
    args = ap.parse_args()
    models = available()
    if not models:
        raise SystemExit(f"{MODEL_DIR} içinde eğitilmiş model yok.")
    X, Y = load_split(args.data, "test")
    os.makedirs(OUT, exist_ok=True)
    print("Düşük ışık deneyi:")
    low_light(models, X, Y)
    print("Grad-CAM...")
    gradcam(models, X, Y)
    comparison_plot()
    print(f"Çıktılar: {OUT}")


if __name__ == "__main__":
    main()
