"""H4 – Ablasyon: kendi CNN'imizde her ders bileşeni ne kadar katkı sağlıyor?

Tam model ile, tek bir bileşeni çıkarılmış sürümler aynı koşullarda (aynı bölme, aynı öğrenme
oranı takvimi, erken durdurma) üç rastgele tohumla eğitilir; ortalama ± standart sapma verilir.
Doğrulama ve testten, eğitimde birebir kopyası bulunan görüntüler çıkarılır. Uygulamadaki model (models/ifade/cnn.pt) DEĞİŞTİRİLMEZ.

    python tools/ablasyon_cnn.py --tohum 42      (43 ve 44 ile paralel çalıştırılabilir)
    python tools/ablasyon_cnn.py --ozet
Çıktı: sonuclar/h4/ablasyon_cnn_<tohum>.csv, ablasyon_cnn_ozet.csv
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from expression import SimpleCNN, kopyasiz_maske, load_split, to_model_input  # noqa: E402
from train_expression import class_weights, evaluate  # noqa: E402

OUT = os.path.join(ROOT, "sonuclar", "h4")
VARYANT = {
    "Tam model": {},
    "Veri artırma yok": {"artirma": False},
    "Dropout yok": {"dropout": False},
    "Batch normalization yok": {"bn": False},
    "Sınıf ağırlığı yok": {"agirlik": "none"},
}


def build(dropout=True, bn=True, **_):
    m = SimpleCNN()
    for parent in list(m.modules()):
        for name, ch in list(parent.named_children()):
            if not dropout and isinstance(ch, nn.Dropout):
                setattr(parent, name, nn.Identity())
            if not bn and isinstance(ch, nn.BatchNorm2d):
                setattr(parent, name, nn.Identity())
    return m


def egit(cfg, seed, data, dev, epochs=30, bs=64, lr=2e-3, patience=5):
    Xtr, Ytr, Xva, Yva, Xte, Yte = data
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(**cfg).to(dev)
    w = class_weights(Ytr.cpu().numpy(), cfg.get("agirlik", "sqrt"))
    crit = nn.CrossEntropyLoss(weight=None if w is None else w.to(dev), label_smoothing=0.1)
    ev = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = int(np.ceil(len(Xtr) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.15)
    sc = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    best, bad, state, ep_best, tr_acc = float("inf"), 0, None, 0, 0.0
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        ok = n = 0
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            x = to_model_input(Xtr[idx], "cnn", train=cfg.get("artirma", True))
            y = Ytr[idx]
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                out = model(x)
                loss = crit(out.float(), y)
            opt.zero_grad(set_to_none=True)
            sc.scale(loss).backward()
            sc.step(opt)
            sc.update()
            sch.step()
            ok += (out.argmax(1) == y).sum().item()
            n += len(y)
        vl, _, _ = evaluate(model, "cnn", Xva, Yva, ev)
        if vl < best - 1e-4:
            best, bad, ep_best, tr_acc = vl, 0, ep, ok / n
            state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    _, acc, pred = evaluate(model, "cnn", Xte, Yte, ev)
    return {"dogruluk": acc, "makro_f1": f1_score(Yte.cpu().numpy(), pred, average="macro"),
            "egitim_dogrulugu": tr_acc, "en_iyi_epoch": ep_best, "epoch": ep,
            "sure_dk": (time.perf_counter() - t0) / 60}


def ozet():
    dosyalar = sorted(glob.glob(os.path.join(OUT, "ablasyon_cnn_*.csv")))
    df = pd.concat([pd.read_csv(f) for f in dosyalar if "ozet" not in f])
    oz = df.groupby("varyant", sort=False)[["dogruluk", "makro_f1", "egitim_dogrulugu", "en_iyi_epoch"]].agg(["mean", "std", "count"])
    oz.columns = ["_".join(c) for c in oz.columns]
    oz.to_csv(os.path.join(OUT, "ablasyon_cnn_ozet.csv"), float_format="%.4f")
    print(oz.round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--ozet", action="store_true", help="biten tohumları birleştir")
    args = ap.parse_args()
    if args.ozet:
        return ozet()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kok = os.path.join(ROOT, "data", "fer2013_split")
    Xtr, Ytr = load_split(kok, "train")
    parca = [(Xtr, Ytr)]
    for sp in ("val", "test"):                      # eğitimde kopyası olan görüntüler çıkarılır
        X, Y = load_split(kok, sp)
        m = kopyasiz_maske(Xtr, X)
        parca.append((X[m], Y[m]))
        print(f"{sp}: {len(X)} -> kopyasız {m.sum()}", flush=True)
    data = [torch.from_numpy(a).to(dev) for XY in parca for a in XY]
    rows = []
    for ad, cfg in VARYANT.items():
        res = egit(cfg, args.tohum, data, dev)
        rows.append({"varyant": ad, "tohum": args.tohum, **res})
        print(f"[{args.tohum}] {ad:26s} doğruluk %{100 * res['dogruluk']:.1f}  "
              f"F1 {res['makro_f1']:.3f}  ({res['sure_dk']:.1f} dk)", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(OUT, f"ablasyon_cnn_{args.tohum}.csv"), index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
