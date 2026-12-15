"""H4 – FER-2013 üzerinde ifade tanıma modeli eğitimi (yerel GPU, PyTorch).

Kullanım:
    python tools/train_expression.py --model cnn
    python tools/train_expression.py --model resnet50
    python tools/train_expression.py --model efficientnet_b0
    python tools/train_expression.py --model mobilenet_v3
    python tools/train_expression.py --model hepsi          # dördü sırayla

Yöntem (ders: Derin Öğrenmeye Giriş, 4. Düzenlileştirme):
  * %70/%15/%15 bölme (tools/prepare_fer2013.py) – test kümesi yalnız en sonda
  * Transfer öğrenme, iki aşama: önce yalnız yeni sınıflandırma katmanı (gövde dondurulmuş),
    sonra tüm ağ düşük öğrenme oranıyla ince ayar. cnn sıfırdan, tek aşama.
  * Veri artırma (çevirme, döndürme, kaydırma, ölçek, parlaklık/kontrast, rastgele silme)
  * Dropout, AdamW (L2 / ağırlık sönümü), etiket yumuşatma
  * Dengesiz sınıflar için ağırlıklı çapraz entropi (iğrenme sınıfı çok az)
  * Erken durdurma: doğrulama kaybı `patience` epoch iyileşmezse durur, en iyi ağırlıklar
  * Karışık hassasiyet (AMP) – RTX 4060'ta hız ve bellek

Çıktılar:
    models/ifade/<model>.pt                 en iyi ağırlıklar + meta bilgi
    sonuclar/h4/<model>/gecmis.csv          epoch başına kayıp / doğruluk
    sonuclar/h4/<model>/egriler.png         kayıp ve doğruluk eğrileri
    sonuclar/h4/<model>/test.json           test doğruluğu, makro F1, sınıf başına F1, süre
    sonuclar/h4/<model>/karmasiklik.png     karmaşıklık matrisi
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from expression import (CLASSES, CLASSES_TR, MODEL_DIR, SPECS, build_model,  # noqa: E402
                        load_split, to_model_input)

ALL = ["cnn", "mobilenet_v3", "efficientnet_b0", "resnet50"]


def class_weights(y, mode):
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    if mode == "none":
        return None
    w = counts.sum() / (len(CLASSES) * counts)
    if mode == "sqrt":
        w = np.sqrt(w)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def evaluate(model, name, X, Y, crit, bs=256):
    model.eval()
    tot, correct, n, preds = 0.0, 0, 0, []
    for i in range(0, len(X), bs):
        x = to_model_input(X[i:i + bs], name)
        y = Y[i:i + bs]
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            out = model(x)
        loss = crit(out.float(), y)
        tot += loss.item() * len(y)
        p = out.argmax(1)
        correct += (p == y).sum().item()
        n += len(y)
        preds.append(p.cpu())
    return tot / n, correct / n, torch.cat(preds).numpy()


def set_trainable(model, head_params, head_only):
    head = {id(p) for p in head_params}
    for p in model.parameters():
        p.requires_grad = (id(p) in head) or not head_only


def train_one(name, data, args, dev):
    Xtr, Ytr, Xva, Yva, Xte, Yte = data
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model, head, cam_layer = build_model(name)
    model.to(dev)
    w = class_weights(Ytr.cpu().numpy(), args.class_weight)
    crit = nn.CrossEntropyLoss(weight=None if w is None else w.to(dev),
                               label_smoothing=args.label_smoothing)
    eval_crit = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    out_dir = os.path.join(ROOT, "sonuclar", "h4", name)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    ck_path = os.path.join(MODEL_DIR, f"{name}.pt")

    pretrained = name != "cnn"
    phases = []
    if pretrained and args.warmup > 0:
        phases.append(("ısınma (yalnız son katman)", True, args.warmup, args.lr_head))
    phases.append(("ince ayar (tüm ağ)" if pretrained else "sıfırdan eğitim", False,
                   args.epochs, args.lr if pretrained else args.lr_scratch))

    hist, best, bad, epoch = [], float("inf"), 0, 0
    t_start = time.perf_counter()
    for pname, head_only, n_ep, lr in phases:
        set_trainable(model, head, head_only)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=args.wd)
        steps = n_ep * int(np.ceil(len(Xtr) / args.bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                    pct_start=0.15)
        print(f"[{name}] {pname}: {n_ep} epoch, lr={lr}")
        bad = 0
        for _ in range(n_ep):
            epoch += 1
            model.train()
            t0 = time.perf_counter()
            perm = torch.randperm(len(Xtr), device=dev)
            tl, tc, tn = 0.0, 0, 0
            for i in range(0, len(Xtr), args.bs):
                idx = perm[i:i + args.bs]
                x = to_model_input(Xtr[idx], name, train=True)
                y = Ytr[idx]
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    out = model(x)
                    loss = crit(out.float(), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tl += loss.item() * len(y)
                tc += (out.argmax(1) == y).sum().item()
                tn += len(y)
            vl, va, _ = evaluate(model, name, Xva, Yva, eval_crit)
            dt = time.perf_counter() - t0
            hist.append(dict(epoch=epoch, asama=pname, egitim_kayip=tl / tn, egitim_dogruluk=tc / tn,
                             dogrulama_kayip=vl, dogrulama_dogruluk=va, sure_sn=dt))
            mark = ""
            if vl < best - 1e-4:
                best, bad = vl, 0
                torch.save({"model": name, "classes": CLASSES, "state_dict": model.state_dict(),
                            "spec": SPECS[name], "epoch": epoch, "val_loss": vl, "val_acc": va},
                           ck_path)
                mark = " *"
            else:
                bad += 1
            print(f"  epoch {epoch:2d}  eğitim {tl / tn:.3f}/{tc / tn:.3f}  "
                  f"doğrulama {vl:.3f}/{va:.3f}  {dt:.0f} sn{mark}", flush=True)
            pd.DataFrame(hist).to_csv(os.path.join(out_dir, "gecmis.csv"), index=False,
                                      float_format="%.4f")
            if not head_only and bad >= args.patience:
                print(f"  erken durdurma: doğrulama kaybı {args.patience} epoch iyileşmedi")
                break
    train_time = time.perf_counter() - t_start

    # En iyi ağırlıklarla test (test kümesine yalnız burada bakılır)
    ck = torch.load(ck_path, map_location=dev, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    _, test_acc, pred = evaluate(model, name, Xte, Yte, eval_crit)
    y = Yte.cpu().numpy()
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    rep = classification_report(y, pred, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    n_params = sum(p.numel() for p in model.parameters())
    cpu_ms = cpu_latency(name, model)
    res = {"model": name, "test_dogruluk": test_acc,
           "makro_f1": f1_score(y, pred, average="macro"),
           "sinif_f1": {c: rep[c]["f1-score"] for c in CLASSES},
           "en_iyi_epoch": ck["epoch"], "epoch_sayisi": epoch,
           "egitim_suresi_dk": train_time / 60, "parametre_milyon": n_params / 1e6,
           "dosya_mb": os.path.getsize(ck_path) / 1e6, "cpu_ms_kare": cpu_ms,
           "giris": f"{SPECS[name][0]}x{SPECS[name][0]}x{SPECS[name][1]}"}
    with open(os.path.join(out_dir, "test.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    plot_curves(pd.DataFrame(hist), name, os.path.join(out_dir, "egriler.png"))
    plot_cm(cm, name, test_acc, os.path.join(out_dir, "karmasiklik.png"))
    print(f"[{name}] TEST doğruluğu %{100 * test_acc:.1f}, makro F1 {res['makro_f1']:.3f}, "
          f"CPU {cpu_ms:.1f} ms/kare, eğitim {train_time / 60:.1f} dk")
    return res


def cpu_latency(name, model, n=30):
    """CPU'da tek yüz için tahmin süresi (ms) – H5'teki "5 dk video < 3 dk" hedefi için."""
    import copy
    m = copy.deepcopy(model).float().cpu().eval()
    x = to_model_input(torch.zeros(1, 48, 48, dtype=torch.uint8), name)
    with torch.no_grad():
        for _ in range(3):
            m(x)
        t0 = time.perf_counter()
        for _ in range(n):
            m(x)
    return (time.perf_counter() - t0) / n * 1000


def plot_curves(h, name, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(h.epoch, h.egitim_kayip, label="Eğitim")
    ax[0].plot(h.epoch, h.dogrulama_kayip, label="Doğrulama")
    ax[0].set_title(f"{name} – kayıp")
    ax[1].plot(h.epoch, h.egitim_dogruluk, label="Eğitim")
    ax[1].plot(h.epoch, h.dogrulama_dogruluk, label="Doğrulama")
    ax[1].set_title(f"{name} – doğruluk")
    best = h.loc[h.dogrulama_kayip.idxmin()].epoch
    for a in ax:
        a.axvline(best, color="#999", ls=":", label="En iyi (erken durdurma)")
        a.set_xlabel("Epoch")
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_cm(cm, name, acc, path):
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES_TR, rotation=45)
    ax.set_yticks(range(len(CLASSES)), CLASSES_TR)
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(f"{name} – test doğruluğu %{100 * acc:.1f}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hepsi", choices=ALL + ["hepsi"])
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "fer2013_split"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4, help="ince ayar öğrenme oranı")
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-scratch", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--class-weight", default="sqrt", choices=["none", "sqrt", "balanced"])
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="hızlı deneme için eğitim örneği sınırı")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'}")
    t0 = time.perf_counter()
    arrays = []
    for split in ("train", "val", "test"):
        X, Y = load_split(args.data, split)
        if args.limit and split == "train":
            idx = np.random.default_rng(0).permutation(len(X))[:args.limit]
            X, Y = X[idx], Y[idx]
        arrays += [torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev)]
        print(f"  {split}: {len(X)} görüntü")
    print(f"Veri yüklendi ({time.perf_counter() - t0:.0f} sn)")
    names = ALL if args.model == "hepsi" else [args.model]
    results = [train_one(n, arrays, args, dev) for n in names]
    summ = os.path.join(ROOT, "sonuclar", "h4", "karsilastirma.csv")
    old = pd.read_csv(summ) if os.path.exists(summ) else pd.DataFrame()
    new = pd.DataFrame([{k: v for k, v in r.items() if k != "sinif_f1"} for r in results])
    if len(old):
        old = old[~old.model.isin(new.model)]
    pd.concat([old, new]).to_csv(summ, index=False, float_format="%.4f")
    print(f"Karşılaştırma tablosu: {summ}")


if __name__ == "__main__":
    main()
