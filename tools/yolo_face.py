"""YOLO26 ile yüz ve göz tespit modeli eğitimi ve Haar Cascade ile karşılaştırma.

Dersteki YOLO uygulamalarının (10_veri_seti_hazirla.py: topla/etiketle/böl,
09_kucuk_veri_egitim.py: eğit + mAP) projeye uyarlanmışı.

Adımlar:
  1) hazirla  : GENKI-4K'nın 4.000 farklı kişiye ait fotoğrafları MediaPipe yüz noktalarıyla
                otomatik etiketlenir (sınıflar: 0 yuz, 1 goz) ve %70/%15/%15 bölünür.
                Derste "etiketle" komutunun YOLOE ile yaptığı otomatik etiketlemenin benzeri;
                etiketler kontrol için ornek_etiketler.jpg'ye çizilir.
  2) egit     : önceden eğitilmiş yolo26n.pt ile transfer öğrenme, erken durdurma.
  3) karsilastir : test görüntülerinde Haar (yüz + göz) ile YOLO'nun bulma oranı (IoU ≥ 0.5)
                   ve CPU süresi; sonuclar/yolo_yuz/karsilastirma.csv

Kullanım:
    python tools/yolo_face.py hazirla
    python tools/yolo_face.py egit --epochs 40
    python tools/yolo_face.py karsilastir
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import time

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DS = os.path.join(ROOT, "data", "yolo_yuz")
OUT = os.path.join(ROOT, "sonuclar", "yolo_yuz")
MODEL = os.path.join(ROOT, "models", "yolo", "yolo_yuz_goz.pt")
NAMES = ["yuz", "goz"]
# MediaPipe göz konturları
EYE_IDX = [[33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
           [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]]


def boxes_from_landmarks(pts, W, H):
    """(sınıf, x0, y0, x1, y1) listesi."""
    out = []
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    out.append((0, x0, y0, x1, y1))
    for idx in EYE_IDX:
        e = pts[idx]
        ex0, ey0 = e.min(0)
        ex1, ey1 = e.max(0)
        w = ex1 - ex0
        cx, cy = (ex0 + ex1) / 2, (ey0 + ey1) / 2
        bw, bh = w * 1.35, max(ey1 - ey0, 0.45 * w) * 1.6
        out.append((1, cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
    return [(c, max(0, a), max(0, b), min(W, d), min(H, e)) for c, a, b, d, e in out]


def cmd_hazirla(args):
    from gaze import GazeAnalyzer
    src = os.path.join(args.genki, "files")
    files = sorted(os.listdir(src))
    rng = random.Random(42)
    rng.shuffle(files)
    n = len(files)
    splits = {"train": files[:int(.7 * n)], "val": files[int(.7 * n):int(.85 * n)],
              "test": files[int(.85 * n):]}
    if os.path.exists(DS):
        shutil.rmtree(DS)
    kept = {}
    samples = []
    with GazeAnalyzer() as ga:
        for sp, fl in splits.items():
            os.makedirs(os.path.join(DS, "images", sp))
            os.makedirs(os.path.join(DS, "labels", sp))
            kept[sp] = 0
            for f in fl:
                img = cv2.imread(os.path.join(src, f))
                if img is None:
                    continue
                r = ga.analyze(img)
                if r.get("landmarks") is None:
                    continue  # etiketlenemeyen görüntü atlanır
                H, W = img.shape[:2]
                bx = boxes_from_landmarks(r["landmarks"], W, H)
                shutil.copy2(os.path.join(src, f), os.path.join(DS, "images", sp, f))
                with open(os.path.join(DS, "labels", sp, f.rsplit(".", 1)[0] + ".txt"), "w") as fh:
                    for c, x0, y0, x1, y1 in bx:
                        fh.write(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                                 f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
                kept[sp] += 1
                if len(samples) < 16 and sp == "train":
                    vis = img.copy()
                    for c, x0, y0, x1, y1 in bx:
                        cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)),
                                      (0, 200, 0) if c == 0 else (255, 160, 0), 1)
                    samples.append(cv2.resize(vis, (160, 160)))
            print(f"  {sp}: {kept[sp]}/{len(fl)} görüntü etiketlendi")
    with open(os.path.join(DS, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(f"path: {DS.replace(os.sep, '/')}\ntrain: images/train\nval: images/val\n"
                 f"test: images/test\nnames:\n  0: yuz\n  1: goz\n")
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, "ornek_etiketler.jpg"),
                np.vstack([np.hstack(samples[i:i + 8]) for i in range(0, 16, 8)]))
    print(f"Veri seti: {DS}")


def cmd_egit(args):
    import torch
    from ultralytics import YOLO
    model = YOLO(os.path.join(ROOT, "models", "yolo", "yolo26n.pt"))
    t0 = time.perf_counter()
    model.train(data=os.path.join(DS, "data.yaml"), epochs=args.epochs, imgsz=args.imgsz,
                batch=32, patience=8, project=OUT, name="egitim", exist_ok=True, seed=42,
                device=0 if torch.cuda.is_available() else "cpu", workers=4, plots=True)
    print(f"Eğitim süresi {(time.perf_counter() - t0) / 60:.1f} dk")
    shutil.copy2(os.path.join(OUT, "egitim", "weights", "best.pt"), MODEL)
    m = YOLO(MODEL)
    met = m.val(data=os.path.join(DS, "data.yaml"), split="test", imgsz=args.imgsz,
                project=OUT, name="test", exist_ok=True, plots=True)
    res = {"mAP50": met.box.map50, "mAP50_95": met.box.map,
           "yuz_mAP50": met.box.ap50[0], "goz_mAP50": met.box.ap50[1]}
    pd.DataFrame([res]).to_csv(os.path.join(OUT, "test_map.csv"), index=False, float_format="%.4f")
    print(res)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def matched(gts, preds, thr=0.5):
    used, hit = set(), 0
    for g in gts:
        best, bi = 0, None
        for i, p in enumerate(preds):
            if i in used:
                continue
            v = iou(g, p)
            if v > best:
                best, bi = v, i
        if best >= thr:
            used.add(bi)
            hit += 1
    return hit, len(preds) - len(used)


def cmd_karsilastir(args):
    from ultralytics import YOLO
    from eyes_classic import detect_eyes, load_eye_cascade
    from quality import QualityConfig, detect_face, load_cascade
    yolo = YOLO(MODEL)
    fc, ec = load_cascade(), load_eye_cascade()
    cfg = QualityConfig(haar_min_rel=0.2)
    img_dir = os.path.join(DS, "images", "test")
    stats = {k: [0, 0, 0] for k in ("haar_yuz", "yolo_yuz", "haar_goz", "yolo_goz")}  # bulunan, gt, yanlış
    times = {"haar": [], "yolo": []}
    for f in sorted(os.listdir(img_dir)):
        img = cv2.imread(os.path.join(img_dir, f))
        H, W = img.shape[:2]
        gt = {0: [], 1: []}
        for line in open(os.path.join(DS, "labels", "test", f.rsplit(".", 1)[0] + ".txt")):
            c, cx, cy, w, h = map(float, line.split())
            gt[int(c)].append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
        t = time.perf_counter()
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face = detect_face(g, fc, cfg, img)
        eyes = detect_eyes(g, face, ec) if face else []
        times["haar"].append(time.perf_counter() - t)
        hf = [(face[0], face[1], face[0] + face[2], face[1] + face[3])] if face else []
        he = [(x, y, x + w, y + h) for x, y, w, h in eyes]
        t = time.perf_counter()
        r = yolo.predict(img, imgsz=args.imgsz, conf=0.4, device="cpu", verbose=False)[0]
        times["yolo"].append(time.perf_counter() - t)
        b = r.boxes.xyxy.cpu().numpy()
        c = r.boxes.cls.cpu().numpy().astype(int)
        yf = [tuple(x) for x in b[c == 0][:1]]
        ye = [tuple(x) for x in b[c == 1][:2]]
        # Haar yüz kutusu yalnız yüzün ortasını kapsar; IoU eşiği yüz için 0.3
        for key, gts, preds, thr in (("haar_yuz", gt[0], hf, 0.3), ("yolo_yuz", gt[0], yf, 0.3),
                                     ("haar_goz", gt[1], he, 0.3), ("yolo_goz", gt[1], ye, 0.3)):
            h_, fp = matched(gts, preds, thr)
            stats[key][0] += h_
            stats[key][1] += len(gts)
            stats[key][2] += fp
    rows = []
    for key, (hit, n, fp) in stats.items():
        meth, obj = key.split("_")
        rows.append({"yontem": "Haar Cascade" if meth == "haar" else "YOLO26n (eğitilen)",
                     "nesne": obj, "bulma_orani": hit / max(1, n), "yanlis_tespit": fp,
                     "cpu_ms": 1000 * float(np.mean(times[meth]))})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "karsilastirma.csv"), index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("hazirla")
    p.add_argument("--genki", default=os.path.join(ROOT, "data", "genki4k"))
    p = sub.add_parser("egit")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--imgsz", type=int, default=320)
    p = sub.add_parser("karsilastir")
    p.add_argument("--imgsz", type=int, default=320)
    args = ap.parse_args()
    {"hazirla": cmd_hazirla, "egit": cmd_egit, "karsilastir": cmd_karsilastir}[args.cmd](args)


if __name__ == "__main__":
    main()
