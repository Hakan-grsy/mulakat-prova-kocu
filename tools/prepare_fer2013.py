"""H1 – FER-2013'ü birleştirip seed sabit, sınıf oranlarını koruyarak %70/%15/%15 böler.

Kaggle'daki FER-2013 klasör yapısı beklenir:
    data/fer2013/train/<sınıf>/*.png
    data/fer2013/test/<sınıf>/*.png
(sınıflar: angry, disgust, fear, happy, neutral, sad, surprise)

Kullanım:
    python tools/prepare_fer2013.py --src data/fer2013 --out data/fer2013_split

Çıktı:
    data/fer2013_split/{train,val,test}/<sınıf>/...
    data/fer2013_split/dagilim.csv   (sınıf x bölüm sayıları — rapora girer)
"""
import argparse
import csv
import os
import random
import shutil
from collections import defaultdict

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")
RATIOS = (("train", 0.70), ("val", 0.15), ("test", 0.15))


def collect(src):
    by_class = defaultdict(list)
    for split in sorted(os.listdir(src)):
        split_dir = os.path.join(src, split)
        if not os.path.isdir(split_dir):
            continue
        for cls in sorted(os.listdir(split_dir)):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fn in sorted(os.listdir(cls_dir)):
                if fn.lower().endswith(IMG_EXT):
                    by_class[cls].append(os.path.join(cls_dir, fn))
    return by_class


def split_list(items, rng):
    items = items[:]
    rng.shuffle(items)
    n = len(items)
    n_train = round(n * RATIOS[0][1])
    n_val = round(n * RATIOS[1][1])
    return {"train": items[:n_train], "val": items[n_train:n_train + n_val],
            "test": items[n_train + n_val:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/fer2013")
    ap.add_argument("--out", default="data/fer2013_split")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    by_class = collect(args.src)
    if not by_class:
        raise SystemExit(f"{args.src} altında sınıf klasörü bulunamadı.")
    if os.path.exists(args.out) and os.listdir(args.out):
        raise SystemExit(f"{args.out} boş değil; yeniden bölmek için önce silin.")

    rng = random.Random(args.seed)
    table = []
    for cls in sorted(by_class):
        parts = split_list(by_class[cls], rng)
        row = {"sinif": cls}
        for split, files in parts.items():
            dst_dir = os.path.join(args.out, split, cls)
            os.makedirs(dst_dir, exist_ok=True)
            for i, f in enumerate(files):
                # Kaynak train/test'te aynı ad olabilir; çakışmayı önlemek için yeniden adlandır
                ext = os.path.splitext(f)[1]
                shutil.copy2(f, os.path.join(dst_dir, f"{cls}_{i:05d}{ext}"))
            row[split] = len(files)
        row["toplam"] = sum(len(v) for v in parts.values())
        table.append(row)

    total = {"sinif": "TOPLAM"}
    for k in ("train", "val", "test", "toplam"):
        total[k] = sum(r[k] for r in table)
    table.append(total)
    with open(os.path.join(args.out, "dagilim.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sinif", "train", "val", "test", "toplam"])
        w.writeheader()
        w.writerows(table)

    print(f"{'Sınıf':<10}{'train':>8}{'val':>8}{'test':>8}{'toplam':>9}")
    for r in table:
        print(f"{r['sinif']:<10}{r['train']:>8}{r['val']:>8}{r['test']:>8}{r['toplam']:>9}")
    print(f"seed={args.seed} -> {args.out}")


if __name__ == "__main__":
    main()
