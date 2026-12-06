"""H1 – ChaLearn First Impressions v2'den seed sabit rastgele N klip seçer.

Seçilen klipler H2 eşik kalibrasyonu ve H3 testleri için kullanılır.
Kişilik / "mülakata çağrılır mı" etiketleri KULLANILMAZ (proje kişiyi yargılamaz).

Kullanım:
    python tools/sample_chalearn.py --src data/chalearn --n 50
Çıktı: data/chalearn_ornek/*.mp4 + liste.csv
"""
import argparse
import csv
import os
import random
import shutil

VID_EXT = (".mp4", ".avi", ".mov", ".mkv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join("data", "chalearn"))
    ap.add_argument("--out", default=os.path.join("data", "chalearn_ornek"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    vids = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(args.src)
                  for f in fs if f.lower().endswith(VID_EXT))
    if not vids:
        raise SystemExit(f"{args.src} altında video bulunamadı (zip'leri önce açın).")
    pick = random.Random(args.seed).sample(vids, min(args.n, len(vids)))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "liste.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sira", "dosya", "kaynak"])
        for i, p in enumerate(pick):
            shutil.copy2(p, os.path.join(args.out, os.path.basename(p)))
            w.writerow([i, os.path.basename(p), os.path.relpath(p, args.src)])
    print(f"{len(vids)} klipten {len(pick)} tanesi seçildi (seed={args.seed}) -> {args.out}")


if __name__ == "__main__":
    main()
