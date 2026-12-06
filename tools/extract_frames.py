"""H1 – Videodan saniyede 1 kare çıkarır ve boş bir etiketler.csv şablonu oluşturur.

Kullanım:
    python tools/extract_frames.py --video videolar/prova1.mp4
    (varsayılan çıktı: data/kareler/prova1/)

Kare zamanları analyze_video.py ile aynıdır (t = 0, 1, 2 ... sn), böylece
etiketler ile sistem çıktısı t sütunu üzerinden eşleştirilir.
"""
import argparse
import csv
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from analyze_video import iter_frames  # noqa: E402

LABEL_COLS = ["dosya", "t", "kameraya_bakiyor", "ifade", "isik_sorun", "netlik_sorun", "kadraj_sorun"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out")
    ap.add_argument("--step", type=float, default=1.0, help="saniye")
    args = ap.parse_args()
    name = os.path.splitext(os.path.basename(args.video))[0]
    out = args.out or os.path.join("data", "kareler", name)
    os.makedirs(out, exist_ok=True)

    rows = []
    for t, frame in iter_frames(args.video, args.step):
        fn = f"t{int(round(t)):04d}.jpg"
        cv2.imwrite(os.path.join(out, fn), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append({"dosya": fn, "t": t})

    csv_path = os.path.join(out, "etiketler.csv")
    if os.path.exists(csv_path):
        print(f"{csv_path} zaten var, üzerine yazılmadı.")
    else:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LABEL_COLS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in LABEL_COLS})
    print(f"{len(rows)} kare -> {out}")


if __name__ == "__main__":
    main()
