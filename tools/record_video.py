"""Kendi prova videolarını webcam'den kaydetmek için basit araç (canlı kalite uyarılı).

Kullanım:
    python tools/record_video.py --name normal
    python tools/record_video.py --name karanlik --kamera 0

Pencerede:
    r   kaydı başlat / durdur
    q   çık
Önizlemede H2 kalite modülünün uyarıları canlı gösterilir (kayda yazılmaz).
Videolar videolar/<ad>.mp4 olarak kaydedilir; hiçbir yere gönderilmez.

Önerilen çekimler (her biri 30–60 sn):
    normal, karanlik, pencereye_karsi, cok_yakin, uzak, kenarda, bulanik, yan_isik
"""
import argparse
import os
import sys
import time
from collections import deque

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from quality import QualityConfig, analyze_frame, draw_overlay, load_cascade  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--outdir", default="videolar")
    args = ap.parse_args()

    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.kamera, backend)
    if not cap.isOpened():
        raise SystemExit("Kamera açılamadı.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, f"{args.name}.mp4")

    cascade, cfg = load_cascade(), QualityConfig()
    writer, t0, last, n_live = None, None, None, 0
    stamps = deque(maxlen=60)  # gerçek kare hızını ölçmek için (kameranın bildirdiği fps çoğu zaman yanlış)
    print("r = kaydı başlat/durdur, q = çık")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        stamps.append(time.time())
        if writer is not None:
            writer.write(frame)
        # Canlı kalite kontrolü: her 5 karede bir (hafif tutmak için)
        n_live += 1
        if last is None or n_live % 5 == 0:
            last = analyze_frame(frame, cascade, cfg)
        vis = draw_overlay(frame, last)
        if writer is not None:
            cv2.circle(vis, (vis.shape[1] - 30, 30), 10, (0, 0, 255), -1)
            cv2.putText(vis, f"KAYIT {time.time() - t0:5.1f}s", (vis.shape[1] - 200, 37),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("Prova kaydi", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            if writer is None:
                h, w = frame.shape[:2]
                fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 10 else 30
                fps = min(max(fps, 5), 60)
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                t0 = time.time()
                print(f"Kayıt başladı -> {path}")
            else:
                writer.release()
                writer = None
                print(f"Kayıt bitti ({time.time() - t0:.1f} sn): {path}")
        elif key == ord("q"):
            break
    if writer is not None:
        writer.release()
        print(f"Kayıt bitti: {path}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
