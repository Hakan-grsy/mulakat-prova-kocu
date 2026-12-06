"""H1 – Çıkarılan kareleri OpenCV penceresinde klavyeyle hızlıca etiketler.

Kullanım:
    python tools/label_frames.py --dir data/kareler/prova1

Kısayollar:
    e / h      kameraya bakıyor: evet / hayır
    1 / 2 / 3  ifade: 1=gülümseme  2=nötr  3=diğer
    i          ışık sorunu var/yok (aç/kapa)
    n          netlik (bulanıklık) sorunu var/yok
    k          kadraj sorunu var/yok (yüz yok, çok yakın/uzak, kenarda)
    Boşluk / Enter / d   kaydet ve sonraki kare
    a / Backspace        önceki kare
    c          önceki karenin etiketlerini bu kareye kopyala
    q / Esc    kaydet ve çık

Sorun bayrakları işaretlenmezse 0 (sorun yok) kabul edilir.
Her geçişte etiketler.csv'ye yazılır; yarıda bırakılıp kaldığı yerden devam edilebilir.
"""
import argparse
import csv
import os

import cv2
import numpy as np

COLS = ["dosya", "t", "kameraya_bakiyor", "ifade", "isik_sorun", "netlik_sorun", "kadraj_sorun"]
IFADE = {"1": "gulumseme", "2": "notr", "3": "diger"}
FLAG_KEYS = {"i": "isik_sorun", "n": "netlik_sorun", "k": "kadraj_sorun"}


def load(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(csv_path, rows):
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLS})
    os.replace(tmp, csv_path)


def render(img, row, idx, n):
    h, w = img.shape[:2]
    scale = 720 / max(h, w)
    vis = cv2.resize(img, (int(w * scale), int(h * scale)))
    panel = np.full((150, vis.shape[1], 3), 30, np.uint8)
    lines = [
        f"[{idx + 1}/{n}] {row['dosya']}  t={row['t']}s",
        f"Kameraya bakiyor (e/h): {row.get('kameraya_bakiyor') or '-'}    "
        f"Ifade (1/2/3): {row.get('ifade') or '-'}",
        f"Isik sorunu (i): {row.get('isik_sorun') or '0'}   Netlik (n): {row.get('netlik_sorun') or '0'}   "
        f"Kadraj (k): {row.get('kadraj_sorun') or '0'}",
        "Bosluk=sonraki  a=onceki  c=oncekini kopyala  q=cik",
    ]
    for i, s in enumerate(lines):
        cv2.putText(panel, s, (10, 30 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([vis, panel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="extract_frames.py çıktı klasörü")
    args = ap.parse_args()
    csv_path = os.path.join(args.dir, "etiketler.csv")
    rows = load(csv_path)
    if not rows:
        raise SystemExit("etiketler.csv boş.")
    # İlk etiketlenmemiş kareden başla
    idx = next((i for i, r in enumerate(rows) if not r.get("kameraya_bakiyor")), 0)
    win = "Etiketleme"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    while True:
        row = rows[idx]
        img = cv2.imread(os.path.join(args.dir, row["dosya"]))
        if img is None:
            img = np.zeros((480, 640, 3), np.uint8)
        cv2.imshow(win, render(img, row, idx, len(rows)))
        key = cv2.waitKeyEx(0)
        ch = chr(key & 0xFF).lower() if (key & 0xFF) < 128 else ""

        if ch in ("e", "h"):
            row["kameraya_bakiyor"] = ch
        elif ch in IFADE:
            row["ifade"] = IFADE[ch]
        elif ch in FLAG_KEYS:
            col = FLAG_KEYS[ch]
            row[col] = "0" if row.get(col) == "1" else "1"
        elif ch == "c" and idx > 0:
            for c in COLS[2:]:
                row[c] = rows[idx - 1].get(c, "")
        elif ch in (" ", "d") or key == 13:
            for c in FLAG_KEYS.values():
                row[c] = row.get(c) or "0"
            save(csv_path, rows)
            if idx < len(rows) - 1:
                idx += 1
            else:
                print("Son kareye gelindi.")
        elif ch == "a" or key == 8:
            idx = max(0, idx - 1)
        elif ch == "q" or key == 27:
            save(csv_path, rows)
            break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            save(csv_path, rows)
            break

    cv2.destroyAllWindows()
    done = sum(1 for r in rows if r.get("kameraya_bakiyor"))
    print(f"Kaydedildi: {csv_path}  ({done}/{len(rows)} kare etiketli)")


if __name__ == "__main__":
    main()
