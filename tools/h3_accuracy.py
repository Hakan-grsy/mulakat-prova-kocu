"""H3 başarı ölçütü – etiketli karelerde kameraya bakma tespiti doğruluğu (hedef ≥ %85).

sonuclar/<ad>/kalite.csv (sistemin kameraya_bakiyor: 1/0/boş) ile
data/kareler/<ad>/etiketler.csv (elle: e/h) t sütunu üzerinden eşleştirilir.
Sistemin karar veremediği kareler (yüz yok / göz kırpma) ayrıca sayılır; doğruluk
hem bu kareler hariç hem de "bakmıyor" sayılarak raporlanır.

Karşılaştırılan yöntemler (kalite.csv'de hangisi varsa):
  kameraya_bakiyor  MediaPipe (derin öğrenme, iris noktaları + baş pozu)
  klasik_bakiyor    Haar göz + Otsu göz bebeği (klasik görüntü işleme)
  yolo_bakiyor      YOLO-pose yüz noktaları (varsa)

Kullanım:
    python tools/h3_accuracy.py
    python tools/h3_accuracy.py --videolar normal kenarda
"""
import argparse
import os

import numpy as np
import pandas as pd


METHODS = {"kameraya_bakiyor": "MediaPipe", "klasik_bakiyor": "Haar+Otsu (klasik)",
           "yolo_bakiyor": "YOLO-pose"}


def load_pair(name, sonuclar, kareler, col="kameraya_bakiyor"):
    s = pd.read_csv(os.path.join(sonuclar, name, "kalite.csv"))
    if col not in s.columns:
        return None
    lab = pd.read_csv(os.path.join(kareler, name, "etiketler.csv"), dtype=str)
    lab = lab[lab.kameraya_bakiyor.isin(["e", "h"])]
    s["tk"] = s.t.round().astype(int)
    lab["tk"] = lab.t.astype(float).round().astype(int)
    m = s[["tk", col]].rename(columns={col: "kameraya_bakiyor"}).merge(
        lab[["tk", "kameraya_bakiyor"]], on="tk", suffixes=("_sys", "_lab"))
    m["video"] = name
    return m


def report(m, scope):
    y = (m.kameraya_bakiyor_lab == "e").to_numpy()
    p = m.kameraya_bakiyor_sys.to_numpy(dtype=float)
    decided = ~np.isnan(p)
    acc_dec = ((p[decided] == 1) == y[decided]).mean() if decided.any() else np.nan
    acc_all = ((np.nan_to_num(p, nan=0) == 1) == y).mean()
    tp = ((p == 1) & y).sum()
    fp = ((p == 1) & ~y).sum()
    fn = ((p != 1) & y).sum()
    return {"video": scope, "kare": len(m), "karar_yok": int((~decided).sum()),
            "dogruluk_kararli": acc_dec, "dogruluk_tum": acc_all,
            "kesinlik": tp / (tp + fp) if tp + fp else np.nan,
            "duyarlilik": tp / (tp + fn) if tp + fn else np.nan,
            "etiket_bakiyor_orani": y.mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sonuclar", default="sonuclar")
    ap.add_argument("--kareler", default=os.path.join("data", "kareler"))
    ap.add_argument("--videolar", nargs="*")
    args = ap.parse_args()
    names = args.videolar or sorted(
        d for d in os.listdir(args.kareler)
        if os.path.exists(os.path.join(args.kareler, d, "etiketler.csv"))
        and os.path.exists(os.path.join(args.sonuclar, d, "kalite.csv")))
    if not names:
        raise SystemExit("Hem kalite.csv hem etiketler.csv olan video bulunamadı.")
    rows = []
    for col, label in METHODS.items():
        pairs = [(n, load_pair(n, args.sonuclar, args.kareler, col)) for n in names]
        pairs = [(n, p) for n, p in pairs if p is not None and len(p)]
        if not pairs:
            continue
        m = pd.concat([p for _, p in pairs], ignore_index=True)
        rows.append(dict(yontem=label, **report(m, "TÜMÜ")))
        rows += [dict(yontem=label, **report(p, n)) for n, p in pairs]
    if not rows:
        raise SystemExit("Göz teması etiketlenmiş kare yok (label_frames.py ile e/h girin).")
    res = pd.DataFrame(rows)
    out = os.path.join(args.sonuclar, "h3_dogruluk.csv")
    res.to_csv(out, index=False, float_format="%.3f", encoding="utf-8")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    for _, r in res[res.video == "TÜMÜ"].iterrows():
        acc = r.dogruluk_kararli
        print(f"{r.yontem:<20} doğruluk %{100 * acc:.1f} -> hedef ≥ %85: "
              f"{'SAĞLANDI' if acc >= 0.85 else 'henüz sağlanmadı'}")
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
