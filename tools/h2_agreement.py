"""H2 başarı ölçütü – sistem uyarılarının elle etiketlerle uyumu (hedef ≥ %90).

Her video için sonuclar/<ad>/kalite.csv ile data/kareler/<ad>/etiketler.csv
t sütunu üzerinden eşleştirilir; ışık, netlik, kadraj kategorileri için
doğruluk (uyum), kesinlik ve duyarlılık hesaplanır.

Kullanım:
    python tools/h2_agreement.py                       # eşleşen tüm videolar
    python tools/h2_agreement.py --videolar prova1 prova2
Çıktı: ekrana tablo + sonuclar/h2_uyum.csv
"""
import argparse
import os

import pandas as pd

CATS = ["isik", "netlik", "kadraj"]


def load_pair(name, sonuclar, kareler):
    sys_df = pd.read_csv(os.path.join(sonuclar, name, "kalite.csv"))
    lab = pd.read_csv(os.path.join(kareler, name, "etiketler.csv"), dtype=str)
    lab = lab[lab[[f"{c}_sorun" for c in CATS]].notna().all(axis=1)]
    lab = lab[lab["isik_sorun"].str.strip() != ""]
    sys_df["tk"] = sys_df.t.round().astype(int)
    lab["tk"] = lab.t.astype(float).round().astype(int)
    m = sys_df.merge(lab, on="tk", suffixes=("_sys", "_lab"))
    m["video"] = name
    return m


def metrics(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = tp + tn + fp + fn
    return {"n": n, "uyum": (tp + tn) / n if n else float("nan"),
            "kesinlik": tp / (tp + fp) if tp + fp else float("nan"),
            "duyarlilik": tp / (tp + fn) if tp + fn else float("nan"),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn}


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

    m = pd.concat([load_pair(n, args.sonuclar, args.kareler) for n in names], ignore_index=True)
    rows = []
    for scope, sub in [("TÜMÜ", m)] + list(m.groupby("video")):
        for c in CATS:
            r = metrics(sub[f"{c}_sorun_lab"].astype(int), sub[f"{c}_sorun_sys"].astype(int))
            rows.append({"video": scope, "kategori": c, **r})
        # Kare düzeyinde: üç kategorinin tamamı aynıysa uyumlu
        all_ok = (sub[[f"{c}_sorun_lab" for c in CATS]].astype(int).values ==
                  sub[[f"{c}_sorun_sys" for c in CATS]].astype(int).values).all(axis=1)
        rows.append({"video": scope, "kategori": "hepsi (kare)", "n": len(sub), "uyum": all_ok.mean()})
    res = pd.DataFrame(rows)
    os.makedirs(args.sonuclar, exist_ok=True)
    out = os.path.join(args.sonuclar, "h2_uyum.csv")
    res.to_csv(out, index=False, float_format="%.3f", encoding="utf-8")

    pd.set_option("display.width", 120)
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    tot = res[(res.video == "TÜMÜ") & res.kategori.isin(CATS)]
    mean_acc = (tot.uyum * tot.n).sum() / tot.n.sum()
    print(f"\nOrtalama uyum (3 kategori): %{100 * mean_acc:.1f}  -> hedef ≥ %90: "
          f"{'SAĞLANDI' if mean_acc >= 0.90 else 'henüz sağlanmadı'}")
    print(f"Kaydedildi: {out}")


if __name__ == "__main__":
    main()
