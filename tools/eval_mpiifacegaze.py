"""H3 – MPIIFaceGaze ile bakış tahmininin değerlendirilmesi ve kalibrasyonu.

MPIIFaceGaze (Zhang vd., 2017): 15 kişi (p00–p14), dizüstü webcam görüntüleri ve her
görüntü için gerçek 3B bakış hedefi. Elle etiketleme gerekmez.

Beklenen yapı (indirilen arşiv açıldıktan sonra):
    data/MPIIFaceGaze/p00/p00.txt
    data/MPIIFaceGaze/p00/day01/0005.jpg ...

pXX.txt satırı (28 alan): görüntü yolu | ekrandaki bakış noktası (2) | 6 yüz noktası (12) |
baş pozu (6) | yüz merkezi fc (3) | bakış hedefi gt (3) | değerlendirme gözü (1).
Gerçek bakış yönü = gt - fc (kamera koordinatları, mm).

Yapılanlar:
  1. Her kişiden seed sabit N görüntü seçilir, GazeAnalyzer (kalibrasyonsuz) ile işlenir.
  2. Gerçek bakışın kameraya göre yatay/dikey açısı hesaplanır (0,0 = kameraya bakıyor).
  3. Doğrusal kalibrasyon: açı_yatay ~ a*yaw + b*(göz_yatay-0.5) + c (dikey için pitch ile).
     Başarı "bir kişiyi dışarıda bırak" çapraz doğrulamasıyla ölçülür (eğitilmeyen kişide test).
  4. --save ile tüm veriden öğrenilen katsayılar models/gaze_calib.json'a yazılır.

Kullanım:
    python tools/eval_mpiifacegaze.py --root data/MPIIFaceGaze --per-person 150 --save
Çıktı: sonuclar/h3_mpiifacegaze.csv (görüntü başına) + ekrana özet
"""
import argparse
import json
import math
import os
import random
import sys

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from gaze import BLENDSHAPES, CALIB_PATH, EYE_LOOK, GazeAnalyzer, GazeConfig  # noqa: E402


def read_annotations(person_dir):
    pid = os.path.basename(person_dir)
    rows = []
    with open(os.path.join(person_dir, f"{pid}.txt"), encoding="utf-8") as f:
        for line in f:
            tok = line.split()
            if len(tok) < 27:
                continue
            fc = np.array(tok[21:24], float)
            gt = np.array(tok[24:27], float)
            rows.append({"kisi": pid, "dosya": tok[0], "fc": fc, "gt": gt})
    return rows


def _hv(v):
    """Vektörün yatay ve dikey açısı (derece). Kamera: x sağ, y aşağı, z ileri."""
    return math.degrees(math.atan2(v[0], -v[2])), math.degrees(math.atan2(v[1], -v[2]))


def gt_angles(fc, gt):
    """Gerçek bakışın kameraya göre açıları: (yatay, dikey, toplam açı)."""
    g = (gt - fc) / np.linalg.norm(gt - fc)
    c = -fc / np.linalg.norm(fc)
    gh, gv = _hv(g)
    ch, cv = _hv(c)
    total = math.degrees(math.acos(float(np.clip(np.dot(g, c), -1, 1))))
    return gh - ch, gv - cv, total


FEAT_H = ["yaw", "eye_h"] + list(EYE_LOOK)
FEAT_V = ["pitch", "eye_v"] + list(EYE_LOOK)


def _X(df, feats):
    cols = [df[f] - 0.5 if f in ("eye_h", "eye_v") else df[f] for f in feats]
    return np.c_[tuple(cols) + (np.ones(len(df)),)]


def fit_ext(df):
    """Genişletilmiş model: baş açısı + göz bebeği oranı + MediaPipe eyeLook* katsayıları."""
    wh = np.linalg.lstsq(_X(df, FEAT_H), df.gt_h, rcond=None)[0]
    wv = np.linalg.lstsq(_X(df, FEAT_V), df.gt_v, rcond=None)[0]
    return {"ozellik_h": FEAT_H, "w_h": [float(v) for v in wh],
            "ozellik_v": FEAT_V, "w_v": [float(v) for v in wv]}


def predict_ext(df, k):
    return _X(df, k["ozellik_h"]) @ np.array(k["w_h"]), _X(df, k["ozellik_v"]) @ np.array(k["w_v"])


def fit(df):
    """Yatay ve dikey için en küçük kareler katsayıları."""
    Xh = np.c_[df.yaw, df.eye_h - 0.5, np.ones(len(df))]
    Xv = np.c_[df.pitch, df.eye_v - 0.5, np.ones(len(df))]
    ah, bh, ch = np.linalg.lstsq(Xh, df.gt_h, rcond=None)[0]
    av, bv, cv = np.linalg.lstsq(Xv, df.gt_v, rcond=None)[0]
    return {"a_h": ah, "b_h": bh, "c_h": ch, "a_v": av, "b_v": bv, "c_v": cv}


def predict(df, k):
    ph = k["a_h"] * df.yaw + k["b_h"] * (df.eye_h - 0.5) + k["c_h"]
    pv = k["a_v"] * df.pitch + k["b_v"] * (df.eye_v - 0.5) + k["c_v"]
    return ph, pv


def binary_report(y_true, y_pred, label):
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    acc = (y_true == y_pred).mean()
    tpr = (y_pred & y_true).sum() / max(1, y_true.sum())
    tnr = (~y_pred & ~y_true).sum() / max(1, (~y_true).sum())
    print(f"  {label:<34} doğruluk %{100 * acc:5.1f} | dengeli %{100 * (tpr + tnr) / 2:5.1f} "
          f"| duyarlılık %{100 * tpr:5.1f} | özgüllük %{100 * tnr:5.1f}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("data", "MPIIFaceGaze"))
    ap.add_argument("--per-person", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tol", type=float, default=None, help="kameraya bakıyor eşiği (derece)")
    ap.add_argument("--save", action="store_true", help="katsayıları models/gaze_calib.json'a yaz")
    ap.add_argument("--out", default=os.path.join("sonuclar", "h3_mpiifacegaze.csv"))
    args = ap.parse_args()

    people = sorted(d for d in os.listdir(args.root) if d.startswith("p") and
                    os.path.isdir(os.path.join(args.root, d)))
    if not people:
        raise SystemExit(f"{args.root} altında p00..p14 klasörleri bulunamadı.")
    rng = random.Random(args.seed)
    samples = []
    for p in people:
        ann = read_annotations(os.path.join(args.root, p))
        samples += rng.sample(ann, min(args.per_person, len(ann)))
    print(f"{len(people)} kişi, {len(samples)} görüntü işlenecek...")

    cfg = GazeConfig()
    tol = args.tol if args.tol is not None else cfg.gaze_tol_deg
    rows = []
    # Kalibrasyonsuz ölçüm için var olmayan bir kalibrasyon yolu verilir
    with GazeAnalyzer(cfg=cfg, calib_path=os.path.join(ROOT, "models", "_yok_.json")) as ga:
        for i, s in enumerate(samples):
            img = cv2.imread(os.path.join(args.root, s["kisi"], s["dosya"]))
            if img is None:
                continue
            r = ga.analyze(img)
            gh, gv, total = gt_angles(s["fc"], s["gt"])
            rows.append({"kisi": s["kisi"], "dosya": s["dosya"], "yuz": r["face_found"],
                         "yaw": r["yaw"], "pitch": r["pitch"], "eye_h": r["eye_h"],
                         "eye_v": r["eye_v"], "blink": r["blink"],
                         "kalibrasyonsuz": r["kameraya_bakiyor"],
                         "gt_h": gh, "gt_v": gv, "gt_aci": total,
                         **{k: r[k] for k in BLENDSHAPES}})
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(samples)}")
    df = pd.DataFrame(rows)
    found = df[(df.yuz == 1) & df.yaw.notna()].copy()
    print(f"Yüz bulunan: {len(found)}/{len(df)} (%{100 * len(found) / max(1, len(df)):.1f})")
    if len(found) < 30:
        raise SystemExit("Değerlendirme için yeterli kare yok.")

    # Bir kişiyi dışarıda bırak çapraz doğrulama
    found = found.dropna(subset=list(EYE_LOOK))
    for c in ("pred_h", "pred_v", "pred2_h", "pred2_v"):
        found[c] = np.nan
    for p in people:
        test = found.kisi == p
        if test.sum() == 0 or (~test).sum() < 10:
            continue
        ph, pv = predict(found[test], fit(found[~test]))
        found.loc[test, "pred_h"] = ph
        found.loc[test, "pred_v"] = pv
        ph, pv = predict_ext(found[test], fit_ext(found[~test]))
        found.loc[test, "pred2_h"] = ph
        found.loc[test, "pred2_v"] = pv
    ev = found.dropna(subset=["pred_h"]).copy()
    err_h = (ev.pred_h - ev.gt_h).abs()
    err_v = (ev.pred_v - ev.gt_v).abs()
    ev["pred_aci"] = np.hypot(ev.pred_h, ev.pred_v)
    print("\nAçı hatası (bir kişiyi dışarıda bırak):")
    ev["pred2_aci"] = np.hypot(ev.pred2_h, ev.pred2_v)
    print(f"  basit model       : yatay ortalama mutlak hata {err_h.mean():.1f}°, dikey {err_v.mean():.1f}°")
    print(f"  genişletilmiş     : yatay {(ev.pred2_h - ev.gt_h).abs().mean():.1f}°, "
          f"dikey {(ev.pred2_v - ev.gt_v).abs().mean():.1f}°")

    y_true = ev.gt_aci <= tol
    print(f"\n'Kameraya bakıyor' (gerçek açı ≤ {tol:.0f}°): pozitif oran %{100 * y_true.mean():.1f}")
    nb = ev[(ev.blink == 0)]
    binary_report(nb.gt_aci <= tol, nb.kalibrasyonsuz == 1, "Kalibrasyonsuz eşikler")
    binary_report(nb.gt_aci <= tol, nb.pred_aci <= tol, "Basit kalibrasyon (çapraz doğr.)")
    binary_report(nb.gt_aci <= tol, nb.pred2_aci <= tol, "Genişletilmiş kalib. (çapraz doğr.)")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    found.to_csv(args.out, index=False, float_format="%.3f", encoding="utf-8")
    print(f"\nGörüntü başına sonuçlar: {args.out}")
    if args.save:
        k = fit_ext(found)
        k.update({"kaynak": "MPIIFaceGaze", "kare_sayisi": int(len(found)), "kisi": len(people)})
        with open(CALIB_PATH, "w", encoding="utf-8") as f:
            json.dump(k, f, indent=2, ensure_ascii=False)
        print(f"Kalibrasyon kaydedildi: {CALIB_PATH}")


if __name__ == "__main__":
    main()
