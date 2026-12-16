"""H3 başarı ölçütü – Columbia Gaze ile "kameraya bakıyor mu" doğruluğu (hedef ≥ %85).

Columbia Gaze Data Set (Smith vd., UIST 2013): 56 kişi, 5 baş pozu (P = -30..30°),
7 yatay (H = -15..15°) x 3 dikey (V = -10, 0, 10°) bakış hedefi; kamera hedef ızgarasının
ortasındadır. Dosya adı: 0001_2m_-15P_10V_-5H.jpg. 0V 0H = kameraya bakıyor (gaze locking).
Etiketler araştırmacılardan gelir, elle etiketleme gerekmez.

Adımlar:
  olc         : her görüntüde MediaPipe (iris + baş pozu + eyeLook katsayıları), klasik
                Haar + Otsu göz bebeği ve YOLO-pose ölçülür -> sonuclar/h3_columbia/olcumler.csv
  degerlendir : kişiler ikiye bölünür (0001-0028 kalibrasyon, 0029-0056 test).
                Kalibrasyon yarısında eşik / doğrusal model / lojistik regresyon öğrenilir,
                test yarısında doğruluk, dengeli doğruluk, duyarlılık, özgüllük raporlanır.

Üç etiket tanımı raporlanır: sıkı (yalnız 0H 0V), toleranslı (|H|≤5) ve operasyonel
(0° = bakıyor, ≥14° = belirgin biçimde başka yere bakıyor; aradaki 5–11° belirsiz bölge dışarıda).
MediaPipe'ın bakış açısı hatası ~7° olduğundan 5°'lik farklar ayırt edilemez; prova koçu için
anlamlı olan operasyonel tanımdır.

Not: sınıflar dengesiz (her pozda 21 hedeften 1'i kameraya). "Her zaman bakmıyor" demek
bile %95 doğruluk verir; bu yüzden asıl ölçüt DENGELİ doğruluktur (duyarlılık + özgüllük) / 2.

Kullanım:
    python tools/eval_columbia.py olc --root data/columbia
    python tools/eval_columbia.py degerlendir
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
OUT = os.path.join(ROOT, "sonuclar", "h3_columbia")
CSV = os.path.join(OUT, "olcumler.csv")
NAME_RE = re.compile(r"(\d{4})_2m_(-?\d+)P_(-?\d+)V_(-?\d+)H\.jpg$", re.I)
KAL_MAX = 28   # 1..28 kalibrasyon, 29..56 test


def list_images(root):
    out = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            m = NAME_RE.search(f)
            if m:
                out.append((os.path.join(dp, f), *map(int, m.groups())))
    return sorted(out)


def cmd_olc(args):
    from eyes_classic import ClassicEyeAnalyzer
    from gaze import GazeAnalyzer
    from quality import QualityConfig, detect_face, load_cascade
    imgs = list_images(args.root)
    if args.limit:
        imgs = imgs[::max(1, len(imgs) // args.limit)][:args.limit]
    print(f"{len(imgs)} görüntü bulundu")
    yolo = None
    if not args.no_yolo:
        from yolo_pose import YoloPose
        yolo = YoloPose()
    cas, cfg, classic = load_cascade(), QualityConfig(haar_min_rel=0.08), ClassicEyeAnalyzer()
    rows, t0 = [], time.perf_counter()
    os.makedirs(OUT, exist_ok=True)
    with GazeAnalyzer() as ga:
        for i, (path, kisi, P, V, H) in enumerate(imgs):
            img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)   # 5184 -> 2592 px, hızlı çözme
            if img is None:
                continue
            if img.shape[1] > args.width:
                s = args.width / img.shape[1]
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            r = {"dosya": os.path.basename(path), "kisi": kisi, "P": P, "V": V, "H": H}
            mp = ga.analyze(img)
            mp.pop("landmarks", None)
            r.update(mp)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            face = detect_face(g, cas, cfg, img)
            r["haar_yuz"] = int(face is not None)
            c = classic.analyze(g, face) if face is not None else {}
            for k in ("haar_goz", "klasik_goz_h", "klasik_goz_v", "klasik_bakiyor"):
                r[k] = c.get(k, np.nan)
            if yolo is not None:
                y = yolo.analyze(img)
                for k in ("yolo_kisi", "yolo_bas_yatay", "yolo_bakiyor"):
                    r[k] = y.get(k, np.nan)
            rows.append(r)
            if (i + 1) % 250 == 0:
                el = time.perf_counter() - t0
                print(f"  {i + 1}/{len(imgs)}  {el / (i + 1) * 1000:.0f} ms/görüntü", flush=True)
                pd.DataFrame(rows).to_csv(CSV, index=False)
    pd.DataFrame(rows).to_csv(CSV, index=False)
    print(f"Kaydedildi: {CSV}  ({(time.perf_counter() - t0) / 60:.1f} dk)")


def report(y, p, yontem, etiket):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tpr = (p & y).sum() / max(1, y.sum())
    tnr = (~p & ~y).sum() / max(1, (~y).sum())
    return {"etiket": etiket, "yontem": yontem, "dogruluk": (p == y).mean(),
            "dengeli_dogruluk": (tpr + tnr) / 2, "duyarlilik": tpr, "ozgulluk": tnr,
            "n": len(y), "pozitif": int(y.sum())}


def best_threshold(score, y, cands):
    """Kalibrasyon yarısında dengeli doğruluğu en yüksek yapan eşik (skor <= eşik -> bakıyor)."""
    y = np.asarray(y, bool)

    def bacc(t):
        p = score <= t
        return ((p & y).sum() / max(1, y.sum()) + (~p & ~y).sum() / max(1, (~y).sum())) / 2
    return max(cands, key=bacc)


def cmd_degerlendir(args):
    from eval_mpiifacegaze import FEAT_H, FEAT_V, _X
    from gaze import GazeConfig, load_calibration
    df = pd.read_csv(CSV)
    print(f"{len(df)} görüntü, {df.kisi.nunique()} kişi; MediaPipe yüz bulma %{100 * df.face_found.mean():.1f}, "
          f"Haar yüz %{100 * df.haar_yuz.mean():.1f}")
    ang = np.hypot(df.H, df.V)
    allrows = pd.Series(True, index=df.index)
    # etiket adı -> (kameraya bakıyor mu, değerlendirmeye giren görüntüler)
    labels = {"sıkı (0H, 0V)": ((df.H == 0) & (df.V == 0), allrows),
              "toleranslı (|H|≤5, 0V)": ((df.H.abs() <= 5) & (df.V == 0), allrows),
              # Prova koçunun asıl sorusu: kameraya mı bakıyor, belirgin biçimde başka yere mi?
              # 5–11°'lik ara bakışlar (kamera ile ekran arası) belirsiz sayılıp dışarıda bırakılır.
              "operasyonel (0° / ≥14°)": (ang == 0, (ang == 0) | (ang >= 14))}
    kal, test = df.kisi <= KAL_MAX, df.kisi > KAL_MAX
    ok = df.face_found == 1
    feats = FEAT_H + [f for f in FEAT_V if f not in FEAT_H]

    # 1) Mevcut sistem: MPIIFaceGaze kalibrasyonu + 12° eşiği (uygulamada kullanılan karar)
    calib = load_calibration()
    gh = _X(df.fillna(0), calib["ozellik_h"]) @ np.array(calib["w_h"])
    gv = _X(df.fillna(0), calib["ozellik_v"]) @ np.array(calib["w_v"])
    mpii_score = np.hypot(gh, gv)
    # 2) Columbia kalibrasyonu: doğrusal model (hedef H, V) kalibrasyon kişilerinde öğrenilir
    A = df[kal & ok]
    wh = np.linalg.lstsq(_X(A, FEAT_H), A.H, rcond=None)[0]
    wv = np.linalg.lstsq(_X(A, FEAT_V), A.V, rcond=None)[0]
    col_score = np.hypot(_X(df.fillna(0), FEAT_H) @ wh, _X(df.fillna(0), FEAT_V) @ wv)
    err = np.hypot(_X(df[test & ok], FEAT_H) @ wh - df[test & ok].H,
                   _X(df[test & ok], FEAT_V) @ wv - df[test & ok].V)
    print(f"Columbia doğrusal model, test kişilerinde bakış açısı hatası: ortalama {err.mean():.1f}°, "
          f"medyan {np.median(err):.1f}°")

    rows = []
    for lab_name, (y, keep) in labels.items():
        # 3) Lojistik regresyon (makine öğrenmesi sınıflandırıcı), dengeli sınıf ağırlığı
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        Xf = df[feats].fillna(0).values
        clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        clf.fit(Xf[kal & ok & keep], y[kal & ok & keep])
        log_p = clf.predict(Xf).astype(bool)

        t_mpii = best_threshold(mpii_score[kal & ok & keep], y[kal & ok & keep], np.arange(2, 30.5, 0.5))
        t_col = best_threshold(col_score[kal & ok & keep], y[kal & ok & keep], np.arange(1, 20.25, 0.25))
        m = test & ok & keep
        cand = [
            (f"MediaPipe + MPII kalibrasyonu, eşik {GazeConfig().gaze_tol_deg:.0f}° (uygulamadaki)",
             mpii_score <= GazeConfig().gaze_tol_deg, m),
            (f"MediaPipe + MPII kalibrasyonu, eşik {t_mpii:.1f}° (Columbia'da seçildi)",
             mpii_score <= t_mpii, m),
            (f"MediaPipe + Columbia doğrusal kalibrasyon, eşik {t_col:.2f}°", col_score <= t_col, m),
            ("MediaPipe özellikleri + lojistik regresyon", log_p, m),
        ]
        mk = test & keep & df.klasik_bakiyor.notna()
        cand.append(("Klasik: Haar göz + Otsu göz bebeği", df.klasik_bakiyor == 1, mk))
        if "yolo_bakiyor" in df:
            my = test & keep & df.yolo_bakiyor.notna()
            cand.append(("YOLO26-pose (yalnız baş yönü)", df.yolo_bakiyor == 1, my))
        for name, pred, mask in cand:
            r = report(y[mask], pred[mask], name, lab_name)
            r["karar_verilen_oran"] = mask.sum() / (test & keep).sum()
            rows.append(r)
        if lab_name.startswith("sıkı"):
            best_model = {"wh": wh.tolist(), "wv": wv.tolist(), "esik": float(t_col)}

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "h3_columbia.csv"), index=False, float_format="%.4f")
    with open(os.path.join(OUT, "columbia_kalibrasyon.json"), "w", encoding="utf-8") as fh:
        json.dump({"ozellik_h": FEAT_H, "w_h": best_model["wh"], "ozellik_v": FEAT_V,
                   "w_v": best_model["wv"], "esik_derece": best_model["esik"]}, fh, indent=1)
    pd.set_option("display.width", 200)
    print(res[["etiket", "yontem", "dogruluk", "dengeli_dogruluk", "duyarlilik", "ozgulluk",
               "karar_verilen_oran"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Baş pozuna göre dengeli doğruluk (Columbia doğrusal model, sıkı etiket)
    y = labels["sıkı (0H, 0V)"][0]
    t_col = best_model["esik"]
    per_pose = []
    for P, g in df[test & ok].groupby("P"):
        per_pose.append(report(y[g.index], col_score[g.index] <= t_col, "columbia", "sıkı") | {"P": P})
    pp = pd.DataFrame(per_pose)[["P", "dogruluk", "dengeli_dogruluk", "duyarlilik", "ozgulluk"]]
    pp.to_csv(os.path.join(OUT, "poz_bazinda.csv"), index=False, float_format="%.4f")
    print("\nBaş pozuna göre (Columbia doğrusal kalibrasyon):")
    print(pp.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    # Sapma açısına göre "kameraya bakıyor" deme oranı (0° için doğru, büyük açılar için yanlış alarm)
    sel = test & ok
    by_ang = (pd.DataFrame({"sapma_derece": ang[sel].round(1), "bakiyor_dedi": col_score[sel] <= t_col})
              .groupby("sapma_derece").bakiyor_dedi.agg(["mean", "size"]).reset_index())
    by_ang.columns = ["sapma_derece", "bakiyor_deme_orani", "n"]
    by_ang.to_csv(os.path.join(OUT, "sapma_bazinda.csv"), index=False, float_format="%.4f")
    print("\nGerçek bakış sapmasına göre 'kameraya bakıyor' deme oranı:")
    print(by_ang.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    mpii_operational()
    plot_scores(df[test & ok], col_score[test & ok], t_col)


def mpii_operational(path=os.path.join(ROOT, "sonuclar", "h3_mpiifacegaze.csv"), tol=12.0):
    """MPIIFaceGaze (eval_mpiifacegaze.py çıktısı, kişi-dışarıda tahminler) ile aynı operasyonel
    tanım: gerçek bakış kameraya ≤5° -> bakıyor, ≥20° -> bakmıyor (ekranın kenarı / not kâğıdı)."""
    if not os.path.exists(path):
        return
    m = pd.read_csv(path)
    s = np.hypot(m.pred2_h, m.pred2_v)
    rows = []
    for lo, hi in ((5, 15), (5, 20)):
        sel = (m.gt_aci <= lo) | (m.gt_aci >= hi)
        rows.append(report(m.gt_aci[sel] <= lo, s[sel] <= tol, f"MediaPipe + genişletilmiş kalibrasyon, eşik {tol:.0f}°",
                           f"MPIIFaceGaze ≤{lo}° / ≥{hi}°"))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "mpii_operasyonel.csv"), index=False, float_format="%.4f")
    print("\nMPIIFaceGaze, operasyonel tanım:")
    print(r[["etiket", "dogruluk", "dengeli_dogruluk", "duyarlilik", "ozgulluk", "n"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def plot_scores(d, score, thr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    pos = (d.H == 0) & (d.V == 0)
    bins = np.linspace(0, 30, 61)
    ax[0].hist(score[~pos], bins, alpha=.6, density=True, label="Kameraya bakmıyor")
    ax[0].hist(score[pos], bins, alpha=.6, density=True, label="Kameraya bakıyor (0H 0V)")
    ax[0].axvline(thr, color="k", ls="--", label=f"eşik {thr:.1f}°")
    ax[0].set_xlabel("Tahmini bakış açısının kameraya uzaklığı (°)")
    ax[0].set_ylabel("yoğunluk")
    ax[0].legend()
    ax[0].set_title("Test kişileri (0029–0056)")
    pred_h = d.assign(s=score <= thr).groupby(["V", "H"]).s.mean().unstack()
    im = ax[1].imshow(pred_h.values, cmap="viridis", vmin=0, vmax=1)
    ax[1].set_xticks(range(len(pred_h.columns)), pred_h.columns)
    ax[1].set_yticks(range(len(pred_h.index)), pred_h.index)
    ax[1].set_xlabel("Yatay bakış hedefi H (°)")
    ax[1].set_ylabel("Dikey V (°)")
    ax[1].set_title("'Kameraya bakıyor' deme oranı")
    for (i, j), v in np.ndenumerate(pred_h.values):
        ax[1].text(j, i, f"{v:.2f}", ha="center", va="center", color="w" if v < .6 else "k", fontsize=8)
    fig.colorbar(im, ax=ax[1], fraction=.03)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "columbia_skor.png"), dpi=130)
    print(f"Grafik: {os.path.join(OUT, 'columbia_skor.png')}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("olc")
    p.add_argument("--root", default=os.path.join(ROOT, "data", "columbia"))
    p.add_argument("--width", type=int, default=1296)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-yolo", action="store_true")
    sub.add_parser("degerlendir")
    args = ap.parse_args()
    {"olc": cmd_olc, "degerlendir": cmd_degerlendir}[args.cmd](args)


if __name__ == "__main__":
    main()
