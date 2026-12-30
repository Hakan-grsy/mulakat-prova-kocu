"""H2 – Kontrollü bozulma testi: gerçek webcam karelerine bilinen sorunlar eklenir.

Neden: Etiketli prova videosu yok. Columbia Gaze'in 56 kişisinin baş-omuz fotoğrafları
(sade arka plan, iyi ışık, keskin) web kamerası kadrajına (16:9, 960x540) kırpılır; kişi başına
~70 saniyelik "prova videosu" oluşturulur ve belirli saniyelerine bilinen bozulmalar eklenir.
Hangi saniyede hangi sorunun olduğu bilindiği için etiketler kesindir (elle etiketleme yok).
Temiz "normal" kare için fotoğraflardaki yan ışık yatay kazanç rampasıyla, renk sapması gri dünya
beyaz dengesiyle giderilir; arka planında doygun (pencere / lamba) bölge olan kareler kullanılmaz.
(MPIIFaceGaze kullanılamadı: yüz dışı gizlilik için siyaha boyanmış.)

Bozulmalar (kategori):
  karanlik      gama 2.2 + %40 kazanç                         (isik)
  ters_isik     arkada parlak pencere, yüz pozlaması düşük    (isik)
  yan_isik      yüzün bir yanı %35'e kadar kararır            (isik)
  sari_isik     B kanalı azaltılır, R artırılır               (isik)
  bulanik       Gauss bulanıklığı (σ 3–5) / hareket bulanıklığı (netlik)
  cok_yakin     yüze yakınlaştırma                            (kadraj)
  uzak          kare küçültülüp kenarlar doldurulur           (kadraj)
  kenarda       kare kaydırılır, yüz kenara gider             (kadraj)

Kişiler ikiye ayrılır: 0001–0028 eşik kalibrasyonu, 0029–0056 test (kalibrasyonda görülmez).

Kullanım:
    python tools/h2_benchmark.py olustur          # data/bozulma/*.mp4 + data/kareler/bozulma_cXXXX/etiketler.csv
    python tools/h2_benchmark.py olc              # analyze_video (yalnız H2) -> sonuclar/h2_bozulma/
    python tools/h2_benchmark.py kalibre          # kalibrasyon kişilerinde eşik arama -> models/quality_calib.json
    python tools/h2_benchmark.py degerlendir      # test kişilerinde varsayılan ve kalibre eşiklerle uyum
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import asdict, replace

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from quality import CATEGORIES, WARNINGS, QualityConfig, decide_codes  # noqa: E402

COLUMBIA = os.path.join(ROOT, "data", "columbia")
VID = os.path.join(ROOT, "data", "bozulma")
LAB = os.path.join(ROOT, "data", "kareler")
OUT = os.path.join(ROOT, "sonuclar", "h2_bozulma")
CALIB = os.path.join(ROOT, "models", "quality_calib.json")
KAL = [f"c{i:04d}" for i in range(1, 29)]
TEST = [f"c{i:04d}" for i in range(29, 57)]
FRAME_W, FRAME_H = 960, 540
KIND = {"karanlik": "isik", "ters_isik": "isik", "yan_isik": "isik", "sari_isik": "isik",
        "bulanik": "netlik", "cok_yakin": "kadraj", "uzak": "kadraj", "kenarda": "kadraj"}


# --- Bozulmalar -------------------------------------------------------------------

def face_box(img, ga):
    r = ga.analyze(img)
    pts = r.get("landmarks")
    if pts is None:
        return None
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def webcam_frame(path, ga, rng):
    """Columbia fotoğrafını web kamerası kadrajına çevirir: yüz yüksekliği karenin %26–36'sı,
    16:9, 960x540, yüz ortada (küçük rastgele kayma)."""
    img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
    if img is None:
        return None
    fb = face_box(img, ga)
    if fb is None:
        return None
    x, y, w, h = fb
    H, W = img.shape[:2]
    ch = min(H, h / rng.uniform(0.26, 0.36))
    cw = min(W, ch * 16 / 9)
    ch = cw * 9 / 16
    cx = x + w / 2 + rng.uniform(-0.04, 0.04) * cw
    cy = y + h / 2 + rng.uniform(-0.02, 0.06) * ch       # baş biraz yukarıda, omuzlar görünür
    x0 = int(np.clip(cx - cw / 2, 0, W - cw))
    y0 = int(np.clip(cy - ch / 2, 0, H - ch))
    crop = img[y0:y0 + int(ch), x0:x0 + int(cw)]
    return cv2.resize(crop, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)


def gray_world(img):
    """Gri dünya beyaz dengesi: aydınlık piksellerin B, G, R ortalamaları eşitlenir.
    Bazı Columbia çekimlerinde ortam ışığı sıcak/soğuk; temiz "normal" kare nötr olmalı."""
    f = img.astype(np.float32)
    lit = f.max(2) > 60
    if lit.mean() < 0.05:
        return img
    m = f[lit].mean(0)
    return np.clip(f * (m.mean() / np.maximum(m, 1)), 0, 255).astype(np.uint8)


def balance_light(img, face):
    """Aydınlatma düzeltmesi: Columbia fotoğraflarında ışık bir yandan gelir (yüzün iki yarısı
    arasında ~15 gri düzeyi fark). Temiz "normal" kare elde etmek için yatay doğrusal bir kazanç
    rampası uygulanır; yüzün sol ve sağ yarısının ortalama parlaklığı eşitlenir."""
    x, y, w, h = face
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y0, y1 = max(0, y + h // 5), y + 4 * h // 5
    mL = g[y0:y1, max(0, x + w // 8):x + w // 2].mean()
    mR = g[y0:y1, x + w // 2:x + 7 * w // 8].mean()
    m = (mL + mR) / 2
    xl, xr = x + 0.3 * w, x + 0.7 * w                     # yarıların merkezleri
    gl, gr = m / max(mL, 1), m / max(mR, 1)
    xs = np.arange(img.shape[1], dtype=np.float32)
    gain = np.clip(gl + (gr - gl) * (xs - xl) / (xr - xl), 0.6, 1.6)
    return np.clip(img.astype(np.float32) * gain[None, :, None], 0, 255).astype(np.uint8)


def degrade(img, kind, face, rng):
    H, W = img.shape[:2]
    x, y, w, h = face
    f = img.astype(np.float32)
    if kind == "karanlik":
        g = rng.uniform(1.8, 2.4)
        out = 255 * 0.45 * (f / 255) ** g
    elif kind == "ters_isik":
        out = f * rng.uniform(0.45, 0.6)                    # kamera pencereye göre pozlar
        wx0 = int(rng.uniform(0, 0.2) * W) if x + w / 2 > W / 2 else int(rng.uniform(0.55, 0.65) * W)
        win = np.zeros((H, W), np.float32)
        win[: int(H * 0.75), wx0:wx0 + int(0.38 * W)] = 1
        win[y - h // 4:y + h + h // 2, x - w // 3:x + w + w // 3] = 0   # kişi önde
        win = cv2.GaussianBlur(win, (0, 0), 6)[..., None]
        out = out * (1 - win) + 250 * win
    elif kind == "yan_isik":
        lo = rng.uniform(0.3, 0.45)
        cx = x + w / 2
        xs = np.clip((np.arange(W) - (cx - w * 0.6)) / (1.2 * w), 0, 1)
        gain = 1 - (1 - lo) * xs if rng.random() < 0.5 else lo + (1 - lo) * xs
        out = f * gain[None, :, None]
    elif kind == "sari_isik":
        out = f * np.array([rng.uniform(0.55, 0.7), 0.92, rng.uniform(1.08, 1.18)], np.float32)
    elif kind == "bulanik":
        if rng.random() < 0.6:
            out = cv2.GaussianBlur(f, (0, 0), rng.uniform(3, 5))
        else:
            k = int(rng.uniform(15, 25))
            ker = np.zeros((k, k), np.float32)
            ker[k // 2, :] = 1 / k
            M = cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1)
            ker = cv2.warpAffine(ker, M, (k, k))
            out = cv2.filter2D(f, -1, ker / max(ker.sum(), 1e-6))
    elif kind == "cok_yakin":
        s = rng.uniform(1.9, 2.3)                          # yüz yüksekliği ~%65-80
        cw, ch = W / s, H / s
        cx, cy = x + w / 2, y + h / 2
        x0 = int(np.clip(cx - cw / 2, 0, W - cw))
        y0 = int(np.clip(cy - ch / 2, 0, H - ch))
        out = cv2.resize(f[y0:y0 + int(ch), x0:x0 + int(cw)], (W, H))
    elif kind == "uzak":
        s = rng.uniform(0.38, 0.5)
        small = cv2.resize(f, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
        out = np.empty_like(f)
        out[:] = np.median(f.reshape(-1, 3), 0)
        oy, ox = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
        out[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
    elif kind == "kenarda":
        target = rng.choice([0.13, 0.87]) * W
        dx = target - (x + w / 2)
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        out = cv2.warpAffine(f, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    else:
        out = f
    return np.clip(out, 0, 255).astype(np.uint8)


def cmd_olustur(args):
    from gaze import GazeAnalyzer
    os.makedirs(VID, exist_ok=True)
    rng = np.random.default_rng(42)
    kinds = list(KIND)
    index = {}
    for dp, _, fs in os.walk(COLUMBIA):
        for f in fs:
            if f.lower().endswith(".jpg") and "_2m_" in f:
                index.setdefault(f[:4], []).append(os.path.join(dp, f))
    if not index:
        sys.exit(f"{COLUMBIA} içinde Columbia Gaze görüntüsü yok")
    with GazeAnalyzer() as ga:
        for p in KAL + TEST:
            files = sorted(index.get(p[1:], []))
            random.Random(p).shuffle(files)
            # Temiz baz kare: yüz bulunsun, genel parlaklık makul olsun (sistemden bağımsız ölçüt)
            base = []
            for fn in files:
                img = webcam_frame(fn, ga, rng)
                if img is None:
                    continue
                fb = face_box(img, ga)
                if fb is None:
                    continue
                img = balance_light(gray_world(img), fb)
                # Columbia'da arka plan koyu; temizlik ölçütü yüz bölgesinin parlaklığıdır
                x, y, w, h = fb
                if not (70 <= img[max(0, y):y + h, max(0, x):x + w].mean() <= 210):
                    continue
                # Arka planda doygun (pencere / lamba) bölge olan kare "normal" sayılamaz
                bgm = np.ones(img.shape[:2], bool)
                bgm[max(0, y - h // 2):y + 2 * h, max(0, x - w // 2):x + w + w // 2] = False
                if (img.max(2)[bgm] >= 245).mean() > 0.04:
                    continue
                base.append((img, fb))
                if len(base) >= args.sure:
                    break
            if len(base) < 20:
                print(f"  {p}: yeterli kare yok, atlandı")
                continue
            sample = sample if "sample" in locals() else base[0]
            # Zaman çizelgesi: normal ve bozulma blokları sırayla
            order = kinds * 1
            rng.shuffle(order)
            plan = ["normal"] * 6
            for k in order:
                plan += [k] * args.blok + ["normal"] * 3
            plan = plan[:len(base)]
            name = f"bozulma_{p}"
            H, W = base[0][0].shape[:2]
            wr = cv2.VideoWriter(os.path.join(VID, name + ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 1, (W, H))
            rows = []
            for t, ((img, fb), kind) in enumerate(zip(base, plan)):
                frm = degrade(img, kind, fb, rng)
                if frm.shape[:2] != (H, W):
                    frm = cv2.resize(frm, (W, H))
                wr.write(frm)
                cat = KIND.get(kind)
                rows.append({"dosya": "", "t": t, "kameraya_bakiyor": "", "ifade": "",
                             "isik_sorun": int(cat == "isik"), "netlik_sorun": int(cat == "netlik"),
                             "kadraj_sorun": int(cat == "kadraj"), "bozulma": kind})
            wr.release()
            os.makedirs(os.path.join(LAB, name), exist_ok=True)
            pd.DataFrame(rows).to_csv(os.path.join(LAB, name, "etiketler.csv"), index=False)
            print(f"  {name}: {len(rows)} sn, {sum(r['bozulma'] != 'normal' for r in rows)} bozuk")
    # Örnek görsel
    img, fb = sample
    panels = [("normal", img)] + [(k, degrade(img, k, fb, np.random.default_rng(1))) for k in kinds]
    tiles = []
    for k, im in panels:
        im = cv2.resize(im, (320, 180))
        cv2.putText(im, k, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(im, k, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(im)
    tiles.append(np.zeros_like(tiles[0]))
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, "bozulma_ornekleri.jpg"),
                np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, 9, 3)]))


def _olc_bir(name):
    from analyze_video import analyze_video
    cv2.setNumThreads(1)
    df, _ = analyze_video(os.path.join(VID, name + ".mp4"), keep_frames=False, yolo=False, ifade=False)
    os.makedirs(os.path.join(OUT, name), exist_ok=True)
    df.drop(columns=["face", "eyes"], errors="ignore").to_csv(
        os.path.join(OUT, name, "kalite.csv"), index=False, float_format="%.3f", encoding="utf-8")
    return len(df)


def cmd_olc(args):
    from concurrent.futures import ProcessPoolExecutor
    ad = [f"bozulma_{p}" for p in KAL + TEST if os.path.exists(os.path.join(VID, f"bozulma_{p}.mp4"))]
    with ProcessPoolExecutor(8) as ex:
        for name, n in zip(ad, ex.map(_olc_bir, ad)):
            print(f"  {name}: {n} kare")


# --- Kalibrasyon ------------------------------------------------------------------

def load(people):
    out = []
    for p in people:
        name = f"bozulma_{p}"
        if not os.path.exists(os.path.join(OUT, name, "kalite.csv")):
            continue
        s = pd.read_csv(os.path.join(OUT, name, "kalite.csv"))
        lab = pd.read_csv(os.path.join(LAB, name, "etiketler.csv"))
        m = s.merge(lab[["t", "bozulma"] + [f"{c}_sorun" for c in CATEGORIES]], on="t",
                    suffixes=("_sys", "_lab"))
        m["kisi"] = p
        out.append(m)
    return pd.concat(out, ignore_index=True)


def predict(df, cfg):
    flags = {c: [] for c in CATEGORIES}
    for _, r in df.iterrows():
        codes = decide_codes(r, "NO_FACE" not in str(r.kodlar).split(";"), cfg)
        for c in CATEGORIES:
            flags[c].append(int(any(WARNINGS[k][0] == c for k in codes)))
    return {c: np.array(v) for c, v in flags.items()}


def agreement(df, cfg):
    pr = predict(df, cfg)
    return {c: float((pr[c] == df[f"{c}_sorun_lab"].values).mean()) for c in CATEGORIES}


def balanced(df, cfg):
    """Dengeli doğruluk = (duyarlılık + özgüllük) / 2. Karelerin çoğu sorunsuz olduğundan ham
    uyum "hiç uyarma"yı ödüllendirir (netlikte hiç uyarmayan sistem %92 alır)."""
    pr, out = predict(df, cfg), {}
    for c in CATEGORIES:
        y, p = df[f"{c}_sorun_lab"].values == 1, pr[c] == 1
        out[c] = float((p[y].mean() + (~p[~y]).mean()) / 2)
    return out


GRID = {
    "isik": {"dark_mean": [50, 60, 70, 80], "backlight_diff": [25, 35, 45, 55],
             "uneven_diff": [20, 25, 30, 40], "warm_b": [6, 8, 10, 12, 16, 22], "window_ratio": [0.04, 0.08, 0.15]},
    "netlik": {"blur_var": [20, 30, 40, 60, 80, 100], "frame_blur_var": [10, 25, 40]},
    "kadraj": {"face_min_h": [0.12, 0.15, 0.18, 0.22], "face_max_h": [0.5, 0.55, 0.6, 0.7],
               "center_tol_x": [0.15, 0.2, 0.25, 0.3], "center_tol_y": [0.15, 0.2, 0.25]},
}


def coordinate_search(df, cfg, rounds=2):
    """Her kategori için eşikleri tek tek (koordinat iniş) değiştirip kalibrasyon kişilerinde
    dengeli doğruluğu en yükselten değeri seçer."""
    for _ in range(rounds):
        for cat, params in GRID.items():
            for k, vals in params.items():
                best_v, best = getattr(cfg, k), balanced(df, cfg)[cat]
                for v in vals:
                    a = balanced(df, replace(cfg, **{k: v}))[cat]
                    if a > best + 1e-9:
                        best, best_v = a, v
                cfg = replace(cfg, **{k: best_v})
    return cfg


def cmd_kalibre(args):
    df = load(KAL)
    base = QualityConfig()
    print("Kalibrasyon kişileri (0001–0028), varsayılan eşikler:", fmt(balanced(df, base)))
    cfg = coordinate_search(df, base)
    print("Kalibre eşikler:", fmt(balanced(df, cfg)))
    changed = {k: v for k, v in asdict(cfg).items() if getattr(base, k) != v}
    print("Değişen eşikler:", changed)
    with open(CALIB, "w", encoding="utf-8") as f:
        json.dump({"kaynak": "h2_benchmark Columbia 0001-0028", **changed}, f, indent=2, ensure_ascii=False)
    print(f"Kaydedildi: {CALIB}")


def fmt(a):
    return ", ".join(f"{c} %{100 * v:.1f}" for c, v in a.items()) + \
        f" | ortalama %{100 * np.mean(list(a.values())):.1f}"


def cmd_degerlendir(args):
    df = load(TEST)
    rows = []
    cfgs = [("varsayılan", QualityConfig())]
    if os.path.exists(CALIB):
        cfgs.append(("kalibre (0001–0028)", QualityConfig.from_file(CALIB)))
    for name, cfg in cfgs:
        pr = predict(df, cfg)
        for c in CATEGORIES:
            y = df[f"{c}_sorun_lab"].values
            p = pr[c]
            tp, fp, fn = ((p == 1) & (y == 1)).sum(), ((p == 1) & (y == 0)).sum(), ((p == 0) & (y == 1)).sum()
            rows.append({"esikler": name, "kategori": c, "uyum": (p == y).mean(),
                         "kesinlik": tp / max(1, tp + fp), "duyarlilik": tp / max(1, tp + fn),
                         "ozgulluk": ((p == 0) & (y == 0)).sum() / max(1, (y == 0).sum()),
                         "dengeli": (tp / max(1, tp + fn) + ((p == 0) & (y == 0)).sum() / max(1, (y == 0).sum())) / 2,
                         "hic_uyarmayan_uyum": (y == 0).mean(), "n": len(y)})
        # bozulma türü başına yakalama oranı
        for kind, cat in KIND.items():
            sel = df.bozulma == kind
            rows.append({"esikler": name, "kategori": f"  {kind} yakalandı", "uyum": pr[cat][sel].mean(),
                         "n": int(sel.sum())})
        sel = df.bozulma == "normal"
        any_flag = np.max([pr[c] for c in CATEGORIES], axis=0)
        rows.append({"esikler": name, "kategori": "  normal kare yanlış alarm",
                     "uyum": any_flag[sel].mean(), "n": int(sel.sum())})
    res = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    res.to_csv(os.path.join(OUT, "h2_test_uyum.csv"), index=False, float_format="%.4f")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for name, _ in cfgs:
        sub = res[(res.esikler == name) & res.kategori.isin(CATEGORIES)]
        m = sub.uyum.mean()
        print(f"{name}: ortalama uyum %{100 * m:.1f} -> hedef ≥ %90: {'SAĞLANDI' if m >= 0.9 else 'sağlanmadı'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("olustur")
    p.add_argument("--sure", type=int, default=70, help="kişi başına saniye (kare)")
    p.add_argument("--blok", type=int, default=5, help="bozulma bloğu uzunluğu (sn)")
    sub.add_parser("olc")
    sub.add_parser("kalibre")
    sub.add_parser("degerlendir")
    args = ap.parse_args()
    {"olustur": cmd_olustur, "olc": cmd_olc, "kalibre": cmd_kalibre,
     "degerlendir": cmd_degerlendir}[args.cmd](args)


if __name__ == "__main__":
    main()
