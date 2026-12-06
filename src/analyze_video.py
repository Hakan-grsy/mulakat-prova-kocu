"""Prova videosunu saniyede bir kare örnekleyerek analiz eder (şimdilik H2 kalite modülü).

Kullanım:
    python src/analyze_video.py --video videolar/prova1.mp4 --out sonuclar/prova1

Çıktılar (--out klasörüne):
    kalite.csv          saniye başına ölçümler, uyarı kodları, kategori bayrakları
    zaman_cizelgesi.png parlaklık, netlik ve uyarı bantları
    ornek_kareler.png   her sorun türü için en kötü kare (kutulu)
    hist_esitleme.png   en karanlık kare: histogram eşitleme öncesi / sonrası
    ozet.txt            adaya yönelik Türkçe özet ve zaman aralıkları

Fonksiyonlar Streamlit arayüzünden (H5) de aynen çağrılacak.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality import (CATEGORIES, WARNINGS, QualityConfig, analyze_frame,  # noqa: E402
                     draw_overlay, enhance_low_light, load_cascade)

CAT_NAMES = {"isik": "Işık", "netlik": "Netlik", "kadraj": "Kadraj"}


def iter_frames(path: str, step_s: float = 1.0):
    """Videodan step_s saniyede bir (t, kare) üretir."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Video açılamadı: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx, next_t = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        if t + 1e-6 >= next_t:
            yield round(next_t, 3), frame
            next_t += step_s
        idx += 1
    cap.release()


def analyze_video(path: str, cfg: QualityConfig | None = None, step_s: float = 1.0,
                  keep_frames: bool = True):
    """Videoyu analiz eder. (DataFrame, {t: kare}) döndürür."""
    cfg = cfg or QualityConfig()
    cascade = load_cascade()
    rows, frames = [], {}
    for t, frame in iter_frames(path, step_s):
        r = analyze_frame(frame, cascade, cfg)
        face = r.pop("face")
        codes = r.pop("codes")
        r.update(t=t, face=face, kodlar=";".join(codes))
        rows.append(r)
        if keep_frames:
            # Bellek için küçültülmüş kopya
            h, w = frame.shape[:2]
            frames[t] = (cv2.resize(frame, (640, int(640 * h / w))), w)
    if not rows:
        raise ValueError("Videodan hiç kare okunamadı.")
    df = pd.DataFrame(rows)
    cols = ["t", "kodlar"] + [f"{c}_sorun" for c in CATEGORIES] + \
           [c for c in df.columns if c not in ("t", "kodlar") and not c.endswith("_sorun")]
    return df[cols], frames


def segments(flags, times, min_len: float = 2.0, max_gap: float = 1.0):
    """Ardışık sorunlu saniyeleri [başlangıç, bitiş] aralıklarına birleştirir."""
    segs = []
    start = prev = None
    for f, t in zip(flags, times):
        if f:
            if start is None:
                start = t
            elif t - prev > max_gap + 1e-6:
                segs.append((start, prev))
                start = t
            prev = t
    if start is not None:
        segs.append((start, prev))
    return [(a, b) for a, b in segs if b - a + 1 >= min_len]


def fmt_t(t: float) -> str:
    t = int(round(t))
    return f"{t // 60}:{t % 60:02d}"


def summary_text(df: pd.DataFrame, video_name: str = "") -> str:
    n = len(df)
    lines = [f"PROVA VİDEOSU – GÖRÜNTÜ KALİTESİ ÖZETİ {video_name}".strip(),
             f"Analiz edilen süre: {fmt_t(df.t.iloc[-1])} ({n} kare, saniyede 1)", ""]
    face_pct = 100 * (~df.kodlar.str.contains("NO_FACE")).mean()
    lines.append(f"Yüzün kadrajda görüldüğü süre: %{face_pct:.0f}")
    for cat in CATEGORIES:
        pct = 100 * df[f"{cat}_sorun"].mean()
        lines.append(f"{CAT_NAMES[cat]} sorunu olan süre: %{pct:.0f}")
    lines.append("")

    all_codes = [c for k in df.kodlar if k for c in k.split(";")]
    if not all_codes:
        lines.append("Görüntü kalitesi videonun tamamında iyi. Tebrikler!")
        return "\n".join(lines)

    lines.append("Zaman aralıkları:")
    for code, (cat, msg) in WARNINGS.items():
        flags = df.kodlar.str.split(";").apply(lambda ks: code in ks)
        segs = segments(flags.tolist(), df.t.tolist())
        if segs:
            rng = ", ".join(f"{fmt_t(a)}–{fmt_t(b)}" for a, b in segs)
            lines.append(f"  • {msg}: {rng}")
    lines.append("")
    lines.append("Öneriler:")
    tips = {
        "DARK": "Yüzünü önden aydınlatan bir ışık kaynağı ekle (masa lambası, ekranın arkasında pencere).",
        "BACKLIGHT": "Pencereyi arkana değil karşına al; arkandaki parlak ışık yüzünü karartıyor.",
        "BRIGHT": "Işığı biraz uzaklaştır ya da yumuşat; yüzünde parlama var.",
        "UNEVEN_L": "Işık tek taraftan geliyor; diğer tarafa da bir ışık kaynağı ekle.",
        "UNEVEN_R": "Işık tek taraftan geliyor; diğer tarafa da bir ışık kaynağı ekle.",
        "BLUR": "Kamera lensini temizle, sabit dur ve kamerayı sabit bir yere koy.",
        "TOO_SMALL": "Kameraya biraz yaklaş; yüzün ve omuzların kadrajı doldursun.",
        "TOO_LARGE": "Kameradan biraz uzaklaş; omuzların da görünsün.",
        "OFF_LEFT": "Kendini kadrajın ortasına al.", "OFF_RIGHT": "Kendini kadrajın ortasına al.",
        "OFF_UP": "Kamerayı biraz yukarı eğ ya da otur pozisyonunu ayarla.",
        "OFF_DOWN": "Kamerayı göz hizasına getir.",
        "NO_FACE": "Yüzünün sürekli kamerada görünmesine dikkat et.",
    }
    counts = pd.Series(all_codes).value_counts()
    seen = set()
    for code in counts.index:
        tip = tips.get(code)
        if tip and tip not in seen and counts[code] >= 2:
            seen.add(tip)
            lines.append(f"  • {tip}")
    return "\n".join(lines)


def plot_timeline(df: pd.DataFrame, cfg: QualityConfig, out_path: str):
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1.3]})
    t = df.t
    ax = axes[0]
    ax.plot(t, df.brightness, label="Yüz parlaklığı", color="#1f77b4")
    ax.plot(t, df.bg_brightness, label="Arka plan", color="#999", lw=1, ls="--")
    ax.axhline(cfg.dark_mean, color="#d62728", lw=1, ls=":", label="Karanlık eşiği")
    ax.axhline(cfg.bright_mean, color="#ff7f0e", lw=1, ls=":", label="Parlak eşiği")
    ax.set_ylabel("Ortalama gri ton")
    ax.set_ylim(0, 255)
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    ax.set_title("Işık (yüz bölgesi histogramı)")

    ax = axes[1]
    ax.semilogy(t, df.laplace.clip(lower=1), color="#2ca02c", label="Laplace varyansı (yüz)")
    ax.semilogy(t, df.frame_laplace.clip(lower=1), color="#999", lw=1, ls="--",
                label="Tüm kare (yüz yokken)")
    ax.axhline(cfg.blur_var, color="#d62728", lw=1, ls=":", label="Bulanıklık eşiği (yüz)")
    ax.set_ylabel("Varyans (log)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Netlik")

    ax = axes[2]
    colors = {"isik": "#ff7f0e", "netlik": "#2ca02c", "kadraj": "#9467bd"}
    for i, cat in enumerate(CATEGORIES):
        for a, b in segments(df[f"{cat}_sorun"].tolist(), t.tolist(), min_len=1, max_gap=1):
            ax.broken_barh([(a - 0.5, b - a + 1)], (i - 0.4, 0.8), color=colors[cat])
    ax.set_yticks(range(len(CATEGORIES)), [CAT_NAMES[c] for c in CATEGORIES])
    ax.set_ylim(-0.6, len(CATEGORIES) - 0.4)
    ax.set_title("Uyarılar")
    ax.set_xlabel("Zaman")
    ax.set_xlim(t.min() - 1, t.max() + 1)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt_t(x)))
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _scaled_result(row, orig_w):
    """CSV satırını küçültülmüş kare üzerine çizilebilecek hale getirir."""
    s = 640 / orig_w
    face = row.face
    if isinstance(face, tuple):
        face = tuple(int(v * s) for v in face)
    return {"face": face, "codes": [c for c in row.kodlar.split(";") if c]}


def plot_examples(df: pd.DataFrame, frames: dict, out_path: str):
    picks = [("İyi kare", df[df.kodlar == ""].sort_values("laplace", ascending=False))]
    picks.append(("En karanlık", df[df.isik_sorun == 1].sort_values("brightness")))
    picks.append(("En bulanık", df[df.netlik_sorun == 1].sort_values("laplace")))
    picks.append(("Kadraj sorunu", df[df.kadraj_sorun == 1]))
    panels = [(title, sub.iloc[0]) for title, sub in picks if len(sub)]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (title, row) in zip(axes, panels):
        img, orig_w = frames[row.t]
        vis = draw_overlay(img, _scaled_result(row, orig_w))
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title} ({fmt_t(row.t)})", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def plot_hist_eq(df: pd.DataFrame, frames: dict, out_path: str):
    # En karanlık kare: yüz varsa yüz parlaklığı, yoksa tüm kare parlaklığı
    eff = df.brightness.fillna(df.bg_brightness)
    row = df.loc[eff.idxmin()]
    img, _ = frames[row.t]
    enh = enhance_low_light(img)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for col, (title, im) in enumerate([("Orijinal", img), ("Histogram eşitleme (Y kanalı)", enh)]):
        axes[0, col].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(f"{title} – {fmt_t(row.t)}")
        axes[0, col].axis("off")
        y = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        axes[1, col].hist(y.ravel(), bins=64, range=(0, 255), color="#555")
        axes[1, col].set_xlim(0, 255)
        axes[1, col].set_xlabel("Parlaklık (Y)")
    axes[1, 0].set_ylabel("Piksel sayısı")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def run(video: str, out: str, cfg: QualityConfig | None = None) -> pd.DataFrame:
    cfg = cfg or QualityConfig()
    os.makedirs(out, exist_ok=True)
    df, frames = analyze_video(video, cfg)
    df.drop(columns=["face"]).to_csv(os.path.join(out, "kalite.csv"), index=False,
                                     float_format="%.3f", encoding="utf-8")
    plot_timeline(df, cfg, os.path.join(out, "zaman_cizelgesi.png"))
    plot_examples(df, frames, os.path.join(out, "ornek_kareler.png"))
    plot_hist_eq(df, frames, os.path.join(out, "hist_esitleme.png"))
    text = summary_text(df, f"({os.path.basename(video)})")
    with open(os.path.join(out, "ozet.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return df


def main():
    ap = argparse.ArgumentParser(description="Prova videosu görüntü kalitesi analizi (H2)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", help="Çıktı klasörü (varsayılan: sonuclar/<video adı>)")
    args = ap.parse_args()
    out = args.out or os.path.join("sonuclar", os.path.splitext(os.path.basename(args.video))[0])
    df = run(args.video, out)
    with open(os.path.join(out, "ozet.txt"), encoding="utf-8") as f:
        print(f.read())
    print(f"Çıktılar: {out}  ({len(df)} kare)")


if __name__ == "__main__":
    main()
