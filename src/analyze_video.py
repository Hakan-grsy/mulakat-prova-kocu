"""Prova videosunu saniyede bir kare örnekleyerek analiz eder.

Modüller:
  H2 görüntü kalitesi (quality.py) – histogram, Laplace/Sobel, Otsu+morfoloji, Lab, Haar
  İyileştirme (enhance.py) – karanlık/bulanık karede gama, CLAHE, keskinleştirme; analiz
      modellerine iyileştirilmiş kare verilir (--no-enhance ile kapatılır)
  H3 klasik (eyes_classic.py) – Haar göz + Otsu göz bebeği
  H3 derin (gaze.py, MediaPipe) – models/face_landmarker.task varsa otomatik; --no-gaze kapatır
  YOLO-pose (yolo_pose.py) – kişi sayısı, baş yönü, omuz eğimi; ultralytics varsa; --no-yolo
  H4 ifade (expression.py) – FER-2013 ile eğitilmiş CNN; models/ifade/<model>.pt varsa
      otomatik (varsayılan: kendi CNN, CPU'da ~2 ms/yüz); --no-ifade kapatır, --ifade-model seçer.
      Raporlanan: gülümseme ve gergin ifade oranı/aralıkları (iç duygu değil, gözlenen ifade).

Kullanım:
    python src/analyze_video.py --video videolar/prova1.mp4 --out sonuclar/prova1

Çıktılar (--out klasörüne):
    kalite.csv          saniye başına ölçümler, uyarı kodları, kategori bayrakları,
                        baş açıları, göz bebeği oranları, kameraya_bakiyor (1/0/boş)
    zaman_cizelgesi.png parlaklık, netlik, baş açıları ve uyarı bantları
    ornek_kareler.png   her sorun türü için en kötü kare (kutulu)
    hist_esitleme.png   en karanlık kare: histogram eşitleme öncesi / sonrası
    iyilestirme.png     en karanlık ve en bulanık kare: gama, CLAHE, keskinleştirme karşılaştırması
    ozet.txt            adaya yönelik Türkçe özet ve zaman aralıkları

Fonksiyonlar Streamlit arayüzünden (H5) de aynen çağrılacak.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality import (CATEGORIES, WARNINGS, QualityConfig, analyze_frame,  # noqa: E402
                     draw_overlay, enhance_low_light, laplace_var, load_cascade, netlik_norm)
from enhance import (anonymize_face, auto_enhance, contrast_stretch,  # noqa: E402
                     gamma_correct, unsharp_mask)
from eyes_classic import ClassicEyeAnalyzer, draw_eyes  # noqa: E402

CAT_NAMES = {"isik": "Işık", "netlik": "Netlik", "kadraj": "Kadraj"}


def iter_frames(path: str, step_s: float = 1.0):
    """Videodan step_s saniyede bir (t, kare) üretir."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Video açılamadı: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx, next_t = 0, 0.0
    while True:
        if not cap.grab():                 # incelenmeyen kareler BGR'ye çevrilmez (hız)
            break
        t = idx / fps
        if t + 1e-6 >= next_t:
            ok, frame = cap.retrieve()
            if not ok:
                break
            # Karenin gerçek zamanı verilir; video istenenden düşük fps'liyse zaman kaymasın
            yield round(t, 3), frame
            while next_t <= t + 1e-6:
                next_t += step_s
        idx += 1
    cap.release()


def video_duration(path: str) -> float:
    """Videonun süresi (sn); okunamazsa 0."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return float(n / fps) if n > 0 else 0.0


def _make_gaze(gaze):
    """gaze=None: model dosyası varsa H3'ü aç. True: zorunlu. False: kapalı."""
    if gaze is False:
        return None
    from gaze import MODEL_PATH, GazeAnalyzer
    if gaze is None and not os.path.exists(MODEL_PATH):
        return None
    return GazeAnalyzer()


def _make_yolo(yolo):
    """yolo=None: ultralytics kurulu ve model varsa YOLO-pose'u aç."""
    if yolo is False:
        return None
    try:
        from yolo_pose import POSE_MODEL, YoloPose
    except ImportError:
        if yolo:
            raise
        return None
    if yolo is None and not os.path.exists(POSE_MODEL):
        return None
    try:
        return YoloPose()
    except ImportError:
        if yolo:
            raise
        return None


def _make_expr(ifade, model_name: str = "cnn"):
    """ifade=None: models/ifade/<model_name>.pt varsa ifade tanımayı aç (CPU'da)."""
    if ifade is False:
        return None
    try:
        from expression import MODEL_DIR, ExpressionPredictor
    except ImportError:
        if ifade:
            raise
        return None
    path = os.path.join(MODEL_DIR, f"{model_name}.pt")
    if not os.path.exists(path):
        if ifade:
            raise FileNotFoundError(path)
        return None
    return ExpressionPredictor(path, device="cpu")


def kutu(pts):
    """MediaPipe yüz noktalarını çevreleyen kutu (x, y, w, h); nokta yoksa None."""
    if pts is None:
        return None
    (x0, y0), (x1, y1) = pts.min(0).astype(int), pts.max(0).astype(int)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    return x0, y0, int(x1) - x0, int(y1) - y0


def expression_row(ep, frame_bgr, face, smile_p: float = 0.5, mp_smile: float | None = None,
                   mp_smile_max: float = 0.3) -> dict:
    """Yüz kutusundan ifade olasılıkları ve gözlenebilir ifade grubu.

    Mutlu olasılığı ≥ smile_p ise "gulumseme"; değilse en olası sınıfın grubu (kızgın, korku,
    üzgün, iğrenme -> "gergin"; nötr, şaşkın -> "notr").
      * Dört gergin sınıfın olasılıkları toplanıp eşikle karşılaştırılmaz: küçük olasılıklar
        toplanınca nötr yüzler gergin sayılıyordu (nötr yüzlü videoda %71).
      * İkinci, bağımsız yöntemle kontrol: MediaPipe'ın mouthSmile katsayısı (mp_smile)
        ≥ mp_smile_max ise kişi gülümsüyordur; CNN "gergin" dese bile "notr" sayılır
        (online görüşme videosunda gülümseyen adamın gergin oranı %46 -> %7, GENKI'den
        kurulan videoda gülümseme doğruluğu değişmedi, %93,2)."""
    from expression import CLASSES, CLASSES_TR, GROUP
    if face is None:
        return {"ifade": "", "p_gulumseme": np.nan, "p_gergin": np.nan, "ifade_grup": ""}
    p = ep.predict_face(frame_bgr, face)
    p_smile = float(p[CLASSES.index("happy")])
    p_tense = float(sum(p[i] for i, c in enumerate(CLASSES) if GROUP[c] == "gergin"))
    top = CLASSES[int(p.argmax())]
    tense = GROUP[top] == "gergin" and not (mp_smile is not None and mp_smile >= mp_smile_max)
    grup = "gulumseme" if p_smile >= smile_p else "gergin" if tense else "notr"
    return {"ifade": CLASSES_TR[int(p.argmax())], "p_gulumseme": p_smile, "p_gergin": p_tense,
            "ifade_grup": grup}


def analyze_video(path: str, cfg: QualityConfig | None = None, step_s: float = 1.0,
                  keep_frames: bool = True, gaze: bool | None = None, enhance: bool = True,
                  yolo: bool | None = None, ifade: bool | None = None, ifade_model: str = "cnn",
                  progress=None, on_frame=None, annot_path: str | None = None):
    """Videoyu analiz eder. (DataFrame, {t: kare}) döndürür.

    enhance=True: kalite modülünün karanlık/bulanık dediği karelerde göz analizlerine
    iyileştirilmiş kare verilir (kalite ölçümleri her zaman orijinal kareden alınır).
    progress: isteğe bağlı fonksiyon, her karede progress(t, toplam_süre) çağrılır (arayüz için).
    on_frame: isteğe bağlı fonksiyon, her karede on_frame(t, işaretli_kare_bgr) çağrılır
        (canlı takip görüntüsü: yüz/göz kutuları, iris, YOLO noktaları, kararlar; overlay.py).
    annot_path: verilirse işaretli kareler bu yola H.264 video olarak yazılır (1/step_s fps).
    """
    total = video_duration(path)
    cfg = cfg or QualityConfig.default()
    cascade = load_cascade()
    eyes = ClassicEyeAnalyzer()
    ga = _make_gaze(gaze)
    yp = _make_yolo(yolo)
    ep = _make_expr(ifade, ifade_model)
    rows, frames = [], {}
    draw = on_frame is not None or annot_path is not None
    writer = None
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    out_fps = min(1.0 / step_s, src_fps)          # işaretli video gerçek hızda oynasın
    if draw:
        from overlay import annotate
    try:
        for t, frame in iter_frames(path, step_s):
            ann = {}
            r = analyze_frame(frame, cascade, cfg, yedek_yuz=None if ga is None else
                              lambda f: kutu(ga.analyze(f).get("landmarks")))
            face = r.pop("face")
            codes = r.pop("codes")
            r.update(t=t, face=face, kodlar=";".join(codes))
            if progress is not None:
                progress(t, total)
            model_frame, steps = auto_enhance(frame, codes) if enhance else (frame, "")
            r["iyilestirme"] = steps
            r.update(eyes.analyze(cv2.cvtColor(model_frame, cv2.COLOR_BGR2GRAY), face))
            mp_box = None
            if ga is not None:
                g = ga.analyze(model_frame)
                pts = g.pop("landmarks", None)
                ann["landmarks"] = pts
                mp_box = kutu(pts)
                g["mp_yuz"] = g.pop("face_found")
                r.update(g)
            if ep is not None:
                # Yüz kesiti: MediaPipe noktalarının kutusu (alın ve çeneyi de içerir; FER-2013
                # görüntülerine daha yakın). Haar kutusu dar olduğundan konuşan/yana dönük
                # yüzlerde gergin oranını şişiriyordu (%64 -> %36). MediaPipe yoksa Haar.
                sm = r.get("mouthSmileLeft"), r.get("mouthSmileRight")
                mp_smile = None if mp_box is None or any(v is None or np.isnan(v) for v in sm)                     else float(np.mean(sm))
                r.update(expression_row(ep, model_frame, mp_box if mp_box is not None else face,
                                        mp_smile=mp_smile))
            if yp is not None:
                y = yp.analyze(model_frame)
                ann["yolo_kutu"] = y.pop("yolo_kutu", None)
                ann["yolo_kp"] = y.pop("yolo_kp", None)
                r.update(y)
            rows.append(r)
            if draw:
                img = annotate(frame, {**r, **ann, "codes": codes})
                if on_frame is not None:
                    on_frame(t, img)
                if annot_path is not None:
                    if writer is None:
                        writer = cv2.VideoWriter(annot_path, cv2.VideoWriter_fourcc(*"avc1"),
                                                 out_fps, (img.shape[1], img.shape[0]))
                        if not writer.isOpened():          # H.264 yoksa mp4v
                            writer = cv2.VideoWriter(annot_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                                     out_fps, (img.shape[1], img.shape[0]))
                    writer.write(img)
            if keep_frames:
                # Bellek için küçültülmüş kopya
                h, w = frame.shape[:2]
                frames[t] = (cv2.resize(frame, (640, int(640 * h / w))), w)
    finally:
        if ga is not None:
            ga.close()
        if writer is not None:
            writer.release()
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


def gaze_summary(df: pd.DataFrame, head_turn_deg: float = 25.0):
    """Göz teması ve baş hareketi özeti (satır listesi + öneri listesi). H3 yoksa boş."""
    if "kameraya_bakiyor" not in df.columns:
        return [], []
    look = df.kameraya_bakiyor
    valid = look.notna()
    lines, tips = ["GÖZ TEMASI VE BAŞ HAREKETİ"], []
    if valid.sum() == 0:
        lines.append("Yüz noktaları hiçbir karede bulunamadı; göz teması ölçülemedi.")
        return lines, tips
    pct = 100 * look[valid].mean()
    lines.append(f"Konuşmanın %{pct:.0f}'inde kameraya baktın "
                 f"(yüzün görüldüğü ve göz kırpılmayan {int(valid.sum())} karede).")
    away = segments((look == 0).tolist(), df.t.tolist(), min_len=3, max_gap=1)
    if away:
        lines.append("  • Kameraya bakmadığın aralıklar: " +
                     ", ".join(f"{fmt_t(a)}–{fmt_t(b)}" for a, b in away))
    turned = (df.yaw.abs() > head_turn_deg)
    if turned.any():
        segs = segments(turned.tolist(), df.t.tolist(), min_len=2, max_gap=1)
        lines.append(f"Başın yana dönük olduğu süre: %{100 * turned.mean():.0f}")
        if segs:
            lines.append("  • Başın yana dönük olduğu aralıklar: " +
                         ", ".join(f"{fmt_t(a)}–{fmt_t(b)}" for a, b in segs))
    yaw_std, pitch_std = df.yaw.std(), df.pitch.std()
    if not np.isnan(yaw_std):
        lines.append(f"Baş hareketi (std): yatay {yaw_std:.1f}°, dikey {pitch_std:.1f}°")
    if pct < 60:
        tips.append("Cevap verirken ekrandaki yüze değil kameranın merceğine bakmaya çalış; "
                    "görüşme penceresini kameranın hemen altına taşımak yardımcı olur.")
    if turned.mean() > 0.15:
        tips.append("Başını sık sık yana çeviriyorsun; notlarını kameranın yakınına koy.")
    return lines, tips


def expression_summary(df: pd.DataFrame):
    """Yüz ifadesi özeti: gözlenebilir davranış (gülümseme, gergin ifade), iç duygu değil."""
    if "ifade_grup" not in df.columns:
        return [], []
    valid = df.ifade_grup.fillna("") != ""
    if valid.sum() == 0:
        return [], []
    g = df.ifade_grup[valid]
    smile, tense = (g == "gulumseme").mean(), (g == "gergin").mean()
    lines = ["YÜZ İFADESİ",
             f"Yüzünün görüldüğü {int(valid.sum())} karede: gülümseme %{100 * smile:.0f}, "
             f"nötr %{100 * (g == 'notr').mean():.0f}, gergin ifade %{100 * tense:.0f}"]
    for key, label in (("gulumseme", "Gülümsediğin aralıklar"), ("gergin", "İfadenin gerginleştiği aralıklar")):
        segs = segments((df.ifade_grup == key).tolist(), df.t.tolist(), min_len=3, max_gap=1)
        if segs:
            lines.append(f"  • {label}: " + ", ".join(f"{fmt_t(a)}–{fmt_t(b)}" for a, b in segs))
    tips = []
    if smile < 0.10:
        tips.append("Neredeyse hiç gülümsemedin; selamlaşırken ve kendini tanıtırken hafif bir "
                    "gülümseme daha sıcak bir izlenim bırakır.")
    if tense > 0.25:
        tips.append("Kaşların ve dudakların sık sık gergin görünüyor; cevaba başlamadan önce bir "
                    "nefes alıp yüz kaslarını gevşetmeyi dene.")
    return lines, tips


def summary_text(df: pd.DataFrame, video_name: str = "") -> str:
    n = len(df)
    lines = [f"PROVA VİDEOSU – ANALİZ ÖZETİ {video_name}".strip(),
             f"Analiz edilen süre: {fmt_t(df.t.iloc[-1])} ({n} kare, saniyede "
             f"{1 / max(1e-6, float(df.t.diff().median())) if n > 1 else 1:.0f})", ""]
    g_lines, g_tips = gaze_summary(df)
    if g_lines:
        lines += g_lines + [""]
    try:
        from yolo_pose import posture_summary
        p_lines, p_tips = posture_summary(df)
    except ImportError:
        p_lines, p_tips = [], []
    if p_lines:
        lines += p_lines + [""]
    e_lines, e_tips = expression_summary(df)
    if e_lines:
        lines += e_lines + [""]
    g_tips = g_tips + e_tips + p_tips
    lines.append("GÖRÜNTÜ KALİTESİ")
    face_pct = 100 * (~df.kodlar.str.contains("NO_FACE")).mean()
    lines.append(f"Yüzün kadrajda görüldüğü süre: %{face_pct:.0f}")
    for cat in CATEGORIES:
        pct = 100 * df[f"{cat}_sorun"].mean()
        lines.append(f"{CAT_NAMES[cat]} sorunu olan süre: %{pct:.0f}")
    lines.append("")

    all_codes = [c for k in df.kodlar if k for c in k.split(";")]
    if not all_codes:
        lines.append("Görüntü kalitesi videonun tamamında iyi. Tebrikler!")
        if g_tips:
            lines += ["", "Öneriler:"] + [f"  • {t}" for t in g_tips]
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
        "WINDOW": "Arkandaki pencereyi perdeyle kapat ya da kameranın açısını değiştir.",
        "WARM": "Sarı ışık görüntüyü turuncuya çeviriyor; beyaz (gün ışığı) bir lamba dene.",
        "COOL": "Görüntü mavi tonlu; ekran ışığı yerine ortam ışığını artır.",
    }
    for tip in g_tips:
        lines.append(f"  • {tip}")
    counts = pd.Series(all_codes).value_counts()
    seen = set()
    for code in counts.index:
        tip = tips.get(code)
        if tip and tip not in seen and counts[code] >= 2:
            seen.add(tip)
            lines.append(f"  • {tip}")
    return "\n".join(lines)


def plot_timeline(df: pd.DataFrame, cfg: QualityConfig, out_path: str):
    has_gaze = "kameraya_bakiyor" in df.columns and df.kameraya_bakiyor.notna().any()
    n_rows = 4 if has_gaze else 3
    ratios = [2, 2, 2, 1.6] if has_gaze else [2, 2, 1.3]
    fig, axes = plt.subplots(n_rows, 1, figsize=(11, 2.4 * n_rows), sharex=True,
                             gridspec_kw={"height_ratios": ratios})
    t = df.t
    if has_gaze:
        ax = axes[2]
        ax.plot(t, df.yaw, label="Yaw (sağa/sola)", color="#8c564b")
        ax.plot(t, df.pitch, label="Pitch (yukarı/aşağı)", color="#e377c2")
        ax.axhspan(-25, 25, color="#2ca02c", alpha=0.08)
        ax.set_ylabel("Derece")
        ax.legend(loc="upper right", fontsize=8, ncol=2)
        ax.set_title("Baş pozu (MediaPipe)")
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
    ax.semilogy(t, netlik_norm(df.laplace, df.brightness).clip(lower=1), color="#2ca02c", label="Laplace varyansı (yüz, parlaklığa göre)")
    ax.semilogy(t, df.frame_laplace.clip(lower=1), color="#999", lw=1, ls="--",
                label="Tüm kare (yüz yokken)")
    ax.axhline(cfg.blur_var, color="#d62728", lw=1, ls=":", label="Bulanıklık eşiği (yüz)")
    ax.set_ylabel("Varyans (log)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Netlik")

    ax = axes[-1]
    colors = {"isik": "#ff7f0e", "netlik": "#2ca02c", "kadraj": "#9467bd", "goz": "#1f77b4",
              "kisi": "#d62728", "gulumseme": "#bcbd22", "gergin": "#8c564b"}
    bands = [(cat, df[f"{cat}_sorun"].tolist(), CAT_NAMES[cat]) for cat in CATEGORIES]
    if has_gaze:
        bands.append(("goz", (df.kameraya_bakiyor == 0).tolist(), "Göz teması yok"))
    if "ifade_grup" in df.columns:
        bands.append(("gulumseme", (df.ifade_grup == "gulumseme").tolist(), "Gülümseme"))
        bands.append(("gergin", (df.ifade_grup == "gergin").tolist(), "Gergin ifade"))
    if "yolo_kisi" in df.columns:
        bands.append(("kisi", (df.yolo_kisi > 1).tolist(), "Başka kişi"))
    for i, (key, flags, _) in enumerate(bands):
        for a, b in segments(flags, t.tolist(), min_len=1, max_gap=1):
            ax.broken_barh([(a - 0.5, b - a + 1)], (i - 0.4, 0.8), color=colors[key])
    ax.set_yticks(range(len(bands)), [name for *_, name in bands])
    ax.set_ylim(-0.6, len(bands) - 0.4)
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


def plot_examples(df: pd.DataFrame, frames: dict, out_path: str, anonim: bool = False):
    """Her sorun türü için örnek kare. anonim=True: yüz Gauss ile bulanıklaştırılır
    (raporda / sunumda paylaşılacak görseller için; ders 8 + ders 12 anonimleştirme)."""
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
        res = _scaled_result(row, orig_w)
        if anonim:
            img = anonymize_face(img, res["face"])
        elif isinstance(row.get("eyes"), list):
            img = draw_eyes(img, {"eyes": row.eyes}, 640 / orig_w)
        vis = draw_overlay(img, res)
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


def plot_enhance(df: pd.DataFrame, frames: dict, out_path: str):
    """En karanlık ve en bulanık karede klasik iyileştirme yöntemlerinin karşılaştırması."""
    rows = []
    eff = df.brightness.fillna(df.bg_brightness)
    img, _ = frames[df.loc[eff.idxmin()].t]
    rows.append(("Karanlık", img, [
        ("Orijinal", img),
        ("Kontrast germe (ders 5)", contrast_stretch(img)),
        ("Gama (ders 5)", gamma_correct(img)),
        ("Hist. eşitleme (ders 6)", enhance_low_light(img)),
        ("CLAHE (ders 6)", enhance_low_light(img, "clahe")),
    ]))
    sharp = df.laplace.fillna(df.frame_laplace)
    img, _ = frames[df.loc[sharp.idxmin()].t]
    rows.append(("Bulanık", img, [
        ("Orijinal", img),
        ("Keskinleştirme maskesi 3×3 (ders 7)", cv2.filter2D(
            img, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32))),
        ("Unsharp mask (ders 7)", unsharp_mask(img, 1.5, 2.0)),
        ("Gauss + unsharp (ders 7-8)", unsharp_mask(cv2.GaussianBlur(img, (3, 3), 0), 1.5, 2.0)),
    ]))
    ncol = max(len(r[2]) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(3.2 * ncol, 2.8 * len(rows)))
    for i, (name, _, panels) in enumerate(rows):
        for j in range(ncol):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(panels):
                title, im = panels[j]
                g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                ax.set_title(f"{title}\nort. {g.mean():.0f} · Laplace {laplace_var(g):.0f}",
                             fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def run(video: str, out: str, cfg: QualityConfig | None = None,
        gaze: bool | None = None, enhance: bool = True, anonim: bool = False,
        yolo: bool | None = None, ifade: bool | None = None,
        ifade_model: str = "cnn", progress=None, step_s: float = 1.0, on_frame=None,
        isaretli_video: bool = False) -> pd.DataFrame:
    cfg = cfg or QualityConfig.default()
    os.makedirs(out, exist_ok=True)
    annot = os.path.join(out, "isaretli_video.mp4") if isaretli_video else None
    df, frames = analyze_video(video, cfg, step_s=step_s, gaze=gaze, enhance=enhance, yolo=yolo,
                               ifade=ifade, ifade_model=ifade_model, progress=progress,
                               on_frame=on_frame, annot_path=annot)
    df.drop(columns=["face", "eyes"], errors="ignore").to_csv(
        os.path.join(out, "kalite.csv"), index=False, float_format="%.3f", encoding="utf-8")
    plot_timeline(df, cfg, os.path.join(out, "zaman_cizelgesi.png"))
    plot_examples(df, frames, os.path.join(out, "ornek_kareler.png"), anonim=anonim)
    plot_hist_eq(df, frames, os.path.join(out, "hist_esitleme.png"))
    plot_enhance(df, frames, os.path.join(out, "iyilestirme.png"))
    text = summary_text(df, f"({os.path.basename(video)})")
    with open(os.path.join(out, "ozet.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return df


def main():
    ap = argparse.ArgumentParser(description="Prova videosu analizi (H2 kalite, H3 göz teması, H4 ifade)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", help="Çıktı klasörü (varsayılan: sonuclar/<video adı>)")
    ap.add_argument("--no-gaze", action="store_true", help="H3 göz teması analizini kapat")
    ap.add_argument("--no-yolo", action="store_true", help="YOLO-pose (kişi sayısı, duruş) kapat")
    ap.add_argument("--no-enhance", action="store_true",
                    help="karanlık/bulanık karelerde iyileştirmeyi kapat")
    ap.add_argument("--anonim", action="store_true", help="örnek karelerde yüzü bulanıklaştır")
    ap.add_argument("--no-ifade", action="store_true", help="H4 yüz ifadesi analizini kapat")
    ap.add_argument("--isaretli", action="store_true",
                    help="yüz/göz/iris/YOLO işaretli videoyu da yaz (isaretli_video.mp4)")
    ap.add_argument("--fps", type=float, default=1.0, help="saniyede analiz edilen kare (varsayılan 1)")
    ap.add_argument("--ifade-model", default="cnn",
                    choices=["cnn", "mobilenet_v3", "efficientnet_b0", "resnet50"],
                    help="models/ifade/ altındaki ifade modeli (varsayılan: kendi CNN)")
    args = ap.parse_args()
    out = args.out or os.path.join("sonuclar", os.path.splitext(os.path.basename(args.video))[0])
    t0 = time.perf_counter()
    df = run(args.video, out, gaze=False if args.no_gaze else None,
             enhance=not args.no_enhance, anonim=args.anonim,
             yolo=False if args.no_yolo else None,
             ifade=False if args.no_ifade else None, ifade_model=args.ifade_model,
             step_s=1.0 / args.fps, isaretli_video=args.isaretli)
    elapsed = time.perf_counter() - t0
    with open(os.path.join(out, "ozet.txt"), encoding="utf-8") as f:
        print(f.read())
    print(f"Çıktılar: {out}  ({len(df)} kare, işlem süresi {elapsed:.1f} sn)")


if __name__ == "__main__":
    main()
