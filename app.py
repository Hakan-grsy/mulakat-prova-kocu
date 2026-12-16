"""Mülakat Prova Koçu – yerel Streamlit arayüzü (H5).

Çalıştırma:
    streamlit run app.py

Arayüz tarayıcıda açılır ama yalnızca bu bilgisayarda çalışır (localhost); video hiçbir
yere gönderilmez. Analiz, komut satırındaki ile aynı motoru (src/analyze_video.py) kullanır.
"""
from __future__ import annotations

import os
import re
import sys
import time
from datetime import datetime

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from analyze_video import fmt_t, run  # noqa: E402
from quality import CATEGORIES  # noqa: E402

VIDEO_DIR = os.path.join(ROOT, "videolar")
UPLOAD_DIR = os.path.join(VIDEO_DIR, "yuklenen")
OUT_DIR = os.path.join(ROOT, "sonuclar", "arayuz")
VIDEO_EXT = ("mp4", "avi", "mov", "mkv", "webm")
IFADE_MODELLERI = {"Kendi CNN (hızlı, önerilen)": "cnn", "MobileNetV3": "mobilenet_v3",
                   "EfficientNet-B0": "efficientnet_b0", "ResNet-50": "resnet50"}

st.set_page_config(page_title="Mülakat Prova Koçu", page_icon="🎥", layout="wide")


def safe_name(name: str) -> str:
    base = os.path.splitext(os.path.basename(name))[0]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", base).strip("_") or "video"


def save_upload(upload) -> str:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    ext = os.path.splitext(upload.name)[1].lower() or ".mp4"
    path = os.path.join(UPLOAD_DIR, safe_name(upload.name) + ext)
    with open(path, "wb") as f:
        f.write(upload.getbuffer())
    return path


def local_videos() -> list[str]:
    if not os.path.isdir(VIDEO_DIR):
        return []
    out = []
    for dp, _, fs in os.walk(VIDEO_DIR):
        out += [os.path.join(dp, f) for f in fs if f.lower().endswith(VIDEO_EXT)]
    return sorted(out)


def pct(series) -> float | None:
    s = series.dropna()
    return None if s.empty else 100 * float(s.mean())


def summary_markdown(text: str) -> str:
    """ozet.txt'yi Streamlit için Markdown'a çevirir (büyük harfli satırlar başlık olur)."""
    md = []
    for line in text.splitlines()[2:]:          # ilk iki satır (başlık, süre) üstte ayrıca gösteriliyor
        s = line.strip()
        if not s:
            md.append("")
        elif s.isupper() or s.startswith("DURUŞ") or s in ("Zaman aralıkları:", "Öneriler:"):
            md.append(f"#### {s.rstrip(':')}")
        elif s.startswith("•"):
            md.append(f"- {s[1:].strip()}")
        else:
            md += ["", s, ""]                   # ayrı paragraf (önceki madde ya da satırla birleşmesin)
    return "\n".join(md)


# --- Kenar çubuğu: ayarlar ---------------------------------------------------------
with st.sidebar:
    st.header("Analiz ayarları")
    use_gaze = st.checkbox("Göz teması ve baş hareketi (MediaPipe)", value=True)
    use_ifade = st.checkbox("Yüz ifadesi (CNN)", value=True)
    model_label = st.selectbox("İfade modeli", list(IFADE_MODELLERI), disabled=not use_ifade)
    use_yolo = st.checkbox("Duruş ve kadrajdaki kişi sayısı (YOLO-pose)", value=True)
    use_enhance = st.checkbox("Karanlık / bulanık karelerde görüntü iyileştirme", value=True,
                              help="Gama, CLAHE ve keskinleştirme; yalnız modellere verilen kare iyileştirilir, "
                                   "kalite ölçümü orijinal kareden yapılır.")
    anonim = st.checkbox("Örnek karelerde yüzü bulanıklaştır", value=False)
    st.divider()
    st.subheader("Canlı takip")
    canli = st.checkbox("Analiz sırasında işaretli kareyi göster", value=True,
                        help="Yüz ve göz kutuları, MediaPipe iris noktaları, YOLO-pose noktaları ve kararlar "
                             "her analiz edilen karede çizilir.")
    isaretli = st.checkbox("İşaretli videoyu kaydet", value=True,
                           help="Sonuçlarda 'İşaretli video' sekmesinde baştan izlenebilir.")
    fps = st.select_slider("Saniyede analiz edilen kare", options=[1, 2, 3, 5], value=2,
                           help="Daha çok kare: canlı takip daha akıcı, analiz daha uzun sürer. "
                                "Rapor yüzdeleri değişmez.")
    st.divider()
    st.caption("🔒 Video bu bilgisayarda işlenir; internete gönderilmez. "
               "Sonuçlar `sonuclar/arayuz/` klasörüne kaydedilir.")

# --- Başlık ------------------------------------------------------------------------
st.title("🎥 Mülakat Prova Koçu")
st.write("Prova mülakat videonu yükle; göz teması, yüz ifadesi, baş hareketi, ışık, netlik ve kadraj "
         "hakkında **zamana bağlı** geri bildirim al. Geri bildirim gözlenebilir davranışa dayanır "
         "(ör. kameraya bakma oranı, gülümseme), duygu tahmini yapmaz.")

# --- Video seçimi -----------------------------------------------------------------
tab_up, tab_local = st.tabs(["📤 Video yükle", "📁 Kayıtlı videolardan seç"])
video_path = None
with tab_up:
    upload = st.file_uploader("Video dosyası", type=list(VIDEO_EXT),
                              help="Telefon ya da bilgisayar kamerasıyla çekilmiş bir prova videosu.")
    if upload is not None:
        video_path = ("upload", upload)
with tab_local:
    vids = local_videos()
    if vids:
        default = next((i for i, p in enumerate(vids) if "gulumsuyor" in p), 0)
        choice = st.selectbox("videolar/ klasöründeki videolar", vids, index=default,
                              format_func=lambda p: os.path.relpath(p, VIDEO_DIR))
        if st.toggle("Bu videoyu kullan", value=upload is None):
            video_path = ("local", choice)
    else:
        st.info("videolar/ klasöründe video yok.")

start = st.button("▶ Analizi başlat", type="primary", disabled=video_path is None)

if start and video_path is not None:
    kind, obj = video_path
    path = save_upload(obj) if kind == "upload" else obj
    out = os.path.join(OUT_DIR, f"{safe_name(path)}_{datetime.now():%Y%m%d_%H%M%S}")
    bar = st.progress(0.0, text="Modeller yükleniyor…")
    live = st.empty()

    def on_frame(t, img_bgr):
        live.image(img_bgr[:, :, ::-1], caption=f"Canlı takip – {fmt_t(t)}", width="stretch")

    def on_progress(t, total):
        frac = min(1.0, t / total) if total else 0.0
        bar.progress(frac, text=f"Analiz ediliyor… {fmt_t(t)} / {fmt_t(total)}")

    t0 = time.perf_counter()
    try:
        df = run(path, out, gaze=None if use_gaze else False, enhance=use_enhance, anonim=anonim,
                 yolo=None if use_yolo else False, ifade=None if use_ifade else False,
                 ifade_model=IFADE_MODELLERI[model_label], progress=on_progress,
                 step_s=1.0 / fps, on_frame=on_frame if canli else None, isaretli_video=isaretli)
    except Exception as e:  # noqa: BLE001 – kullanıcıya anlaşılır hata göster
        bar.empty()
        st.error(f"Analiz yapılamadı: {e}")
        st.stop()
    bar.progress(1.0, text="Tamamlandı")
    live.empty()
    st.session_state["sonuc"] = {"df": df, "out": out, "video": path,
                                 "sure": time.perf_counter() - t0}

# --- Sonuçlar ----------------------------------------------------------------------
res = st.session_state.get("sonuc")
if res is None:
    st.stop()

df, out = res["df"], res["out"]
st.divider()
st.subheader(f"Sonuçlar – {os.path.basename(res['video'])}")
st.caption(f"Analiz edilen süre {fmt_t(df.t.iloc[-1])} ({len(df)} kare) · "
           f"işlem süresi {res['sure']:.1f} sn · çıktı klasörü: `{os.path.relpath(out, ROOT)}`")

# Özet göstergeler
cols = st.columns(3) + st.columns(3)
look = pct(df.kameraya_bakiyor) if "kameraya_bakiyor" in df else None
cols[0].metric("Kameraya bakma", "–" if look is None else f"%{look:.0f}",
               help="Yüzün görüldüğü ve göz kırpılmayan karelerde kameraya bakılan süre oranı")
if "ifade_grup" in df:
    g = df.ifade_grup.fillna("")
    g = g[g != ""]
    cols[1].metric("Gülümseme", "–" if g.empty else f"%{100 * (g == 'gulumseme').mean():.0f}",
                   help="Yüzün görüldüğü karelerde gülümseme oranı")
    cols[2].metric("Gergin ifade", "–" if g.empty else f"%{100 * (g == 'gergin').mean():.0f}",
                   help="Kaşlar çatık, dudaklar gergin gibi gözlenen ifade (duygu tahmini değil)")
else:
    cols[1].metric("Gülümseme", "–")
    cols[2].metric("Gergin ifade", "–")
names = {"isik": "Işık sorunu", "netlik": "Netlik sorunu", "kadraj": "Kadraj sorunu"}
for i, cat in enumerate(CATEGORIES):
    cols[3 + i].metric(names[cat], f"%{100 * df[f'{cat}_sorun'].mean():.0f}", help="Sorun görülen süre oranı")

with open(os.path.join(out, "ozet.txt"), encoding="utf-8") as f:
    ozet = f.read()


def show_img(name, caption=None):
    p = os.path.join(out, name)
    if os.path.exists(p):
        st.image(p, caption=caption, width="stretch")
    else:
        st.info("Bu videoda gösterilecek bir örnek yok.")


t0_, t1, t2, t3, t4, t5 = st.tabs(["🎯 İşaretli video", "📝 Özet ve öneriler", "📈 Zaman çizelgesi",
                                   "🖼 Örnek kareler", "💡 Görüntü iyileştirme", "📊 Ham veri"])
with t0_:
    vp = os.path.join(out, "isaretli_video.mp4")
    if os.path.exists(vp):
        st.caption("Sistemin her karede ne gördüğü: yeşil/turuncu kutu Haar yüz, mavi kutu Haar göz ve kırmızı "
                   "nokta Otsu ile bulunan göz bebeği, sarı çizgi ve pembe halka MediaPipe göz konturu ve iris, "
                   "mor noktalar YOLO-pose. Alt panelde göz teması kararı, baş açısı ve ifade.")
        with open(vp, "rb") as f:
            st.video(f.read())
    else:
        st.info("İşaretli video kaydedilmedi (kenar çubuğunda 'İşaretli videoyu kaydet' seçeneği).")
with t1:
    st.markdown(summary_markdown(ozet))
    st.download_button("Özeti indir (.txt)", ozet, file_name="ozet.txt")
with t2:
    show_img("zaman_cizelgesi.png", "Üstte ışık ve netlik ölçümleri, altta uyarıların zaman aralıkları")
with t3:
    show_img("ornek_kareler.png", "Her sorun türü için en belirgin kare")
with t4:
    show_img("hist_esitleme.png", "En karanlık kare: histogram eşitleme öncesi / sonrası")
    show_img("iyilestirme.png", "Karanlık ve bulanık kare: gama, CLAHE ve keskinleştirme")
with t5:
    st.dataframe(df.drop(columns=["face", "eyes"], errors="ignore"), width="stretch", height=400)
    with open(os.path.join(out, "kalite.csv"), "rb") as f:
        st.download_button("CSV indir", f.read(), file_name="kalite.csv", mime="text/csv")

with st.expander("🎬 Videoyu izle"):
    st.video(res["video"])
