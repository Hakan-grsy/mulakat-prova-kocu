"""Mülakat Prova Koçu – yerel Streamlit arayüzü (H5).

    streamlit run app.py        (Windows'ta baslat.bat)

Yalnız bu bilgisayarda çalışır (localhost); video hiçbir yere gönderilmez. Üç sayfa:
    Video analizi  : hazır videoyu yükle, zaman çizelgeli rapor al
    Prova modu     : kamerayı kontrol et, soruları yanıtla, kayıt soru soru analiz edilsin
    Nasıl çalışır  : hangi ölçüm hangi görüntü işleme yöntemiyle yapılıyor
Analiz motoru komut satırıyla aynıdır (src/analyze_video.py).
"""
from __future__ import annotations

import os
import re
import sys
import time
from datetime import datetime

import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import arayuz as ui  # noqa: E402
from analyze_video import fmt_t, run  # noqa: E402
from prova import SORULAR, ProvaKaydi, soru_ozeti, soru_yorumu  # noqa: E402

VIDEO_DIR = os.path.join(ROOT, "videolar")
OUT_DIR = os.path.join(ROOT, "sonuclar", "arayuz")
VIDEO_EXT = ("mp4", "avi", "mov", "mkv", "webm")
IFADE_MODELLERI = {"Kendi CNN (hızlı, önerilen)": "cnn", "MobileNetV3": "mobilenet_v3",
                   "EfficientNet-B0": "efficientnet_b0", "ResNet-50": "resnet50"}


def safe_name(name: str) -> str:
    base = os.path.splitext(os.path.basename(name))[0]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", base).strip("_") or "video"


def save_upload(upload) -> str:
    klasor = os.path.join(VIDEO_DIR, "yuklenen")
    os.makedirs(klasor, exist_ok=True)
    ext = os.path.splitext(upload.name)[1].lower() or ".mp4"
    path = os.path.join(klasor, safe_name(upload.name) + ext)
    with open(path, "wb") as f:
        f.write(upload.getbuffer())
    return path


def local_videos() -> list[str]:
    return sorted(os.path.join(dp, f) for dp, _, fs in os.walk(VIDEO_DIR) for f in fs
                  if f.lower().endswith(VIDEO_EXT))


def ayarlar(anahtar: str) -> dict:
    """Katlanır analiz ayarları; run() parametrelerini döndürür."""
    with st.expander("Analiz ayarları"):
        a, b = st.columns(2)
        with a:
            goz = st.checkbox("Göz teması ve baş hareketi (MediaPipe)", True, key=anahtar + "goz")
            ifade = st.checkbox("Yüz ifadesi (CNN)", True, key=anahtar + "ifade")
            model = st.selectbox("İfade modeli", list(IFADE_MODELLERI), disabled=not ifade, key=anahtar + "model")
            yolo = st.checkbox("Duruş ve kişi sayısı (YOLO-pose)", True, key=anahtar + "yolo")
        with b:
            iyi = st.checkbox("Karanlık ve bulanık kareleri iyileştir", True, key=anahtar + "iyi",
                              help="Gama, CLAHE ve keskinleştirme. Kalite ölçümü yine orijinal kareden yapılır.")
            canli = st.checkbox("Analiz sırasında canlı takibi göster", True, key=anahtar + "canli")
            anonim = st.checkbox("Örnek karelerde yüzü bulanıklaştır", False, key=anahtar + "anonim")
            fps = st.select_slider("Saniyede analiz edilen kare", [1, 2, 3, 5], 2, key=anahtar + "fps")
    return dict(gaze=None if goz else False, ifade=None if ifade else False, yolo=None if yolo else False,
                ifade_model=IFADE_MODELLERI[model], enhance=iyi, anonim=anonim, step_s=1.0 / fps, canli=canli)


def analiz_et(path: str, ayar: dict, anahtar: str, sorular=None, baslangiclar=None):
    """Videoyu analiz eder, sonucu oturuma yazar."""
    ayar = dict(ayar)
    canli = ayar.pop("canli")
    out = os.path.join(OUT_DIR, f"{safe_name(path)}_{datetime.now():%Y%m%d_%H%M%S}")
    bar, live = st.progress(0.0, text="Modeller yükleniyor…"), st.empty()

    def ilerle(t, total):
        bar.progress(min(1.0, t / total) if total else 0.0, text=f"Analiz ediliyor: {fmt_t(t)} / {fmt_t(total)}")

    t0 = time.perf_counter()
    try:
        df = run(path, out, progress=ilerle, isaretli_video=True,
                 on_frame=(lambda t, im: live.image(im[:, :, ::-1], width="stretch")) if canli else None, **ayar)
    except Exception as e:  # noqa: BLE001 – kullanıcıya anlaşılır hata göster
        bar.empty()
        st.error(f"Bu video analiz edilemedi: {e}")
        return
    bar.empty()
    live.empty()
    sonuc = {"df": df, "out": out, "video": path, "sure": time.perf_counter() - t0}
    if baslangiclar:
        sonuc["bas"] = baslangiclar
        sonuc["soru"] = soru_ozeti(df, baslangiclar, sorular)
        sonuc["soru"].to_csv(os.path.join(out, "soru_ozeti.csv"), index=False, float_format="%.1f",
                             encoding="utf-8-sig")
    st.session_state[anahtar] = sonuc


def sonuc_goster(res: dict):
    df, out = res["df"], res["out"]
    with open(os.path.join(out, "ozet.txt"), encoding="utf-8") as f:
        ozet = f.read()
    st.header(os.path.splitext(os.path.basename(res["video"]))[0].replace("_", " ").capitalize(), anchor=False)
    st.caption(f"Süre {fmt_t(df.t.iloc[-1])}, {len(df)} kare incelendi, analiz {res['sure']:.0f} saniye sürdü.")

    sol, sag = st.columns([1.55, 1], gap="large")
    with sol:
        vp = os.path.join(out, "isaretli_video.mp4")
        st.video(vp if os.path.exists(vp) else res["video"])
        st.caption("Sistemin gördükleri: yeşil kutu Haar yüz (sorun varsa turuncu), mavi kutu Haar göz, sarı çizgi ve "
                   "pembe halka MediaPipe göz ve iris, mor noktalar YOLO-pose.")
    with sag:
        st.html(ui.gostergeler(df))

    st.subheader("Prova şeridi", anchor=False)
    st.html(ui.prova_seridi(df, res.get("bas", ())))
    if "bas" in res:
        st.caption("Dikey çizgiler yeni sorunun başladığı anlardır.")

    if "soru" in res and len(res["soru"]):
        st.subheader("Soru soru", anchor=False)
        yorum = soru_yorumu(res["soru"])
        if yorum:
            st.write(yorum)
        yuzde = {k: st.column_config.ProgressColumn(k, min_value=0, max_value=100, format="%.0f%%")
                 for k in ("Kameraya bakma", "Gülümseme", "Gergin ifade", "Görüntü sorunu")}
        st.dataframe(res["soru"], hide_index=True, width="stretch", column_config=yuzde)

    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Bir sonraki provada", anchor=False)
        m = ui.oneriler(ozet)
        if m:
            st.html(ui.oneri_listesi(m))
        else:
            st.write("Belirgin bir sorun görünmüyor. Böyle devam et.")
    with b:
        st.subheader("Ayrıntılı özet", anchor=False)
        with st.container(height=360, border=False):
            st.markdown(ui.ozet_markdown(ozet))

    st.subheader("Ölçümler", anchor=False)
    t1, t2, t3, t4 = st.tabs(["Grafikler", "Örnek kareler", "Görüntü iyileştirme", "Tablo"])

    def resim(name, caption):
        p = os.path.join(out, name)
        if os.path.exists(p):
            st.image(p, caption=caption, width="stretch")
        else:
            st.write("Bu videoda örnek yok.")

    with t1:
        resim("zaman_cizelgesi.png", "Işık, netlik ve baş açısı ölçümleri; altta uyarı aralıkları")
    with t2:
        resim("ornek_kareler.png", "Her sorun türü için en belirgin kare")
    with t3:
        resim("hist_esitleme.png", "En karanlık kare: histogram eşitleme öncesi ve sonrası")
        resim("iyilestirme.png", "Karanlık ve bulanık kare: gama, CLAHE, keskinleştirme")
    with t4:
        st.dataframe(df.drop(columns=["face", "eyes"], errors="ignore"), height=380)
        with open(os.path.join(out, "kalite.csv"), "rb") as f:
            st.download_button("Tabloyu indir (CSV)", f.read(), "kalite.csv", "text/csv")
        st.download_button("Özeti indir (TXT)", ozet, "ozet.txt")


# --- Sayfalar ----------------------------------------------------------------------

def sayfa_analiz():
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Videonu yükle", anchor=False)
        up = st.file_uploader("Telefon ya da bilgisayar kamerasıyla çektiğin prova", type=list(VIDEO_EXT))
    with b:
        st.subheader("ya da kayıtlı bir video seç", anchor=False)
        vids = local_videos()
        vars_ = next((i for i, p in enumerate(vids) if "gulumsuyor" in p), 0)
        sec = st.selectbox("videolar klasörü", vids, vars_ if vids else None, disabled=up is not None,
                           format_func=lambda p: os.path.relpath(p, VIDEO_DIR), placeholder="Klasörde video yok")
    ayar = ayarlar("a_")
    if st.button("Analizi başlat", type="primary", disabled=up is None and sec is None):
        st.session_state.pop("analiz", None)
        analiz_et(save_upload(up) if up is not None else sec, ayar, "analiz")
    if "analiz" in st.session_state:
        st.divider()
        sonuc_goster(st.session_state["analiz"])


@st.fragment(run_every=0.3)
def prova_ekrani():
    """Kamera görüntüsü ve soru; kamera ayrı iş parçacığında okunur, burada yalnız gösterilir."""
    p: ProvaKaydi = st.session_state["prova"]
    if p.asama == "bitti":
        st.rerun()
    sol, sag = st.columns([1.55, 1], gap="large")
    with sol:
        if p.kare is not None:
            st.image(p.kare[:, ::-1, ::-1], width="stretch")          # ayna görüntüsü
        else:
            st.write("Kamera açılıyor…")
    with sag:
        if p.asama == "kontrol":
            st.subheader("Kamera kontrolü", anchor=False)
            if p.kare is not None:
                for u in p.uyarilar:
                    st.warning(u)
                if not p.uyarilar:
                    st.success("Işık, netlik ve kadraj iyi görünüyor.")
            st.write("Hazır olunca başla. Yanıtlarken ekrandaki soruya değil, kameranın merceğine bak.")
            st.button("Kaydı başlat", type="primary", on_click=p.basla, disabled=p.kare is None)
            st.button("Vazgeç", on_click=p.bitir)
        elif p.asama == "kayit":
            st.html(ui.soru_karti(p.soru_no + 1, len(p.sorular), p.sorular[p.soru_no], p.kalan, p.soru_suresi))
            son = p.soru_no + 1 == len(p.sorular)
            st.button("Provayı bitir" if son else "Sonraki soru", type="primary", on_click=p.sonraki)
            if not son:
                st.button("Kaydı burada bitir", on_click=p.bitir)


def sayfa_prova():
    p: ProvaKaydi | None = st.session_state.get("prova")
    if p is not None and p.asama != "bitti":
        prova_ekrani()
        return
    if p is not None:
        ayar = st.session_state["prova_ayar"]
        del st.session_state["prova"]
        if p.hata:
            st.error(p.hata)
        if p.baslangiclar and os.path.exists(p.yol):
            analiz_et(p.yol, ayar, "prova_sonuc", p.sorular, p.baslangiclar)

    a, b = st.columns([1.2, 1], gap="large")
    with a:
        st.subheader("Sorular", anchor=False)
        metin = st.text_area("Her satıra bir soru", "\n".join(SORULAR), height=190)
    with b:
        st.subheader("Kayıt", anchor=False)
        sure = st.slider("Soru başına süre (saniye)", 15, 120, 45, 5)
        kamera = st.number_input("Kamera numarası", 0, 5, 0, help="Birden çok kamera varsa 1 ya da 2'yi dene.")
        st.write("Kayıt yalnız görüntüdür, ses alınmaz. Video `videolar/prova` klasöründe kalır.")
    sorular = [s.strip() for s in metin.splitlines() if s.strip()]
    ayar = ayarlar("p_")
    if st.button("Kamerayı aç", type="primary", disabled=not sorular):
        st.session_state.pop("prova_sonuc", None)
        st.session_state["prova_ayar"] = ayar
        yol = os.path.join(VIDEO_DIR, "prova", f"prova_{datetime.now():%Y%m%d_%H%M%S}.mp4")
        # PROVA_KAYNAK: kamera yerine video dosyasıyla deneme (geliştirme için)
        st.session_state["prova"] = ProvaKaydi(yol, sorular, sure, os.environ.get("PROVA_KAYNAK") or int(kamera))
        st.rerun()
    if "prova_sonuc" in st.session_state:
        st.divider()
        sonuc_goster(st.session_state["prova_sonuc"])


def sayfa_nasil():
    st.subheader("Bir karenin yolculuğu", anchor=False)
    st.markdown("""
Videodan saniyede birkaç kare alınır ve her kare şu sırayla incelenir:

1. **Görüntü kalitesi.** Haar Cascade yüzü bulur. Yüzün histogramı ışığı, Laplace varyansı netliği, yüzün yeri ve
   boyu kadrajı verir. Otsu eşikleme ve morfoloji arkadaki pencereyi, Lab renk uzayı sarı ışığı yakalar.
2. **İyileştirme.** Karanlık kareye CLAHE ve gama, bulanık kareye Gauss filtresi ve keskinleştirme uygulanır.
   Ölçüm orijinal karede kalır; iyileştirilen kare yalnız modellere gider.
3. **Göz teması.** MediaPipe'ın iris noktaları ile baş açısı birleştirilir. Tahmini bakış kameraya 12 dereceden
   yakınsa "kameraya bakıyor" sayılır.
4. **Yüz ifadesi.** FER-2013 ile eğitilen CNN yedi ifadeyi tanır; rapora gülümseme, nötr ve gergin olarak geçer.
5. **Duruş.** YOLO-pose omuz eğimini ve kadrajdaki kişi sayısını verir.
""")
    st.subheader("Neyi söylemez", anchor=False)
    st.markdown("""
Bu araç senin içindir; bir işverenin adayı puanlaması için değildir. Ne hissettiğini tahmin etmez, yalnız görüneni
bildirir. Ölçümler hata yapabilir: bakış açısında ortalama hata 7–8 derecedir, bu yüzden ekranın kameraya yakın bir
yerine bakmakla kameraya bakmayı her zaman ayıramaz.
""")


st.set_page_config(page_title="Mülakat Prova Koçu", page_icon=":material/videocam:", layout="wide")
sayfa = st.navigation([st.Page(sayfa_analiz, title="Video analizi", url_path="analiz", default=True),
                       st.Page(sayfa_prova, title="Prova modu", url_path="prova"),
                       st.Page(sayfa_nasil, title="Nasıl çalışır", url_path="nasil")], position="top")
st.html(ui.CSS)
st.html(ui.ust_baslik())
sayfa.run()
