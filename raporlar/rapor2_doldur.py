"""2. ara raporu (Şablon-2) doldurur.

Kullanım:
    python raporlar/rapor2_doldur.py sablonlar/Sablon-2_Haftalik_Ilerleme_Raporu.docx raporlar/Ara_Rapor_2_Hakan_Gursoy.docx
"""
import copy
import os
import sys

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

src, out = sys.argv[1], sys.argv[2]
d = docx.Document(src)
T = d.tables
AD = "241478013 – Hakan Gürsoy (bireysel proje)"
SOR = "Hakan Gürsoy"
KANIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "kanitlar")


def set_cell(cell, text, size=10, bold=False):
    paras = cell.paragraphs
    lines = text if isinstance(text, list) else [text]
    while len(paras) > len(lines) and len(paras) > 1:
        p = paras[-1]._element
        p.getparent().remove(p)
        paras = cell.paragraphs
    for i, line in enumerate(lines):
        if i < len(paras):
            p = paras[i]
            for r in list(p.runs):
                r._element.getparent().remove(r._element)
        else:
            p = cell.add_paragraph()
        r = p.add_run(line)
        r.italic = False
        r.bold = bold
        r.font.size = Pt(size)


def grow(table, n_rows, numbered=True):
    """Tabloya, başlık hariç n_rows satır olacak kadar şablon satırı ekler."""
    while len(table.rows) - 1 < n_rows:
        table._tbl.append(copy.deepcopy(table.rows[-1]._tr))
        if numbered:
            table.rows[-1].cells[0].paragraphs[0].runs[0].text = str(len(table.rows) - 1)


def set_status(cell, st):
    for k, p in enumerate(cell.paragraphs):
        label = p.text.replace("☐", "").replace("☒", "").strip()
        for r in list(p.runs):
            r._element.getparent().remove(r._element)
        sel = (k == st)
        box = p.add_run("☒" if sel else "☐")
        box.font.name = "Segoe UI Symbol"
        rpr = box._element.get_or_add_rPr()
        rpr.rFonts.set(docx.oxml.ns.qn("w:eastAsia"), "Segoe UI Symbol")
        rpr.rFonts.set(docx.oxml.ns.qn("w:cs"), "Segoe UI Symbol")
        box.font.size = Pt(10)
        box.bold = sel
        txt = p.add_run(" " + label)
        txt.font.size = Pt(8.5)
        txt.bold = sel


# --- Genel Bilgiler
g = T[1]
set_cell(g.rows[0].cells[1], "YZM209 – Sayısal Görüntü İşleme")
set_cell(g.rows[1].cells[1], "Online İş Mülakatlarına Hazırlık için Görüntü İşleme ve Derin Öğrenme "
                             "Tabanlı Kişisel Prova Koçu")
set_cell(g.rows[2].cells[1], "2.–4. Hafta (2. ara rapor)")
set_cell(g.rows[3].cells[1], "07.12.2026 – 20.12.2026")
set_cell(g.rows[4].cells[1], AD)

# --- 1. Bu dönem yapılanlar  (durum: 0 Tamamlandı, 1 Devam ediyor, 2 Ertelendi)
work = [
    ("Dersle ilişkinin güçlendirilmesi: gama düzeltme ve kontrast germe, Gauss/medyan filtre, "
     "keskin olmayan maske ve 3x3 keskinleştirme çekirdeği, Sobel (Tenengrad), Otsu eşikleme + "
     "morfolojik açma/kapama, YCrCb ten maskesi, Lab renk sapması, Haar göz tespiti eklendi; "
     "karanlık/bulanık karede analizden önce otomatik iyileştirme yapılıyor", "H2, H3", 0),
    ("Dersteki YOLO26 ile yüz + göz tespit modeli eğitildi (GENKI-4K, otomatik etiketleme, "
     "transfer öğrenme); Haar Cascade ile karşılaştırıldı. YOLO26-pose ile kişi sayısı, baş yönü, "
     "omuz eğimi", "H3", 0),
    ("Veri setlerinin indirilmesi ve hazırlanması: FER-2013 (%70/%15/%15: 25.121 / 5.383 / 5.383), "
     "MPIIFaceGaze, GENKI-4K, Columbia Gaze (56 kişi, 5.880 görüntü); saniye bazında etiketli "
     "48 test videosu (toplam 52,5 dk)", "H1", 0),
    ("İfade tanıma: kendi CNN, MobileNetV3, EfficientNet-B0, ResNet-50 ve YOLO26-cls yerel GPU'da "
     "(RTX 4060) eğitildi; karşılaştırma, karmaşıklık matrisi, Grad-CAM, düşük ışık deneyi, "
     "GENKI-4K gülümseme testi; model video analizine bağlandı", "H4", 0),
    ("Göz teması: MediaPipe bakış modeli MPIIFaceGaze ile kalibre edildi, Columbia Gaze'de "
     "doğruluk ölçüldü; klasik (Haar + Otsu) ve YOLO-pose yöntemleriyle karşılaştırıldı", "H3", 1),
    ("Görüntü kalitesi: kontrollü bozulma testi (karanlık, ters ışık, yan ışık, sarı ışık, bulanık, "
     "çok yakın, uzak, kenarda) ile eşik kalibrasyonu ve kişi bazında ayrık test", "H2", 1),
    ("Zaman çizelgeli prova raporu: göz teması, baş hareketi, duruş, yüz ifadesi ve görüntü kalitesi "
     "tek analizde; adaya yönelik Türkçe özet ve öneriler", "H5", 1),
]
t = T[2]
grow(t, len(work))
for i, (w, h, st) in enumerate(work, start=1):
    row = t.rows[i]
    set_cell(row.cells[1], w, size=9.5)
    set_cell(row.cells[2], h)
    set_cell(row.cells[3], SOR)
    set_status(row.cells[4], st)

aciklama = (
    "Bu dönemde hocamızın önerisi doğrultusunda projenin dersle ilişkisi artırıldı; öneri formundaki "
    "yöntemler korunarak ders konuları eklendi. Görüntü kalitesi modülüne gama, kontrast germe, "
    "keskinleştirme, Sobel, Otsu + morfoloji ve renk uzayları (YCrCb, Lab) katıldı; YOLO26 ile yüz-göz "
    "tespit modeli eğitilip Haar ile karşılaştırıldı. Başka kişilerden yüz videosu toplanmadı; yalnızca "
    "araştırma amaçlı yayımlanmış ve etiketleri araştırmacılardan gelen veri setleri kullanıldı "
    "(başvuru süreci gerektiren MIT Interview Dataset yerine Columbia Gaze). "
    "Sonuçlar (test verisi, eğitim/kalibrasyonda görülmeyen kişiler): "
    "H4 – FER-2013 test doğruluğu tüm modellerde ≥ %65 (en iyi EfficientNet-B0 %69,1; kendi CNN %66,8, "
    "CPU'da 1,9 ms/yüz). GENKI-4K'da gülümseme ayrımı %91,5–94,6 (hedef ≥ %80); video hattında "
    "kare bazında %96,6. Düşük ışık deneyinde karartılmış görüntülerde doğruluk %3–9 puan düştü; gama "
    "düzeltme kaybın çoğunu geri getirdi (ResNet-50: %60,3 → %67,9), histogram eşitleme ve CLAHE daha az "
    "etkili oldu. "
    "H3 – YOLO26 yüz-göz modeli test mAP50 0,995; göz bulma oranı Haar %74,2, YOLO %99,7. Bakış "
    "yönünde MediaPipe açı hatası 3,8° (yatay) / 5,0° (dikey). Columbia Gaze'de 'kameraya bakıyor / "
    "belirgin biçimde başka yere bakıyor (≥ 14°)' ayrımında dengeli doğruluk %81,8, MPIIFaceGaze'de "
    "(≤ 5° / ≥ 20°) %82,9; klasik Haar + Otsu ve YOLO-pose bu ince ayrımda %50 civarında kaldı. "
    "H2 – Kontrollü bozulma testinde eşikler 28 kişide seçilip diğer 28 kişide ölçüldü: ortalama uyum "
    "%85,7 (kadraj %91,0, netlik %91,4, ışık %74,5). Tam analiz hattı (kalite, göz teması, YOLO-pose, ifade) "
    "yalnız CPU'da 60 saniyelik 640x480 videoyu 9,8 saniyede işliyor (5 dk video için ≈ 50 sn; hedef < 3 dk)."
)
set_cell(T[3].rows[0].cells[0], aciklama, size=9.5)

kanit = T[4].rows[0].cells[0]
set_cell(kanit, [
    "Kod deposu: https://github.com/Hakan-grsy/mulakat-prova-kocu",
    "Commit'ler: d52eff1 (H3 MediaPipe modülü), c94d800 (ders yöntemleri), 351d0f3 (H4 eğitim araçları, "
    "YOLO-pose, YOLO yüz-göz), 759596f / 80d2c9c (H3 kalibrasyon), da619a0 (H3 Columbia değerlendirmesi), "
    "bacd981 (H2 bozulma testi ve kalibre eşikler), f491a84 (ifade modelinin video analizine bağlanması).",
    "Testler: test_quality 13/13, test_classic 11/11, test_gaze 10/10 geçti. Tüm sayısal sonuçlar "
    "depodaki araçlarla yeniden üretilebilir (tools/train_expression.py, eval_expression.py, eval_genki.py, "
    "eval_columbia.py, h2_benchmark.py, yolo_face.py).",
], size=9)
figs = [("h4_model_karsilastirma.png", "Şekil 1. İfade modellerinin FER-2013 test doğruluğu ve CPU süresi"),
        ("h4_gradcam.png", "Şekil 2. Grad-CAM: modellerin karar verirken baktığı yüz bölgeleri"),
        ("h2_bozulma_zaman_cizelgesi.png", "Şekil 3. Bozulma testi videosu (6–10 sn kenarda, 14–18 bulanık, "
         "22–26 karanlık, 30–34 yan ışık, 38–42 sarı ışık, 46–50 ters ışık, 54–58 çok yakın)"),
        ("h4_video_ifade_zaman_cizelgesi.png", "Şekil 4. Gülümseme bloklu test videosu (15–29 ve 45–59 sn): "
         "ifade, göz teması ve kalite bantları")]
grid = kanit.add_table(rows=2, cols=2)
for k, (f, cap) in enumerate(figs):
    c = grid.rows[k // 2].cells[k % 2]
    c.width = Cm(8.0)
    p = c.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    path = os.path.join(KANIT, f)
    if os.path.exists(path):
        p.add_run().add_picture(path, width=Cm(7.6))
    cp = c.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cp.add_run(cap)
    r.font.size = Pt(8)
    r.italic = True

# --- 2. Şimdiye Kadar Yapılanlar (H5 satırı eklenir)
t5 = T[5]
grow(t5, 5, numbered=False)
targets = [
    ("H1", "Veri ve altyapı: FER-2013 %70/%15/%15; etiketli test verisi (≥ 40 dk)", "%95",
     "FER-2013 bölündü; MPIIFaceGaze, GENKI-4K, Columbia Gaze hazır; saniye bazında etiketli 48 test "
     "videosu (52,5 dk) oluşturuldu."),
    ("H2", "Görüntü kalitesi: histogram, Laplace/Sobel, Haar; uyum ≥ %90", "%85",
     "Kadraj %91,0 ve netlik %91,4 ile hedefte; ışık %74,5 (yan ışık ve renk sapması) iyileştirilecek. "
     "Otomatik görüntü iyileştirme eklendi."),
    ("H3", "Göz teması ve baş hareketi (MediaPipe); doğruluk ≥ %85", "%80",
     "MediaPipe, klasik ve YOLO yöntemleri çalışıyor; dengeli doğruluk %81,8–82,9. Kişisel kalibrasyon "
     "adımı ve zamansal yumuşatma ile hedefe yaklaşılacak."),
    ("H4", "İfade tanıma: 3 CNN + karşılaştırma, Grad-CAM, düşük ışık; FER ≥ %65, gülümseme ≥ %80", "%95",
     "5 model eğitildi, iki ölçüt de sağlandı (FER %66,8–69,1; gülümseme %91,5–94,6); model video "
     "analizine bağlandı."),
    ("H5", "Zaman çizelgeli rapor, yerel Streamlit arayüzü, kullanıcı değerlendirmesi", "%35",
     "Zaman çizelgeli rapor ve öneriler hazır; CPU süresi ölçütü (5 dk video < 3 dk) test videosunda sağlanıyor. "
     "Arayüz ve kullanıcı değerlendirmesi kaldı."),
]
for i, (h, tanim, pct, ac) in enumerate(targets, start=1):
    row = t5.rows[i]
    set_cell(row.cells[0], h)
    set_cell(row.cells[1], tanim, size=9.5)
    set_cell(row.cells[2], pct)
    set_cell(row.cells[3], ac, size=9.5)

set_cell(T[6].rows[0].cells[1], "%75")
set_cell(T[7].rows[0].cells[0],
    "Kazanımlar: Bütün analiz modülleri (kalite, göz teması, duruş, ifade) tek bir video analiz hattında "
    "birleşti ve adaya zaman aralıklı, gözlenebilir davranışa dayalı geri bildirim veriyor. H1 ve H4 "
    "ölçütleri sağlandı; H2'de kadraj ve netlik hedefte. Ders yöntemleri (histogram, gama, filtreler, "
    "Laplace/Sobel, Otsu, morfoloji, renk uzayları, Haar, YOLO, CNN) projenin her aşamasında kullanılıyor "
    "ve derin öğrenme yöntemleriyle sayısal olarak karşılaştırılıyor. Durum: Planda; H3 ve H2'nin ışık "
    "kategorisinde ölçüt sınırına yakın sonuçlar var, H5 arayüzü final dönemine kaldı.", size=9.5)

# --- 3. Gelecek dönem planı
plan = [
    ("Streamlit arayüzü (yerelde çalışır, video cihazdan çıkmaz): video yükleme modu ve zaman "
     "çizelgeli rapor; ardından soru bazlı prova modu", "H5",
     "streamlit run app.py ile açılan arayüz; ekran görüntüleri"),
    ("Göz teması için prova öncesi 3 sn 'kameraya bak' kişisel kalibrasyonu ve ardışık karelerde "
     "yumuşatma; Columbia ve MPIIFaceGaze'de yeniden ölçüm", "H3",
     "Güncellenmiş h3_columbia.csv; hedef ≥ %85"),
    ("Işık ölçümünün iyileştirilmesi (yanak bölgelerine dayalı yan ışık, renk sapması) ve bozulma "
     "testinin tekrarı", "H2", "Güncellenmiş h2_test_uyum.csv; hedef ≥ %90"),
    ("Kullanıcı değerlendirmesi (3–5 kişi uygulamayı kendi bilgisayarında dener, faydalılık anketi); "
     "720p gerçek kayıtta CPU süresi ölçümü; final raporu", "H5",
     "Anket sonuçları (hedef ortalama ≥ 4/5), süre tablosu, final raporu"),
]
t8 = T[8]
grow(t8, len(plan))
for i, (w, h, o) in enumerate(plan, start=1):
    row = t8.rows[i]
    set_cell(row.cells[1], w, size=9.5)
    set_cell(row.cells[2], h)
    set_cell(row.cells[3], SOR)
    set_cell(row.cells[4], o, size=9.5)

# --- 4. Sorunlar
set_cell(T[9].rows[0].cells[0], [
    "1) Göz teması: MediaPipe'ın bakış açısı hatası ortalama 7,6°; Columbia Gaze'de hedefler 5° aralıklı "
    "olduğundan 'tam kameraya' ile '5° yana' bakış ayırt edilemiyor (sıkı tanımda dengeli doğruluk %71). "
    "Prova koçu için anlamlı olan 'kameraya bakıyor / belirgin biçimde başka yere bakıyor' ayrımı raporlandı; "
    "kişisel kalibrasyonla iyileştirilecek.",
    "2) Görüntü kalitesi: test görüntülerindeki baş sabitleyici (çene desteği) Haar yüz tespitini zorluyor; "
    "ışık kategorisinde yan ışık ve sarı ışık yakalama oranı düşük (%72 ve %53). Ölçüm, ten maskesi ve "
    "aydınlık piksellerle iyileştirildi; çalışma sürüyor.",
    "Destek ihtiyacı: Yok.",
], size=9.5)

d.save(out)
print("Kaydedildi:", out)
