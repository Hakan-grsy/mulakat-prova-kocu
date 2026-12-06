import copy, os, sys
import docx
from docx.shared import Pt

src, out = sys.argv[1], sys.argv[2]
d = docx.Document(src)
T = d.tables
AD = "241478013 – Hakan Gürsoy (bireysel proje)"
SOR = "Hakan Gürsoy"


def set_cell(cell, text, size=10, bold=False):
    paras = cell.paragraphs
    lines = text if isinstance(text, list) else [text]
    # remove extra paragraphs beyond needed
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


# --- Genel Bilgiler
g = T[1]
set_cell(g.rows[0].cells[1], "YZM209 – Sayısal Görüntü İşleme")
set_cell(g.rows[1].cells[1], "Online İş Mülakatlarına Hazırlık için Görüntü İşleme ve Derin Öğrenme Tabanlı Kişisel Prova Koçu")
set_cell(g.rows[2].cells[1], "1. Hafta")
set_cell(g.rows[3].cells[1], "23.11.2026 – 06.12.2026")
set_cell(g.rows[4].cells[1], AD)

# --- 1. Bu Hafta Yapılanlar
work = [
    ("Proje öneri formunun hazırlanması ve onaylanması; H1–H5 hedeflerinin, başarı ölçütlerinin ve haftalık takvimin belirlenmesi", "H1–H5", 0),
    ("Etik ve yasal çerçevenin belirlenmesi: aracın işveren için değil adayın kendisi için konumlandırılması (AB Yapay Zekâ Yasası Md. 5(1)(f)), iç duygu yerine gözlenebilir davranış raporlama, videoların yerelde işlenmesi", "H1, H5", 0),
    ("Veri kaynaklarının araştırılması ve kullanılacak etiketli veri setlerinin belirlenmesi (MIT Interview, ChaLearn First Impressions v2, MPIIFaceGaze, GENKI-4K, AM-FED, FER-2013)", "H1", 0),
    ("Veri hazırlama araçlarının yazılması: FER-2013 %70/%15/%15 sınıf oranlı bölme, videodan saniyede 1 kare çıkarma, klavyeyle etiketleme, webcam kayıt aracı", "H1", 0),
    ("Görüntü kalitesi modülü ve video analizi: histogramla ışık, Laplace varyansıyla netlik, Haar Cascade ile yüz/kadraj, histogram eşitleme; yapay videoyla test edildi, gerçek videolarla kalibrasyon kaldı", "H2", 1),
    ("Veri seti erişim talepleri (MIT Interview, ChaLearn) ve veri setlerinin indirilmesi", "H1", 2),
]
t = T[2]
while len(t.rows) - 1 < len(work):
    new = copy.deepcopy(t.rows[-1]._tr)
    t._tbl.append(new)
    t.rows[-1].cells[0].paragraphs[0].runs[0].text = str(len(t.rows) - 1)
for i, (w, h, st) in enumerate(work, start=1):
    row = t.rows[i]
    set_cell(row.cells[1], w)
    set_cell(row.cells[2], h)
    set_cell(row.cells[3], SOR)
    for k, p in enumerate(row.cells[4].paragraphs):
        label = p.text.replace("☐", "").strip()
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

aciklama = (
    "Bu hafta projenin planlama ve veri tasarımı aşaması tamamlandı. Proje öneri formu hazırlanıp onaylandı; "
    "sistemin adayın kendi prova videosunu analiz ederek göz teması, yüz ifadesi, baş hareketi, ışık, netlik ve kadraj "
    "hakkında zamana bağlı geri bildirim vermesi hedeflendi. Ders konularıyla eşleşme belirlendi: histogram ve histogram "
    "eşitleme (ışık analizi), Laplace varyansı (netlik), Haar Cascade (yüz tespiti ve kadraj), MediaPipe yüz ve iris noktaları "
    "(göz teması, baş pozu), CNN ile transfer öğrenme ve Grad-CAM (ifade tanıma). "
    "Kullanılacak veri setleri araştırıldı ve her hedef için doğrulama verisi seçildi: ifade tanıma için FER-2013, bakış doğruluğu "
    "için MPIIFaceGaze, gülümseme testi için GENKI-4K / AM-FED, sistem çıktılarının insan puanlarıyla karşılaştırılması için "
    "MIT Interview Dataset (138 prova mülakatı). Yalnızca araştırma amaçlı yayımlanmış veri setleri kullanılacak. "
    "Kodlama tarafında Python ve OpenCV ile H2 görüntü kalitesi modülü yazıldı: yüz Haar Cascade ile bulunuyor; yüz bölgesinin "
    "histogramından karanlık, aşırı parlak, arkadan ışık ve tek taraflı ışık; Laplace varyansından bulanıklık; yüz boyu ve konumundan "
    "kadraj uyarıları üretiliyor. Video saniyede bir kare örneklenerek analiz ediliyor ve zaman aralıklı Türkçe özet çıkarılıyor. "
    "Modül, yapay görüntü ve videolarla 13 birim testinden geçti; eşiklerin gerçek webcam videolarıyla kalibrasyonu gelecek haftaya kaldı."
)
set_cell(T[3].rows[0].cells[0], aciklama)

kanit = T[4].rows[0].cells[0]
set_cell(kanit, [
    "Kod deposu: https://github.com/Hakan-grsy/mulakat-prova-kocu",
    "Commit'ler: 7254e31 (proje altyapısı, veri kaynakları belgesi), a8379b5 (H2 görüntü kalitesi modülü ve testler), "
    "7ce8397 (H1 veri hazırlama, kayıt ve etiketleme araçları).",
    "Testler: tests/test_quality.py – 13/13 test geçti. Ek: Onaylanan Proje Öneri Formu.",
    "Şekil 1. Yapay test videosunun zaman çizelgesi (0–6 sn normal, 6–12 sn karanlık, 12–20 sn bulanık): "
    "karanlık ve bulanık bölümler doğru zaman aralıklarında yakalandı.",
])
KANIT_IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "kanitlar", "yapay_test_zaman_cizelgesi.png")
if os.path.exists(KANIT_IMG):
    from docx.shared import Cm
    kanit.add_paragraph().add_run().add_picture(KANIT_IMG, width=Cm(15))

# --- 2. Şimdiye Kadar Yapılanlar (H5 satırı eklenir)
t5 = T[5]
new_row = copy.deepcopy(t5.rows[4]._tr)
t5._tbl.append(new_row)
targets = [
    ("H1", "Veri ve altyapı: FER-2013 %70/%15/%15 bölünmesi; etiketli test videoları", "%30",
     "Veri planı belirlendi; bölme, kare çıkarma, etiketleme ve kayıt araçları yazıldı. Veri setleri henüz indirilmedi."),
    ("H2", "Görüntü kalitesi modülü: histogramla ışık, Laplace varyansıyla netlik, Haar Cascade ile kadraj", "%50",
     "Modül ve uyum ölçüm aracı yazıldı, yapay verilerle test edildi. Gerçek videolarla kalibrasyon ve ≥ %90 uyum ölçümü kaldı."),
    ("H3", "Göz teması ve baş hareketi modülü (MediaPipe)", "%0",
     "Hafta 2–3'te başlanacak. Doğrulama için MPIIFaceGaze seçildi."),
    ("H4", "İfade tanıma: ResNet-50, EfficientNet-B0, MobileNetV3 karşılaştırması, Grad-CAM, düşük ışık deneyi", "%0",
     "Hafta 2–4'te Google Colab üzerinde yapılacak. Gülümseme testi için GENKI-4K / AM-FED belirlendi."),
    ("H5", "Zaman çizelgeli prova raporu, yerel Streamlit arayüzü, kullanıcı değerlendirmesi", "%0",
     "Hafta 4–6'da yapılacak. Arayüz yalnızca yerelde çalışacak, internete deploy edilmeyecek."),
]
for i, (h, tanim, pct, ac) in enumerate(targets, start=1):
    row = t5.rows[i]
    set_cell(row.cells[0], h)
    set_cell(row.cells[1], tanim)
    set_cell(row.cells[2], pct)
    set_cell(row.cells[3], ac)

set_cell(T[6].rows[0].cells[1], "%15")
set_cell(T[7].rows[0].cells[0],
    "Kazanımlar: Proje kapsamı, hedefler ve başarı ölçütleri netleşti; etik ve yasal çerçeve belirlendi; "
    "her hedef için kullanılacak doğrulama verisi seçildi; kod deposu açıldı, H1 araçları ve H2 modülünün ilk sürümü tamamlandı. "
    "Durum: Büyük ölçüde planda. H1'in veri indirme kısmı gecikti, buna karşılık hafta 1–2'ye planlanan H2 modülüne erken başlandı. "
    "Gelecek hafta veri setleri indirilip H2 gerçek videolarla kalibre edilecek."
)

# --- 3. Gelecek Hafta Planı
plan = [
    ("FER-2013'ün indirilip seed sabit, sınıf oranlı %70/%15/%15 bölünmesi (prepare_fer2013.py)", "H1",
     "data/fer2013_split/{train,val,test} klasörleri ve sınıf dağılım tablosu"),
    ("MIT Interview Dataset talep formu, ChaLearn kaydı; MPIIFaceGaze ve GENKI-4K'nın indirilmesi", "H1",
     "Gönderilmiş talepler ve indirilmiş veri setleri"),
    ("8–10 kısa kendi prova videosunun çekilmesi (normal, karanlık, ters ışık, yakın, uzak, kenarda, bulanık), karelerin etiketlenmesi ve H2 eşiklerinin kalibrasyonu", "H1, H2",
     "Etiketli kareler; h2_uyum.csv ile uyum ölçümü (hedef ≥ %90); örnek analiz çıktıları"),
    ("Göz teması modülüne başlangıç: MediaPipe FaceLandmarker ile iris noktaları ve baş pozu", "H3",
     "Kare başına bakış yönü ve baş açısı çıktısı veren ilk sürüm"),
]
t8 = T[8]
for i, (w, h, o) in enumerate(plan, start=1):
    row = t8.rows[i]
    set_cell(row.cells[1], w)
    set_cell(row.cells[2], h)
    set_cell(row.cells[3], SOR)
    set_cell(row.cells[4], o)

# --- 4. Sorunlar
set_cell(T[9].rows[0].cells[0], "Yok")

d.save(out)
print("saved", out)
