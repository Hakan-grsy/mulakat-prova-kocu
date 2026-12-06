import copy, sys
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
    ("Veri hazırlama araçlarının yazılması (FER-2013 %70/%15/%15 bölme, kare çıkarma, etiketleme aracı) ve veri seti erişim taleplerinin gönderilmesi", "H1", 2),
]
t = T[2]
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
    "Kodlama çalışmaları bir sonraki haftaya ertelendi."
)
set_cell(T[3].rows[0].cells[0], aciklama)

set_cell(T[4].rows[0].cells[0], [
    "Ek 1: Onaylanan Proje Öneri Formu (Proje_Oneri_Formu_Mulakat_Kocu_YZM209_Hakan_Gursoy.pdf).",
    "Bu hafta kod yazılmadığı için kod deposu bağlantısı ve commit kimliği bulunmamaktadır. Gelecek haftaki raporda GitHub deposu bağlantısı, "
    "commit kimlikleri ve ilk analiz çıktıları (kalite zaman çizelgesi grafiği, örnek kareler) eklenecektir.",
])

# --- 2. Şimdiye Kadar Yapılanlar (H5 satırı eklenir)
t5 = T[5]
new_row = copy.deepcopy(t5.rows[4]._tr)
t5._tbl.append(new_row)
targets = [
    ("H1", "Veri ve altyapı: FER-2013 %70/%15/%15 bölünmesi; etiketli test videoları", "%15",
     "Veri planı ve kullanılacak veri setleri belirlendi. İndirme, bölme ve etiketleme araçları henüz yapılmadı."),
    ("H2", "Görüntü kalitesi modülü: histogramla ışık, Laplace varyansıyla netlik, Haar Cascade ile kadraj", "%5",
     "Yöntem ve ölçütler belirlendi (uyarıların elle etiketlerle uyumu ≥ %90). Kodlamaya gelecek hafta başlanacak."),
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

set_cell(T[6].rows[0].cells[1], "%5")
set_cell(T[7].rows[0].cells[0],
    "Kazanımlar: Proje kapsamı, hedefler ve başarı ölçütleri netleşti; etik ve yasal çerçeve belirlendi; "
    "her hedef için kullanılacak doğrulama verisi seçildi. "
    "Durum: Plan hafif gerisinde. H1'in hafta 0–1'de tamamlanması planlanmıştı, ancak veri planının "
    "kesinleştirilmesi zaman aldı ve kodlama başlamadı. Gelecek hafta H1 araçları ile H2 modülü birlikte yürütülerek aradaki fark kapatılacak."
)

# --- 3. Gelecek Hafta Planı
plan = [
    ("FER-2013'ün indirilip seed sabit, sınıf dengeli %70/%15/%15 bölünmesi (prepare_fer2013.py)", "H1",
     "data/fer2013_split/{train,val,test} klasörleri ve sınıf dağılım tablosu"),
    ("MIT Interview Dataset talep formu, ChaLearn kaydı; MPIIFaceGaze ve GENKI-4K'nın indirilmesi; veri kaynakları belgesi", "H1",
     "Gönderilmiş talepler, indirilmiş veri setleri, docs/veri_kaynaklari.md (lisans ve atıflarla)"),
    ("Görüntü kalitesi modülü: histogramla ışık, Laplace varyansıyla netlik, Haar Cascade ile yüz/kadraj; video analiz komut satırı aracı", "H2",
     "src/quality.py, src/analyze_video.py; kalite.csv ve zaman çizelgesi grafiği"),
    ("8–10 kısa kendi prova videosunun çekilmesi (normal, karanlık, ters ışık, yakın, kenarda, bulanık); kare çıkarma ve etiketleme araçları; GitHub deposu", "H1, H2",
     "Etiketli kareler, ilk H2 uyum ölçümü, depo bağlantısı ve commit kimlikleri"),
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
