"""Rapor ve README için sistem akış diyagramı -> docs/kanitlar/akis_diyagrami.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KLASIK, DERIN, NOTR = "#DCEBE5", "#FBEBCB", "#EEF1F0"
fig, ax = plt.subplots(figsize=(11, 6.7))
ax.set_xlim(0, 110)
ax.set_ylim(0, 67)
ax.axis("off")


def kutu(x, y, w, h, baslik, alt="", renk=NOTR):
    ax.add_patch(Rectangle((x, y), w, h, fc=renk, ec="#17302B", lw=1.1))
    ax.text(x + w / 2, y + h - 2.6, baslik, ha="center", va="center", fontsize=10.5, weight="bold", color="#17302B")
    if alt:
        ax.text(x + w / 2, y + (h - 4.2) / 2, alt, ha="center", va="center", fontsize=8.8, color="#17302B", linespacing=1.45)


def ok(a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#17302B", shrinkA=0, shrinkB=0))


kutu(2, 53, 24, 12, "Girdi", "Yüklenen video ya da\nprova modu kaydı\n(saniyede 1–5 kare)")
kutu(33, 50, 44, 15, "1. Görüntü kalitesi", "Haar yüz (yoksa MediaPipe) · histogram: ışık\nLaplace varyansı: netlik · yüz yeri ve boyu: kadraj\nOtsu + morfoloji: pencere · Lab: renk sapması", KLASIK)
kutu(84, 50, 24, 15, "2. İyileştirme", "Karanlık: CLAHE + gama\nBulanık: Gauss +\nkeskinleştirme maskesi", KLASIK)
ok((26, 59), (33, 59)); ok((77, 59), (84, 59))
xs = [2, 29.5, 57, 84.5]
icerik = [("3a. Klasik göz", "Haar göz tespiti\nOtsu ile göz bebeği\n(karşılaştırma için)", KLASIK),
          ("3b. Göz teması", "MediaPipe iris + baş açısı\ndoğrusal bakış modeli\nkameraya uzaklık ≤ 12°", DERIN),
          ("3c. Yüz ifadesi", "CNN (FER-2013), 7 sınıf\n→ gülümseme / nötr / gergin\nMediaPipe ile kontrol", DERIN),
          ("3d. Duruş", "YOLO26-pose\nkişi sayısı, omuz eğimi", DERIN)]
ax.plot([96, 96], [50, 44], color="#17302B", lw=1.2)
ax.plot([xs[0] + 11.75, 96.25], [44, 44], color="#17302B", lw=1.2)
ax.text(49, 45.3, "iyileştirilmiş kare", fontsize=8.8, ha="center", style="italic", color="#17302B")
for x, (b, a, r) in zip(xs, icerik):
    kutu(x, 25, 23.5, 14.5, b, a, r)
    ok((x + 11.75, 44), (x + 11.75, 39.5))
    ax.plot([x + 11.75] * 2, [25, 20.5], color="#17302B", lw=1.2)
ax.plot([xs[0] + 11.75, xs[3] + 11.75], [20.5, 20.5], color="#17302B", lw=1.2)
ok((55, 20.5), (55, 16.5))
kutu(17, 3, 76, 13.5, "4. Zaman çizelgesi ve rapor", "Kare kararları zaman aralıklarına birleştirilir (kalite ölçümleri orijinal kareden gelir)\nGöstergeler · prova şeridi · soru bazlı özet · öneriler · işaretli video")
for x, r, t in ((62, KLASIK, "Klasik görüntü işleme"), (84, DERIN, "Derin öğrenme")):
    ax.add_patch(Rectangle((x, 0), 2.2, 1.6, fc=r, ec="#17302B", lw=.8))
    ax.text(x + 3, .8, t, fontsize=8.8, va="center", color="#17302B")
fig.tight_layout(pad=.3)
fig.savefig(os.path.join(ROOT, "docs", "kanitlar", "akis_diyagrami.png"), dpi=170)
