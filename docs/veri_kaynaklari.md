# Veri Kaynakları

Ölçümlerde yalnızca **araştırma amacıyla yayımlanmış, etiketli veri setleri** kullanılır. İzinsiz olarak internetten (ör. YouTube) video indirilmez;
yüz görüntüsü KVKK kapsamında hassas (biyometrik) veridir.
Veri setleri depoya eklenmez (`data/` klasörü `.gitignore` içindedir).

## Veri setleri

| Veri seti | İçerik | Projede kullanım | Hedef | Lisans / erişim |
|---|---|---|---|---|
| **FER-2013** | 35.887 adet 48×48 gri tonlu yüz, 7 ifade sınıfı | İfade modellerinin eğitimi; %70/%15/%15 bölme (`tools/prepare_fer2013.py`). Testte, eğitimde kopyası olan görüntüler ayrıca çıkarılır (`tools/kopyasiz_test.py`) | H1, H4 | Kaggle (araştırma amaçlı) |
| **Columbia Gaze** | 56 kişi, 5.880 fotoğraf; 5 baş pozu, 21 bakış hedefi | Kameraya bakma doğruluğu (`tools/eval_columbia.py`); bozulma testinin temel kareleri (`tools/h2_benchmark.py`) | H1, H2, H3 | Araştırma amaçlı, formla |
| **MPIIFaceGaze** | 15 kişi, dizüstü webcam görüntüleri, gerçek bakış yönü etiketli | Bakış modelinin kalibrasyonu (`tools/eval_mpiifacegaze.py`) | H3 | CC BY-NC-SA 4.0 |
| **GENKI-4K** | 4.000 yüz fotoğrafı, gülümsüyor / gülümsemiyor | Gülümseme testi (`tools/eval_genki.py`), YOLO yüz-göz eğitimi (`tools/yolo_face.py`), iyileştirme deneyi (`tools/ablasyon_hat.py`) | H3, H4 | UCSD MPLab, araştırma amaçlı |
| **Pexels stok videoları** | 4 mülakat sahnesi (5438944, 5438885, 4428754, 7792540) | Yalnız arayüz denemesi; doğruluk ölçülmez | H5 | Pexels lisansı |

## Etik ilkeler
- Araç **adayın kendisi** içindir; işverenin adayı değerlendirmesi için değildir
  (işyerinde duygu tanıma AB Yapay Zekâ Yasası Madde 5(1)(f) ile yasaktır).
- Raporlarda iç duygu ("kaygılısın") değil, gözlenebilir davranış kullanılır
  (kameraya bakma yüzdesi, gülümseme oranı, ifadede gerginlik).
- Videolar kullanıcının cihazından çıkmadan işlenir.
- Veri setlerinin kişilik veya işe alım etiketleri kullanılmaz.

## Atıflar
- Goodfellow, I. J. vd. (2013). *Challenges in Representation Learning: A Report on Three Machine Learning Contests.* ICONIP 2013. (FER-2013)
- Smith, B. A., Yin, Q., Feiner, S. K., Nayar, S. K. (2013). *Gaze Locking: Passive Eye Contact Detection for Human-Object Interaction.* UIST '13. (Columbia Gaze)
- Zhang, X., Sugano, Y., Fritz, M., Bulling, A. (2017). *It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation.* CVPR Workshops. (MPIIFaceGaze)
- Whitehill, J. vd. (2009). *Toward Practical Smile Detection.* IEEE TPAMI, 31(11). (GENKI-4K)
