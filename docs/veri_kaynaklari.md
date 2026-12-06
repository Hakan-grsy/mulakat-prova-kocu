# Veri Kaynakları

Projede yalnızca **araştırma amacıyla yayımlanmış, etiketli veri setleri** ve öğrencinin
**kendi kayıtları** kullanılır. İzinsiz olarak internetten (ör. YouTube) video indirilmez;
yüz görüntüsü KVKK kapsamında hassas (biyometrik) veridir.
Veri setleri depoya eklenmez (`data/` klasörü `.gitignore` içindedir).

## Veri setleri

| Veri seti | İçerik | Projede kullanım | Hedef | Lisans / erişim | Durum |
|---|---|---|---|---|---|
| **FER-2013** | 35.887 adet 48×48 gri tonlu yüz, 7 ifade sınıfı | CNN eğitimi; %70/%15/%15 bölme (`tools/prepare_fer2013.py`) | H1, H4 | Kaggle (araştırma amaçlı) | İndirilecek |
| **MIT Interview Dataset** | 69 MIT öğrencisi, 138 prova iş mülakatı videosu (ort. 4,7 dk); insan değerlendiricilerin göz teması, gülümseme vb. puanları | Ana test seti: sistemin "kameraya bakma %" ve "gülümseme oranı" çıktıları insan puanlarıyla korele edilir (Pearson / Spearman) | H3, H4, H5 | Talep formu ve kullanım şartları (roc-hci.com) | Talep edilecek |
| **ChaLearn First Impressions v2** | 3.000+ YouTube videosundan 10.000 klip (~15 sn), kameraya dönük konuşan kişiler | H2 eşik kalibrasyonu, H3 testleri (`tools/sample_chalearn.py` ile 50 klip). Kişilik / "mülakata çağrılır" etiketleri **kullanılmaz** | H2, H3 | Kayıt (chalearnlap.cvc.uab.cat) | Kayıt olunacak |
| **MPIIFaceGaze** | 15 kişi, dizüstü webcam görüntüleri, gerçek bakış yönü etiketli | H3 bakış doğruluğu (elle etiketleme gerektirmez) | H3 | CC BY-NC-SA 4.0, açık | İndirilecek |
| **GENKI-4K** | 4.000 gerçek ortam yüz fotoğrafı, gülümsüyor / gülümsemiyor | H4 gülümseme / nötr testi | H4 | UCSD MPLab, açık | İndirilecek |
| **AM-FED** (yedek) | 242 webcam videosu, kare kare gülümseme etiketli | H4 video üzerinde gülümseme / nötr testi | H4 | Affectiva EULA | Bağlantı kontrol edilecek |
| **DAiSEE** (opsiyonel) | 112 kişi, 9.068 adet 10 sn webcam videosu | H2 kalibrasyonu için ek webcam görüntüsü. Duygu / ilgi etiketleri kullanılmaz | H2 | Kısa form | Opsiyonel |
| **Kendi videolarım** | 8–10 kısa prova: normal, karanlık oda, pencereye karşı, çok yakın, uzak, kenarda, bulanık, yan ışık | H2 uyarılarının elle etiketlerle uyumu (≥ %90); final demosu | H1, H2, H5 | Kendim çekiyorum (`tools/record_video.py`) | Çekilecek |

## Etik ilkeler
- Araç **adayın kendisi** içindir; işverenin adayı değerlendirmesi için değildir
  (işyerinde duygu tanıma AB Yapay Zekâ Yasası Madde 5(1)(f) ile yasaktır).
- Raporlarda iç duygu ("kaygılısın") değil, gözlenebilir davranış kullanılır
  (kameraya bakma yüzdesi, gülümseme oranı, ifadede gerginlik).
- Videolar kullanıcının cihazından çıkmadan işlenir.
- Veri setlerinin kişilik veya işe alım etiketleri kullanılmaz.

## Atıflar
- Goodfellow, I. J. vd. (2013). *Challenges in Representation Learning: A Report on Three Machine Learning Contests.* ICONIP 2013. (FER-2013)
- Naim, I., Tanveer, M. I., Gildea, D., Hoque, M. E. (2018). *Automated Analysis and Prediction of Job Interview Performance.* IEEE Transactions on Affective Computing, 9(2), 191–204. (MIT Interview Dataset)
- Ponce-López, V. vd. (2016). *ChaLearn LAP 2016: First Round Challenge on First Impressions – Dataset and Results.* ECCV Workshops. (ChaLearn First Impressions)
- Escalante, H. J. vd. (2017). *Design of an Explainable Machine Learning Challenge for Video Interviews.* IJCNN 2017. (First Impressions v2)
- Zhang, X., Sugano, Y., Fritz, M., Bulling, A. (2017). *It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation.* CVPR Workshops. (MPIIFaceGaze)
- Whitehill, J. vd. (2009). *Toward Practical Smile Detection.* IEEE TPAMI, 31(11). (GENKI-4K)
- McDuff, D. vd. (2013). *Affectiva-MIT Facial Expression Dataset (AM-FED): Naturalistic and Spontaneous Facial Expressions Collected In-the-Wild.* CVPR Workshops. (AM-FED)
- Gupta, A. vd. (2016). *DAiSEE: Towards User Engagement Recognition in the Wild.* arXiv:1609.01885. (DAiSEE)
