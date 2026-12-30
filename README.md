# Mülakat Prova Koçu

**Online İş Mülakatlarına Hazırlık için Görüntü İşleme ve Derin Öğrenme Tabanlı Kişisel Prova Koçu**
YZM209 – Sayısal Görüntü İşleme · Samsun Üniversitesi · 2026-2027 Güz · Hakan Gürsoy (241478013)

Aday kendi prova mülakat videosunu kaydeder; sistem videoyu **kendi bilgisayarında** analiz edip
adaya zamana bağlı, somut geri bildirim verir: göz teması, yüz ifadesi, baş hareketi, ışık, netlik, kadraj.
Araç adayın kendisi içindir; işverenin adayı değerlendirmesi için değildir. Raporlarda iç duygu değil,
gözlenebilir davranış kullanılır.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

H3 için MediaPipe yüz noktası modeli `models/face_landmarker.task` olarak indirilmelidir
(Google MediaPipe: `face_landmarker/float16/1/face_landmarker.task`, ~3,7 MB). Model yoksa
analiz yalnızca H2 görüntü kalitesiyle çalışır.

## Arayüz (önerilen)

Windows'ta proje klasöründeki **`baslat.bat`** dosyasına çift tıklamak yeterli. Komut satırından:

```bash
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` açılır. Video yüklenir (ya da `videolar/` klasöründen seçilir),
**Analizi başlat** ile zaman çizelgeli rapor, öneriler, örnek kareler ve ham veri görüntülenir.
**Prova modu** sayfasında önce kamera kontrol edilir (ışık, netlik, kadraj), sonra sorular sırayla ekrana gelir;
kayıt yerelde tutulur ve rapor soru soru bölünür (`src/prova.py`).
Analiz sırasında **canlı takip** paneli her karede sistemin ne gördüğünü çizer (Haar yüz/göz kutuları,
Otsu göz bebeği, MediaPipe göz konturu ve iris, YOLO-pose noktaları, göz teması kararı, baş açısı, ifade);
işaretli video sonuç ekranında baştan izlenebilir (`src/overlay.py`).
Komut satırında: `python src/analyze_video.py --video ... --isaretli --fps 2`.
Arayüz yalnız bu bilgisayarda çalışır (`.streamlit/config.toml`: `address = "localhost"`, kullanım
istatistiği kapalı); video internete gönderilmez. Sonuçlar `sonuclar/arayuz/` altına kaydedilir.

## Komut satırı

```bash
# 1) Kendi prova videonu kaydet (canlı kalite uyarılı; r = kayıt başlat/durdur, q = çık)
python tools/record_video.py --name normal

# 2) Analiz: görüntü kalitesi (H2) + göz teması ve baş pozu (H3) + duruş (YOLO-pose)
#    + yüz ifadesi (H4) -> sonuclar/normal/   (--no-gaze, --no-yolo, --no-ifade, --ifade-model)
python src/analyze_video.py --video videolar/normal.mp4

# 3) Elle etiketleme için kare çıkar ve etiketle
python tools/extract_frames.py --video videolar/normal.mp4
python tools/label_frames.py --dir data/kareler/normal

# 4) Sistem çıktılarının elle etiketlerle uyumu
python tools/h2_agreement.py      # H2: kalite uyarıları (≥ %90)
python tools/h3_accuracy.py       # H3: kameraya bakma tespiti (≥ %85)

# H3 kalibrasyonu ve doğrulaması: MPIIFaceGaze (gerçek bakış etiketli) -> models/gaze_calib.json
python tools/eval_mpiifacegaze.py --root data/MPIIFaceGaze --save
# H3 doğruluğu: Columbia Gaze (56 kişi; 0001-0028 kalibrasyon, 0029-0056 test)
python tools/eval_columbia.py olc
python tools/eval_columbia.py degerlendir

# H2 kontrollü bozulma testi: Columbia karelerinden saniye bazında etiketli test videoları
python tools/h2_benchmark.py olustur
python tools/h2_benchmark.py olc
python tools/h2_benchmark.py kalibre        # -> models/quality_calib.json
python tools/h2_benchmark.py degerlendir

# FER-2013 bölme (H1): Kaggle'dan indirilen klasör data/fer2013/{train,test}/<sınıf>/
python tools/prepare_fer2013.py

# H4 ifade tanıma (yerel GPU): 4 PyTorch modeli + YOLO26-cls, sonra karşılaştırma
python tools/train_expression.py --model hepsi
python tools/train_yolo_cls.py
python tools/eval_expression.py      # düşük ışık deneyi, Grad-CAM, karşılaştırma grafiği
python tools/eval_genki.py           # GENKI-4K gülümseme / gülümsememe (≥ %80)

# Ablasyon ve veri sızıntısı denetimi
python tools/kopyasiz_test.py        # FER-2013 testinden eğitimdeki kopyalar çıkarılınca doğruluk
python tools/ablasyon_cnn.py --tohum 42   # 43, 44 ile tekrarla; sonra --ozet
python tools/ablasyon_hat.py         # iyileştirme ve yüz kesitinin etkisi (GENKI-4K)

# YOLO yüz + göz tespiti: otomatik etiketleme, eğitim, Haar ile karşılaştırma
python tools/yolo_face.py hazirla
python tools/yolo_face.py egit
python tools/yolo_face.py karsilastir

# Testler
python tests/test_quality.py
python tests/test_classic.py
python tests/test_gaze.py
python tests/test_prova.py
```

## Klasörler

| Yol | İçerik |
|---|---|
| `src/quality.py` | H2 – kare kalitesi: histogramla ışık, Laplace/Sobel ile netlik, Otsu + morfolojiyle arka plandaki parlak bölge, Lab ile renk sıcaklığı, Haar Cascade ile yüz/kadraj |
| `src/enhance.py` | Gama, kontrast germe, Gauss/medyan filtre, keskinleştirme maskesi, yüz anonimleştirme |
| `src/eyes_classic.py` | H3 klasik – Haar göz + Otsu/morfolojiyle göz bebeği |
| `src/gaze.py` | H3 – MediaPipe FaceLandmarker: göz bebeği oranları, göz kırpma, baş pozu (yaw/pitch/roll), kameraya bakıyor kararı |
| `src/yolo_pose.py` | YOLO26-pose: kişi sayısı, baş yönü, omuz eğimi |
| `src/expression.py` | H4 – ifade modelleri (kendi CNN, ResNet-50, EfficientNet-B0, MobileNetV3), veri artırma, tahmin |
| `src/analyze_video.py` | Videoyu saniyede 1 kare örnekleyip analiz eder; CSV, grafikler ve Türkçe özet üretir |
| `src/overlay.py` | Canlı takip görüntüsü: bütün modüllerin kare üzerindeki çizimleri |
| `src/prova.py` | Prova modu: canlı kamera kontrolü, soru akışı, kayıt, soru bazlı özet |
| `src/arayuz.py` | Arayüzün görsel parçaları (göstergeler, prova şeridi) |
| `app.py` | Yerel Streamlit arayüzü (video yükleme, rapor görüntüleme); analiz motoru `analyze_video.py` |
| `tools/` | Veri hazırlama, kayıt, etiketleme ve ölçüm araçları |
| `tests/` | Yapay görüntülerle birim testleri |
| `docs/veri_kaynaklari.md` | Kullanılan veri setleri, lisanslar, atıflar |
| `models/` | Haar Cascade dosyaları, bakış kalibrasyonu (`gaze_calib.json`), kalite eşikleri (`quality_calib.json`); MediaPipe ve eğitilmiş modeller yerel, depoya girmez |
| `docs/kanitlar/` | Deney sonuç grafikleri (model karşılaştırması, Grad-CAM, düşük ışık, bozulma testi, bakış doğruluğu) |
| `data/`, `videolar/`, `sonuclar/` | Yerel veri ve çıktılar (depoya girmez) |

## Ders konuları ile eşleşme

| Ders | Projede |
|---|---|
| 2, 4 – Renk uzayları | Lab ile renk sıcaklığı uyarısı, YCrCb ile ten rengi oranı, Y kanalında iyileştirme |
| 5 – Yoğunluk dönüşümleri | Gama düzeltme, kontrast germe |
| 6 – Histogram eşitleme | Işık analizi, eşitleme / CLAHE, düşük ışık deneyi |
| 7 – Konvolüsyon | Keskinleştirme maskesi ile bulanık görüntüyü netleştirme |
| 8 – Filtreleme | Gauss / medyan gürültü giderme, yüz anonimleştirme |
| 9 – Kenar bulma | Laplace varyansı ve Sobel (Tenengrad) ile netlik |
| 10 – Eşikleme | Otsu ile göz bebeği ve arka plandaki parlak bölge |
| 11 – Morfoloji | Açma / kapama ile maske temizleme |
| 12 – Haar Cascade | Yüz ve göz tespiti, YOLO ile karşılaştırma |
| 13 – MediaPipe | Yüz noktaları, iris, baş pozu |
| Derin öğrenme | CNN, transfer öğrenme, veri artırma, dropout, erken durdurma, Grad-CAM |
| YOLO | Yüz/göz tespit modeli eğitimi, YOLO-pose ile duruş ve kişi sayısı, YOLO26-cls ile ifade |

## Hedefler

| # | Hedef | Başarı ölçütü | Durum |
|---|---|---|---|
| H1 | Veri ve altyapı | Veri seti ve ≥ 40 dk etiketli test videosu | Sağlandı: FER-2013 bölündü; 48 test videosu, 52,5 dk |
| H2 | Görüntü kalitesi modülü | Uyarıların etiketlerle uyumu ≥ %90 | Ortalama uyum %88,4 (netlik %93,3, kadraj %91,3, ışık %80,7); dengeli doğruluk %88,5 |
| H3 | Göz teması ve baş hareketi (MediaPipe) | Kameraya bakma tespiti doğruluğu ≥ %85 | Dengeli doğruluk %81,8 (Columbia), %82,9 (MPIIFaceGaze) |
| H4 | İfade tanıma (ResNet-50, EfficientNet-B0, MobileNetV3) + Grad-CAM | FER-2013 test ≥ %65; gülümseme/nötr ≥ %80 | Sağlandı: FER %66,8–69,1 (kopyasız testte %65,4–67,6); GENKI-4K gülümseme %91,5–94,6 |
| H5 | Zaman çizelgeli rapor + yerel Streamlit arayüzü | 5 dk video CPU'da < 3 dk; faydalılık ≥ 4/5 | Rapor, arayüz ve prova modu hazır; kullanıcı değerlendirmesi yapılmadı |
