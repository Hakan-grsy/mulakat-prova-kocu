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

## Kullanım

```bash
# 1) Kendi prova videonu kaydet (canlı kalite uyarılı; r = kayıt başlat/durdur, q = çık)
python tools/record_video.py --name normal

# 2) Analiz: görüntü kalitesi (H2) + göz teması ve baş pozu (H3) -> sonuclar/normal/
python src/analyze_video.py --video videolar/normal.mp4

# 3) Elle etiketleme için kare çıkar ve etiketle
python tools/extract_frames.py --video videolar/normal.mp4
python tools/label_frames.py --dir data/kareler/normal

# 4) Sistem çıktılarının elle etiketlerle uyumu
python tools/h2_agreement.py      # H2: kalite uyarıları (≥ %90)
python tools/h3_accuracy.py       # H3: kameraya bakma tespiti (≥ %85)

# H3 kalibrasyonu ve doğrulaması: MPIIFaceGaze (gerçek bakış etiketli) -> models/gaze_calib.json
python tools/eval_mpiifacegaze.py --root data/MPIIFaceGaze --save

# FER-2013 bölme (H1): Kaggle'dan indirilen klasör data/fer2013/{train,test}/<sınıf>/
python tools/prepare_fer2013.py

# Testler
python tests/test_quality.py
```

## Klasörler

| Yol | İçerik |
|---|---|
| `src/quality.py` | H2 – kare kalitesi: histogramla ışık, Laplace varyansıyla netlik, Haar Cascade ile yüz/kadraj; histogram eşitleme |
| `src/gaze.py` | H3 – MediaPipe FaceLandmarker: göz bebeği oranları, göz kırpma, baş pozu (yaw/pitch/roll), kameraya bakıyor kararı |
| `src/analyze_video.py` | Videoyu saniyede 1 kare örnekleyip analiz eder; CSV, grafikler ve Türkçe özet üretir |
| `tools/` | Veri hazırlama, kayıt, etiketleme ve ölçüm araçları |
| `tests/` | Yapay görüntülerle birim testleri |
| `docs/veri_kaynaklari.md` | Kullanılan veri setleri, lisanslar, atıflar |
| `models/` | Haar Cascade dosyası; MediaPipe modeli ve bakış kalibrasyonu (yerel, depoya girmez) |
| `data/`, `videolar/`, `sonuclar/` | Yerel veri ve çıktılar (depoya girmez) |

## Hedefler

| # | Hedef | Başarı ölçütü | Durum |
|---|---|---|---|
| H1 | Veri ve altyapı | Veri seti ve etiketli test videoları hazır | Araçlar hazır, veri indirilecek |
| H2 | Görüntü kalitesi modülü | Uyarıların elle etiketlerle uyumu ≥ %90 | Modül hazır, gerçek videolarla kalibre edilecek |
| H3 | Göz teması ve baş hareketi (MediaPipe) | Kameraya bakma tespiti doğruluğu ≥ %85 | Modül ve ölçüm araçları hazır, gerçek veriyle doğrulanacak |
| H4 | İfade tanıma (ResNet-50, EfficientNet-B0, MobileNetV3) + Grad-CAM | FER-2013 test ≥ %65; gülümseme/nötr ≥ %80 | Başlanmadı |
| H5 | Zaman çizelgeli rapor + yerel Streamlit arayüzü | 5 dk video CPU'da < 3 dk; faydalılık ≥ 4/5 | Başlanmadı |
