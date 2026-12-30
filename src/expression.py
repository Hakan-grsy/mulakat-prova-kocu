"""H4 – İfade tanıma: model tanımları, ön işleme ve tahmin.

Karşılaştırılan modeller:
  cnn              Derste anlatılan yapıyla sıfırdan tasarlanan CNN (konvolüsyon, ReLU,
                   havuzlama, batch norm, dropout) – 48x48 gri giriş
  resnet50         Transfer öğrenme (ImageNet) – öneri formu
  efficientnet_b0  Transfer öğrenme (ImageNet) – öneri formu
  mobilenet_v3     Transfer öğrenme (ImageNet) – öneri formu, CPU'da hızlı
  yolo_cls         YOLO26-cls (Ultralytics, derste kullanılan kütüphane) – tools/train_yolo_cls.py

Veri artırma GPU'da yapılır (çevirme, döndürme/kaydırma/ölçekleme, parlaklık/kontrast,
rastgele silme); 35 bin küçük görüntü belleğe sığdığı için DataLoader gerekmez.

Raporlamada sınıf adları iç duygu olarak değil, gözlenebilir ifade olarak kullanılır:
happy -> gülümseme, neutral -> nötr, angry/fear/sad/disgust -> gergin ifade.
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "ifade")
CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
CLASSES_TR = ["kızgın", "iğrenme", "korku", "mutlu", "nötr", "üzgün", "şaşkın"]
# Adaya gösterilen gözlenebilir davranış grupları
GROUP = {"happy": "gulumseme", "neutral": "notr", "surprise": "diger",
         "angry": "gergin", "fear": "gergin", "sad": "gergin", "disgust": "gergin"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --- Modeller ---------------------------------------------------------------------

def _block(cin, cout, drop):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout(drop))


class SimpleCNN(nn.Module):
    """Ders slaytlarındaki yapı taşlarıyla: [Konv-BN-ReLU x2 -> MaksHavuzlama -> Dropout] x4,
    global ortalama havuzlama, tam bağlı katman + dropout, softmax (kayıpta)."""

    def __init__(self, n_classes=7):
        super().__init__()
        self.features = nn.Sequential(_block(1, 32, 0.1), _block(32, 64, 0.2),
                                      _block(64, 128, 0.3), _block(128, 256, 0.3))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                        nn.Linear(256, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(0.5), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


SPECS = {
    # ad: (giriş boyu, kanal, normalize ortalama, std)
    "cnn": (48, 1, (0.5,), (0.25,)),
    "resnet50": (224, 3, IMAGENET_MEAN, IMAGENET_STD),
    "efficientnet_b0": (224, 3, IMAGENET_MEAN, IMAGENET_STD),
    "mobilenet_v3": (224, 3, IMAGENET_MEAN, IMAGENET_STD),
}


def build_model(name: str, n_classes: int = 7, pretrained: bool = True):
    """(model, yeni sınıflandırma katmanı parametreleri, Grad-CAM hedef katmanı)."""
    import torchvision.models as tvm
    if name == "cnn":
        m = SimpleCNN(n_classes)
        return m, list(m.parameters()), m.features[-1][3]
    if name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, n_classes))
        return m, list(m.fc.parameters()), m.layer4[-1]
    if name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.classifier[1].in_features, n_classes))
        return m, list(m.classifier.parameters()), m.features[-1]
    if name == "mobilenet_v3":
        m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[2] = nn.Dropout(0.4)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
        return m, list(m.classifier.parameters()), m.features[-1]
    raise ValueError(name)


# --- Veri -------------------------------------------------------------------------

def load_split(root: str, split: str, classes=CLASSES):
    """data/fer2013_split/<split>/<sınıf>/*.png -> (uint8 [N,48,48], etiket [N])."""
    import cv2
    xs, ys = [], []
    for ci, c in enumerate(classes):
        d = os.path.join(root, split, c)
        for fn in sorted(os.listdir(d)):
            img = cv2.imread(os.path.join(d, fn), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (48, 48):
                img = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
            xs.append(img)
            ys.append(ci)
    return np.stack(xs), np.array(ys, np.int64)


def kopyasiz_maske(X_ref: np.ndarray, X: np.ndarray) -> np.ndarray:
    """X içinde, X_ref'te (eğitim kümesi) birebir kopyası OLMAYAN görüntüler için True.
    FER-2013'te aynı görüntü birden çok kez geçer; rastgele bölmede kopyalar teste sızar."""
    ref = {x.tobytes() for x in X_ref}
    return np.array([x.tobytes() not in ref for x in X])


def augment(x: torch.Tensor) -> torch.Tensor:
    """x: float [B,1,H,W] 0..1, GPU'da. Ders slaytındaki veri artırma dönüşümleri."""
    B = x.shape[0]
    dev = x.device
    # yatay çevirme
    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    # döndürme ±10°, ölçek 0.9-1.1, kaydırma ±%8 (afin ızgara)
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(10)
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.1
    tx, ty = [(torch.rand(B, device=dev) * 2 - 1) * 0.08 for _ in range(2)]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    # parlaklık ve kontrast
    b = (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.2
    c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.3
    m = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - m) * c + m + b).clamp(0, 1)
    # rastgele silme (yüzün küçük bir parçası kapatılır)
    H, W = x.shape[-2:]
    er = torch.rand(B, device=dev) < 0.3
    if er.any():
        hh, ww = int(H * 0.25), int(W * 0.25)
        for i in torch.nonzero(er).flatten().tolist():
            y0 = np.random.randint(0, H - hh)
            x0 = np.random.randint(0, W - ww)
            x[i, :, y0:y0 + hh, x0:x0 + ww] = torch.rand(1, device=dev)
    return x


def to_model_input(x_u8: torch.Tensor, name: str, train: bool = False) -> torch.Tensor:
    """uint8 [B,48,48] -> modelin beklediği normalize tensör."""
    size, ch, mean, std = SPECS[name]
    x = x_u8.float().unsqueeze(1) / 255.0
    if train:
        x = augment(x)
    if size != x.shape[-1]:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    if ch == 3:
        x = x.expand(-1, 3, -1, -1)
    mean = torch.tensor(mean, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(std, device=x.device).view(1, -1, 1, 1)
    return (x - mean) / std


# --- Tahmin (video hattı için) ----------------------------------------------------

class ExpressionPredictor:
    """Kaydedilmiş modeli yükler; yüz kesitinden 7 sınıf olasılığı verir (CPU'da da çalışır)."""

    def __init__(self, path: str, device: str | None = None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.name = ck["model"]
        self.classes = ck["classes"]
        self.model, _, _ = build_model(self.name, len(self.classes), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_gray48(self, faces_u8: np.ndarray, batch: int = 256) -> np.ndarray:
        """faces_u8: [B,48,48] gri yüz kesitleri -> [B,7] olasılık (bellek için parça parça)."""
        out = []
        for i in range(0, len(faces_u8), batch):
            x = torch.from_numpy(np.ascontiguousarray(faces_u8[i:i + batch])).to(self.device)
            logits = self.model(to_model_input(x, self.name))
            out.append(torch.softmax(logits.float(), 1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes)), np.float32)

    def predict_face(self, frame_bgr: np.ndarray, face) -> np.ndarray:
        """Kareden yüz kutusunu (biraz genişletip) kesip tahmin eder."""
        import cv2
        x, y, w, h = face
        pad = int(0.1 * w)
        H, W = frame_bgr.shape[:2]
        crop = frame_bgr[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)]
        g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA)
        return self.predict_gray48(g[None])[0]
