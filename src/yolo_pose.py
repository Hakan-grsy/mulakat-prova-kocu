"""YOLO-pose ile kişi sayısı, baş yönü ve duruş (derste kullanılan Ultralytics YOLO26).

Dersteki 05_segmentasyon_poz_obb.py (poz) ve 07_nesne_sayma.py (sayma) uygulamalarının
projeye uyarlanmışı. Tek model (yolo26n-pose) hem kişileri bulur hem 17 vücut noktası verir
(COCO: 0 burun, 1-2 gözler, 3-4 kulaklar, 5-6 omuzlar ...).

Ölçülenler:
  yolo_kisi       karedeki kişi sayısı (>1 ise "kadrajda başka biri var")
  yolo_bas_yatay  burnun iki göz ortasına göre yatay kayması / göz arası mesafe
                  (0 = karşıya bakıyor; ± = sağa/sola dönük)
  yolo_bakiyor    baş karşıya dönük mü (1/0) – MediaPipe ve klasik yöntemle karşılaştırılır.
                  Not: yalnız baş yönüne bakar, göz bebeğini görmez.
  omuz_egim       iki omuz arasındaki çizginin yatayla açısı (derece)
  omuz_genislik   omuz genişliği / kare genişliği (kameraya yakınlık)
"""
from __future__ import annotations

import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSE_MODEL = os.path.join(ROOT, "models", "yolo", "yolo26n-pose.pt")


class YoloPose:
    def __init__(self, model_path: str = POSE_MODEL, conf: float = 0.5, kp_conf: float = 0.5,
                 head_tol: float = 0.25, imgsz: int = 480, device=None):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf, self.kp_conf, self.head_tol, self.imgsz = conf, kp_conf, head_tol, imgsz
        self.device = device

    def analyze(self, frame_bgr: np.ndarray) -> dict:
        r = {"yolo_kisi": 0, "yolo_bas_yatay": np.nan, "yolo_bakiyor": np.nan,
             "omuz_egim": np.nan, "omuz_genislik": np.nan, "yolo_kutu": None}
        res = self.model.predict(frame_bgr, conf=self.conf, imgsz=self.imgsz, verbose=False,
                                 device=self.device)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return r
        boxes = res.boxes.xyxy.cpu().numpy()
        r["yolo_kisi"] = int(len(boxes))
        main = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
        r["yolo_kutu"] = tuple(int(v) for v in boxes[main])
        if res.keypoints is None:
            return r
        kp = res.keypoints.data[main].cpu().numpy()  # [17, 3] x, y, güven
        r["yolo_kp"] = kp                            # canlı çizim için (CSV'ye yazılmaz)
        ok = kp[:, 2] >= self.kp_conf
        W = frame_bgr.shape[1]
        if ok[0] and ok[1] and ok[2]:
            eye_mid = (kp[1, :2] + kp[2, :2]) / 2
            eye_dist = np.linalg.norm(kp[1, :2] - kp[2, :2])
            if eye_dist > 1:
                r["yolo_bas_yatay"] = float((kp[0, 0] - eye_mid[0]) / eye_dist)
                r["yolo_bakiyor"] = int(abs(r["yolo_bas_yatay"]) <= self.head_tol)
        elif ok[0] and (ok[1] != ok[2]):
            r["yolo_bakiyor"] = 0          # tek göz görünüyor: baş yana dönük
        if ok[5] and ok[6]:
            dx, dy = kp[5, 0] - kp[6, 0], kp[5, 1] - kp[6, 1]
            ang = math.degrees(math.atan2(dy, dx))
            if ang > 90:
                ang -= 180
            elif ang < -90:
                ang += 180
            r["omuz_egim"] = float(ang)
            r["omuz_genislik"] = float(abs(dx) / W)
        return r


def posture_summary(df, tilt_deg: float = 8.0):
    """Kişi sayısı ve duruş özeti (satır listesi, öneri listesi)."""
    if "yolo_kisi" not in df.columns:
        return [], []
    from analyze_video import fmt_t, segments
    lines, tips = ["DURUŞ VE KADRAJ (YOLO-pose)"], []
    extra = (df.yolo_kisi > 1)
    # Tek karelik tespitler (afiş, ekrandaki yüz, yanlış pozitif) sayılmaz: en az 2 ardışık saniye
    segs = segments(extra.tolist(), df.t.tolist(), min_len=2, max_gap=1) if extra.any() else []
    if segs:
        lines.append("Kadrajda başka biri göründü: " +
                     ", ".join(f"{fmt_t(a)}–{fmt_t(b)}" for a, b in segs))
        tips.append("Prova sırasında arka planda kimsenin geçmediği bir yer seç.")
    tilt = df.omuz_egim.abs() > tilt_deg
    if df.omuz_egim.notna().any():
        lines.append(f"Omuzların eğik olduğu süre: %{100 * tilt[df.omuz_egim.notna()].mean():.0f} "
                     f"(ortalama eğim {df.omuz_egim.abs().mean():.1f}°)")
        if tilt.mean() > 0.2:
            tips.append("Dik otur ve omuzlarını kameraya paralel tut; yana yaslanma.")
    else:
        lines.append("Omuzlar kadrajda görünmüyor; kamerayı biraz uzaklaştırırsan duruşun da ölçülür.")
    return lines, tips
