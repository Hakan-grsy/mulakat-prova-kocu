"""quality.py ve analyze_video.py için yapay görüntülerle birim testleri.

Çalıştırma:  python tests/test_quality.py
Gerçek yüz tespiti (Haar) burada sahte bir sınıflandırıcıyla taklit edilir; böylece
ışık / netlik / kadraj kuralları tek tek ve tekrarlanabilir şekilde sınanır.
"""
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from analyze_video import run, segments  # noqa: E402
from quality import QualityConfig, analyze_frame, enhance_low_light, load_cascade  # noqa: E402

W, H = 640, 480
rng = np.random.default_rng(0)


class FakeCascade:
    """detectMultiScale her zaman verilen kutuyu döndürür (None ise yüz yok)."""
    def __init__(self, box):
        self.box = box

    def detectMultiScale(self, *a, **k):
        return np.array([self.box]) if self.box is not None else np.empty((0, 4), int)


def textured(mean, size=(H, W), amp=40):
    """Keskin dokulu (Laplace varyansı yüksek) bir gri görüntü."""
    img = rng.normal(mean, amp, size).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def frame_with_face(face_mean=140, bg_mean=120, box=(240, 110, 160, 180), blur=False, left_dark=False):
    img = textured(bg_mean)
    x, y, w, h = box
    face = textured(face_mean, (h, w))
    if left_dark:
        face[:, : w // 2] = (face[:, : w // 2] * 0.35).astype(np.uint8)
    img[y:y + h, x:x + w] = face
    if blur:
        img = cv2.GaussianBlur(img, (31, 31), 12)
    return img


def codes(img, box):
    return analyze_frame(img, FakeCascade(box), QualityConfig())["codes"]


GOOD_BOX = (240, 110, 160, 180)   # merkez x=0.50, y=0.42, yükseklik oranı=0.375


def test_good_frame():
    assert codes(frame_with_face(), GOOD_BOX) == []


def test_dark():
    c = codes(frame_with_face(face_mean=35, bg_mean=30), GOOD_BOX)
    assert "DARK" in c and "BACKLIGHT" not in c


def test_bright():
    assert "BRIGHT" in codes(frame_with_face(face_mean=235, bg_mean=200), GOOD_BOX)


def test_backlight():
    c = codes(frame_with_face(face_mean=80, bg_mean=210), GOOD_BOX)
    assert "BACKLIGHT" in c


def test_uneven_left():
    assert "UNEVEN_L" in codes(frame_with_face(left_dark=True), GOOD_BOX)


def test_blur():
    assert "BLUR" in codes(frame_with_face(blur=True), GOOD_BOX)


def test_framing():
    assert "TOO_SMALL" in codes(frame_with_face(box=(290, 160, 60, 60)), (290, 160, 60, 60))
    assert "TOO_LARGE" in codes(frame_with_face(box=(170, 20, 300, 330)), (170, 20, 300, 330))
    assert "OFF_LEFT" in codes(frame_with_face(box=(20, 110, 160, 180)), (20, 110, 160, 180))
    assert "OFF_RIGHT" in codes(frame_with_face(box=(460, 110, 160, 180)), (460, 110, 160, 180))
    assert "OFF_DOWN" in codes(frame_with_face(box=(240, 290, 160, 180)), (240, 290, 160, 180))


def test_no_face_blur_priority():
    """Yüz bulunamayan bulanık karede bulanıklık uyarısı da verilmeli (bilinen sorun)."""
    img = cv2.GaussianBlur(textured(130), (51, 51), 20)
    c = codes(img, None)
    assert c[0] == "BLUR" and "NO_FACE" in c


def test_no_face_dark():
    c = codes(textured(20, amp=8), None)
    assert "DARK" in c and "NO_FACE" in c


def test_enhance_low_light():
    dark = textured(40, amp=15)
    enh = enhance_low_light(dark)
    assert enh.mean() > dark.mean() + 40
    y = cv2.cvtColor(enh, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    assert y.std() > 60  # histogram yayıldı


def test_segments():
    flags = [0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0]
    times = list(range(len(flags)))
    # 1-3 ve 5 arasında 1 sn boşluk -> birleşir; 8-9 ayrı
    assert segments(flags, times, min_len=2, max_gap=2) == [(1, 5), (8, 9)]
    assert segments(flags, times, min_len=2, max_gap=1) == [(1, 3), (8, 9)]


def test_real_cascade_loads():
    c = load_cascade()
    assert not c.empty()


def test_pipeline_end_to_end():
    """Yapay video: 0-5 sn normal, 5-10 karanlık, 10-15 bulanık. Uçtan uca çalışmalı."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "yapay.mp4")
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        for i in range(150):
            sec = i / 10
            if sec < 5:
                f = textured(130)
            elif sec < 10:
                f = textured(20, amp=8)
            else:
                f = cv2.GaussianBlur(textured(130), (51, 51), 20)
            wr.write(f)
        wr.release()
        out = os.path.join(d, "sonuc")
        df = run(path, out)
        assert len(df) == 15
        for fn in ("kalite.csv", "zaman_cizelgesi.png", "ornek_kareler.png", "hist_esitleme.png", "ozet.txt"):
            assert os.path.getsize(os.path.join(out, fn)) > 0, fn
        dark = df[(df.t >= 6) & (df.t < 10)]
        blur = df[df.t >= 11]
        assert dark.isik_sorun.all() and blur.netlik_sorun.all()
        assert not df[df.t < 5].netlik_sorun.any()
        ozet = open(os.path.join(out, "ozet.txt"), encoding="utf-8").read()
        assert "Görüntü bulanık" in ozet and "0:" in ozet


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  OK   {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {name} {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} test geçti")
    sys.exit(1 if failed else 0)
