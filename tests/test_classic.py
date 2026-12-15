"""Klasik ders yöntemleri (enhance.py, quality.py eklemeleri, eyes_classic.py) için testler.

Çalıştırma:  python tests/test_classic.py
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from enhance import (anonymize_face, auto_enhance, contrast_stretch, denoise,  # noqa: E402
                     gamma_correct, sharpen_kernel, unsharp_mask)
from eyes_classic import load_eye_cascade, pupil_position  # noqa: E402
from quality import (QualityConfig, bright_region_mask, color_cast, laplace_var,  # noqa: E402
                     skin_ratio, tenengrad)


def textured(mean=60, seed=0):
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(mean, 20, (240, 320)), 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def test_gamma_brightens_dark():
    img = textured(40)
    out = gamma_correct(img)
    assert gray(out).mean() > gray(img).mean() + 40
    assert gray(gamma_correct(img, gamma=1.0)).mean() - gray(img).mean() < 2


def test_contrast_stretch_range():
    img = textured(100)
    lo, hi = np.percentile(gray(img), [1, 99])
    out = gray(contrast_stretch(img))
    lo2, hi2 = np.percentile(out, [1, 99])
    assert hi2 - lo2 > (hi - lo) * 1.5


def test_sharpen_increases_edges():
    img = cv2.GaussianBlur(textured(120), (9, 9), 3)
    base = laplace_var(gray(img))
    assert laplace_var(gray(unsharp_mask(img, 1.5, 2.0))) > base * 1.5
    assert laplace_var(gray(sharpen_kernel(img))) > base * 1.5
    assert tenengrad(gray(unsharp_mask(img, 1.5, 2.0))) > tenengrad(gray(img))


def test_denoise_salt_pepper():
    img = np.full((100, 100), 128, np.uint8)
    rng = np.random.default_rng(1)
    m = rng.random(img.shape)
    img[m < 0.05] = 0
    img[m > 0.95] = 255
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    med = gray(denoise(bgr, "median", 3))
    gau = gray(denoise(bgr, "gauss", 3))
    assert np.abs(med.astype(int) - 128).mean() < np.abs(gau.astype(int) - 128).mean()


def test_auto_enhance_steps():
    img = textured(40)
    _, s = auto_enhance(img, ["DARK"])
    assert s == "clahe+gama"
    _, s = auto_enhance(img, ["BLUR", "NO_FACE"])
    assert s == "keskin"
    out, s = auto_enhance(img, [])
    assert s == "" and out is img


def test_bright_window_otsu_morphology():
    img = np.full((240, 320), 90, np.uint8)
    img[20:140, 200:300] = 250                     # pencere
    rng = np.random.default_rng(2)
    ys, xs = rng.integers(0, 240, 40), rng.integers(0, 190, 40)
    img[ys, xs] = 255                              # tek piksel parlak lekeler (açma silmeli)
    mask, _ = bright_region_mask(img, QualityConfig())
    win = (mask[20:140, 200:300] > 0).mean()
    rest = mask.copy()
    rest[20:140, 200:300] = 0
    assert win > 0.9 and (rest > 0).mean() < 0.005


def test_color_cast():
    neutral = np.full((120, 160, 3), 128, np.uint8)
    a, b = color_cast(neutral)
    assert abs(a) < 2 and abs(b) < 2
    warm = neutral.copy()
    warm[:, :, 0] = 60    # mavi az
    warm[:, :, 2] = 200   # kırmızı çok
    assert color_cast(warm)[1] > 22
    cool = neutral.copy()
    cool[:, :, 0] = 210
    assert color_cast(cool)[1] < -12


def test_skin_ratio():
    skin = np.zeros((50, 50, 3), np.uint8)
    skin[:] = (120, 150, 210)  # BGR ten rengi
    assert skin_ratio(skin) > 0.9
    assert skin_ratio(np.full((50, 50, 3), 128, np.uint8)) < 0.05


def _eye(px):
    """Beyaz göz, koyu iris (yatay konum px), üstte kaş."""
    e = np.full((40, 60), 200, np.uint8)
    e[0:6, 5:55] = 40                       # kaş (atılmalı)
    cv2.circle(e, (px, 24), 8, 30, -1)
    cv2.circle(e, (px + 2, 22), 2, 255, -1)  # ışık yansıması (kapama doldurmalı)
    return e


def test_pupil_position():
    h, v, _ = pupil_position(_eye(30))
    assert abs(h - 0.5) < 0.05 and abs(v - 0.6) < 0.08
    h, _, _ = pupil_position(_eye(18))
    assert abs(h - 0.3) < 0.05
    h, _, _ = pupil_position(_eye(42))
    assert abs(h - 0.7) < 0.05


def test_eye_cascade_loads():
    assert not load_eye_cascade().empty()


def test_anonymize():
    img = textured(120)
    out = anonymize_face(img, (100, 60, 80, 80))
    assert gray(out)[60:140, 100:180].std() < gray(img)[60:140, 100:180].std() / 2
    assert np.array_equal(out[:50], img[:50])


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
