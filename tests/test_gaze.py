"""gaze.py (H3) ve ilgili araçlar için birim testleri.

Çalıştırma:  python tests/test_gaze.py
Gerçek yüz görüntüsü gerektirmez: geometri fonksiyonları yapay noktalarla, MediaPipe
yüklemesi ve "yüz yok" yolu boş karelerle sınanır. Gerçek yüzde doğruluk, kendi
videoların (h3_accuracy.py) ve MPIIFaceGaze (eval_mpiifacegaze.py) ile ölçülür.
"""
import math
import os
import sys
import tempfile

import cv2
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from gaze import (EYES, MODEL_PATH, GazeAnalyzer, GazeConfig, _eye_metrics,  # noqa: E402
                  _rot_to_euler, decide_looking)
from eval_mpiifacegaze import fit, gt_angles, predict  # noqa: E402


def rot_x(d):
    a = math.radians(d)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rot_y(d):
    a = math.radians(d)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def test_euler_identity():
    p, y, r = _rot_to_euler(np.eye(3))
    assert abs(p) < 1e-6 and abs(y) < 1e-6 and abs(r) < 1e-6


def test_euler_yaw_pitch():
    _, y, _ = _rot_to_euler(rot_y(20))
    assert abs(abs(y) - 20) < 1e-6
    p, y2, _ = _rot_to_euler(rot_x(-15))
    assert abs(abs(p) - 15) < 1e-6 and abs(y2) < 1e-6


def _eye_points(iris_xy):
    pts = np.zeros((478, 2))
    idx = EYES["img_left"]
    pts[idx["c1"]] = (100, 100)
    pts[idx["c2"]] = (140, 100)
    pts[idx["top"]] = (120, 92)
    pts[idx["bot"]] = (120, 108)
    pts[idx["iris"]] = iris_xy
    return pts, idx


def test_eye_metrics_center_and_shift():
    pts, idx = _eye_points((120, 100))
    h, v, ear = _eye_metrics(pts, idx)
    assert abs(h - 0.5) < 1e-6 and abs(v - 0.5) < 1e-6 and abs(ear - 0.4) < 1e-6
    pts, idx = _eye_points((132, 104))
    h, v, _ = _eye_metrics(pts, idx)
    assert abs(h - 0.8) < 1e-6 and abs(v - 0.75) < 1e-6


def test_decide_looking_uncalibrated():
    cfg = GazeConfig()
    base = {"face_found": 1, "blink": 0, "yaw": 3, "pitch": -5, "eye_h": 0.52, "eye_v": 0.5}
    assert decide_looking(dict(base), cfg, None) == 1
    assert decide_looking(dict(base, yaw=35), cfg, None) == 0
    assert decide_looking(dict(base, eye_h=0.75), cfg, None) == 0
    assert math.isnan(decide_looking(dict(base, blink=1), cfg, None))
    assert math.isnan(decide_looking(dict(base, face_found=0), cfg, None))


def test_decide_looking_calibrated():
    cfg = GazeConfig()
    calib = {"a_h": 1, "b_h": 100, "c_h": 0, "a_v": 1, "b_v": 0, "c_v": 0}
    row = {"face_found": 1, "blink": 0, "yaw": 10, "pitch": 0, "eye_h": 0.4, "eye_v": 0.5}
    # baş 10° sağa, gözler -10° -> kameraya bakıyor (telafi)
    assert decide_looking(dict(row), cfg, calib) == 1
    assert decide_looking(dict(row, eye_h=0.6), cfg, calib) == 0


def test_gt_angles():
    fc = np.array([0.0, 0.0, 600.0])
    h, v, total = gt_angles(fc, np.array([0.0, 0.0, 0.0]))
    assert abs(h) < 1e-6 and abs(v) < 1e-6 and total < 1e-6
    h, v, total = gt_angles(fc, np.array([100.0, 0.0, 0.0]))
    assert abs(h - math.degrees(math.atan(100 / 600))) < 1e-6 and abs(v) < 1e-6
    _, v, _ = gt_angles(fc, np.array([0.0, 150.0, 0.0]))  # ekran kameranın altında
    assert v > 10


def test_fit_recovers_coefficients():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"yaw": rng.uniform(-30, 30, n), "pitch": rng.uniform(-20, 20, n),
                       "eye_h": rng.uniform(0.3, 0.7, n), "eye_v": rng.uniform(0.3, 0.7, n)})
    df["gt_h"] = 0.9 * df.yaw - 120 * (df.eye_h - 0.5) + 2 + rng.normal(0, 0.5, n)
    df["gt_v"] = 1.1 * df.pitch + 80 * (df.eye_v - 0.5) - 8 + rng.normal(0, 0.5, n)
    k = fit(df)
    assert abs(k["a_h"] - 0.9) < 0.05 and abs(k["b_h"] + 120) < 3 and abs(k["c_v"] + 8) < 0.5
    ph, _ = predict(df, k)
    assert (ph - df.gt_h).abs().mean() < 1


def test_mediapipe_no_face():
    if not os.path.exists(MODEL_PATH):
        print("    (model yok, atlandı)")
        return
    with GazeAnalyzer() as ga:
        r = ga.analyze(np.full((480, 640, 3), 120, np.uint8))
    assert r["face_found"] == 0 and math.isnan(r["kameraya_bakiyor"])


def test_pipeline_with_gaze():
    if not os.path.exists(MODEL_PATH):
        print("    (model yok, atlandı)")
        return
    from analyze_video import run
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "v.mp4")
        wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
        for _ in range(50):
            wr.write(np.full((240, 320, 3), 110, np.uint8))
        wr.release()
        df = run(path, os.path.join(d, "out"), gaze=True)
        for col in ("kameraya_bakiyor", "yaw", "eye_h", "mp_yuz", "mouthSmileLeft"):
            assert col in df.columns, col
        assert df.kameraya_bakiyor.isna().all()
        ozet = open(os.path.join(d, "out", "ozet.txt"), encoding="utf-8").read()
        assert "göz teması ölçülemedi" in ozet
        csv = pd.read_csv(os.path.join(d, "out", "kalite.csv"))
        assert "landmarks" not in csv.columns


def test_h3_accuracy_tool():
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "s", "v1"))
        os.makedirs(os.path.join(d, "k", "v1"))
        pd.DataFrame({"t": range(10), "kameraya_bakiyor": [1, 1, 1, 0, 0, 1, np.nan, 1, 0, 1]}) \
            .to_csv(os.path.join(d, "s", "v1", "kalite.csv"), index=False)
        pd.DataFrame({"dosya": [f"t{i:04d}.jpg" for i in range(10)], "t": range(10),
                      "kameraya_bakiyor": list("eeehheeehh")}) \
            .to_csv(os.path.join(d, "k", "v1", "etiketler.csv"), index=False)
        out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "h3_accuracy.py"),
                              "--sonuclar", os.path.join(d, "s"), "--kareler", os.path.join(d, "k")],
                             capture_output=True, text=True, encoding="utf-8",
                             env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        assert out.returncode == 0, out.stderr
        res = pd.read_csv(os.path.join(d, "s", "h3_dogruluk.csv"))
        # karar verilen 9 karede 8 doğru (t=9 hatalı)
        assert abs(res.iloc[0].dogruluk_kararli - 8 / 9) < 1e-3
        assert res.iloc[0].karar_yok == 1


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
