"""H4 – Veri sızıntısı denetimi: FER-2013 testinden, eğitimde birebir kopyası olan görüntüler
çıkarılınca modellerin doğruluğu nasıl değişir?   Çıktı: sonuclar/h4/kopyasiz_test.csv"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "tools")]
from eval_expression import LABEL, ORDER, predictor  # noqa: E402
from expression import kopyasiz_maske, load_split  # noqa: E402

kok = os.path.join(ROOT, "data", "fer2013_split")
(Xtr, _), (X, Y) = load_split(kok, "train"), load_split(kok, "test")
m = kopyasiz_maske(Xtr, X)
print(f"test {len(X)}, kopyasız {m.sum()} (%{100 * (~m).mean():.1f} çıkarıldı)")
rows = []
for ad in ORDER:
    p = predictor(ad)(X).argmax(1)
    rows.append({"model": LABEL[ad], "tum_test": (p == Y).mean(), "kopyasiz_test": (p == Y)[m].mean(),
                 "kopyasiz_makro_f1": f1_score(Y[m], p[m], average="macro"), "kopyalarda": (p == Y)[~m].mean()})
d = pd.DataFrame(rows)
d.to_csv(os.path.join(ROOT, "sonuclar", "h4", "kopyasiz_test.csv"), index=False, float_format="%.4f")
print(d.round(4).to_string(index=False))
