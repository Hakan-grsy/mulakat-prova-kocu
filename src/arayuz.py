"""Arayüzün (app.py) görsel parçaları: stil, göstergeler, prova şeridi, öneri kartları.

Dış yazı tipi, betik ya da görsel yüklenmez; arayüz internet olmadan da aynı görünür.
"""
from __future__ import annotations

import html

import pandas as pd

from analyze_video import fmt_t, segments

IYI, DIKKAT, SORUN, SOLUK = "#1F7A63", "#D9932B", "#C4483A", "#8A9A95"

CSS = """
<style>
.stApp h1, .stApp h2, .stApp h3 { letter-spacing: -.01em; }
.block-container { max-width: 1180px; }
.pk-ust { display:flex; justify-content:space-between; align-items:flex-end; gap:24px; flex-wrap:wrap;
  border-bottom:2px solid #17302B; padding-bottom:14px; margin-bottom:6px; }
.pk-ust b { font:600 34px/1.1 Bahnschrift,"Segoe UI",sans-serif; color:#17302B; display:block; }
.pk-ust span { color:#4C605A; font-size:15px; }
.pk-yerel { color:#1F7A63; font-weight:600; font-size:14px; white-space:nowrap; }
.pk-g { display:grid; grid-template-columns:1fr 1fr; gap:0 28px; }
.pk-g > div { padding:13px 0 12px; border-top:1px solid #D5DEDA; }
.pk-g .ad { font-size:14px; color:#4C605A; }
.pk-g .dg { font:600 30px/1.15 Bahnschrift,"Segoe UI",sans-serif; color:#17302B; font-variant-numeric:tabular-nums; }
.pk-cb { height:5px; background:#E3EAE7; margin-top:7px; }
.pk-cb i { display:block; height:100%; }
.pk-s { overflow-x:auto; }
.pk-s .sr { display:grid; grid-template-columns:132px minmax(440px,1fr); align-items:center; gap:12px; margin:5px 0; }
.pk-s .sr > span { font-size:14px; color:#17302B; }
.pk-s .yol { position:relative; height:20px; background:#E9EFEC; }
.pk-s .yol i { position:absolute; top:0; bottom:0; min-width:3px; }
.pk-s .yol u { position:absolute; top:0; bottom:0; width:1px; background:#17302B; opacity:.55; }
.pk-s .eks { position:relative; height:18px; font-size:12px; color:#4C605A; font-variant-numeric:tabular-nums; }
.pk-s .eks em { position:absolute; font-style:normal; transform:translateX(-50%); }
.pk-s .eks em:first-child { transform:none; } .pk-s .eks em:last-child { transform:translateX(-100%); }
.pk-o > div { padding:12px 0; border-top:1px solid #D5DEDA; font-size:16px; line-height:1.5; color:#17302B; }
.pk-soru { background:#17302B; color:#F4F7F5; padding:22px 26px; }
.pk-soru small { color:#A9C4BB; font-size:14px; } .pk-soru p { font:600 27px/1.3 Bahnschrift,"Segoe UI",sans-serif; margin:4px 0 0; }
.pk-soru .sy { height:5px; background:#36534B; margin-top:16px; } .pk-soru .sy i { display:block; height:100%; background:#E9B44C; }
</style>
"""


def ust_baslik() -> str:
    return ('<div class="pk-ust"><div><b>Mülakat Prova Koçu</b>'
            '<span>Online mülakattan önce kendini kameranın gözünden gör.</span></div>'
            '<div class="pk-yerel">Videon bu bilgisayardan çıkmaz</div></div>')


def oran(seri) -> float | None:
    s = pd.Series(seri).dropna()
    return None if s.empty else 100 * float(s.mean())


def gostergeler(df: pd.DataFrame) -> str:
    """Altı gösterge. Renk yalnız anlam taşır: yeşil iyi, sarı dikkat, kırmızı sorun."""
    g = df["ifade_grup"].fillna("") if "ifade_grup" in df else pd.Series(dtype=str)
    g = g[g != ""]
    d = [("Kameraya bakma", oran(df["kameraya_bakiyor"]) if "kameraya_bakiyor" in df else None, True),
         ("Gülümseme", oran(g == "gulumseme") if len(g) else None, None),
         ("Gergin ifade", oran(g == "gergin") if len(g) else None, False),
         ("Işık sorunu", oran(df.isik_sorun), False),
         ("Netlik sorunu", oran(df.netlik_sorun), False),
         ("Kadraj sorunu", oran(df.kadraj_sorun), False)]
    out = []
    for ad, v, iyi_yon in d:
        if v is None:
            out.append(f'<div><div class="ad">{ad}</div><div class="dg">–</div><div class="pk-cb"></div></div>')
            continue
        kotu = 0 if iyi_yon is None else (100 - v if iyi_yon else v)
        renk = IYI if kotu < 25 else DIKKAT if kotu < 50 else SORUN
        out.append(f'<div><div class="ad">{ad}</div><div class="dg">%{v:.0f}</div>'
                   f'<div class="pk-cb"><i style="width:{v:.0f}%;background:{renk}"></i></div></div>')
    return f'<div class="pk-g">{"".join(out)}</div>'


def prova_seridi(df: pd.DataFrame, soru_baslangiclari=()) -> str:
    """Videonun tamamı tek bakışta: her satır bir ölçüt, dolu kısımlar o anın aralıkları."""
    t = df.t.tolist()
    adim = float(df.t.diff().median()) if len(df) > 1 else 1.0
    son = t[-1] + adim
    satir = []
    if "kameraya_bakiyor" in df:
        satir += [("Kameraya bakıyor", df.kameraya_bakiyor == 1, IYI)]
    if "ifade_grup" in df:
        satir += [("Gülümsüyor", df.ifade_grup == "gulumseme", IYI), ("Gergin ifade", df.ifade_grup == "gergin", DIKKAT)]
    satir += [("Işık sorunu", df.isik_sorun == 1, SORUN), ("Netlik sorunu", df.netlik_sorun == 1, SORUN),
              ("Kadraj sorunu", df.kadraj_sorun == 1, SORUN)]
    if "yolo_kisi" in df and (df.yolo_kisi > 1).any():
        satir.append(("Başka kişi", df.yolo_kisi > 1, SORUN))
    cizgi = "".join(f'<u style="left:{100 * b / son:.2f}%"></u>' for b in list(soru_baslangiclari)[1:])
    h = []
    for ad, bayrak, renk in satir:
        par = "".join(
            f'<i style="left:{100 * a / son:.2f}%;width:{100 * (b - a + adim) / son:.2f}%;background:{renk}" '
            f'title="{ad}: {fmt_t(a)}–{fmt_t(b)}"></i>'
            for a, b in segments(bayrak.tolist(), t, min_len=0, max_gap=1.6 * adim))
        h.append(f'<div class="sr"><span>{ad}</span><div class="yol">{par}{cizgi}</div></div>')
    isaret = "".join(f'<em style="left:{25 * k}%">{fmt_t(son * k / 4)}</em>' for k in range(5))
    h.append(f'<div class="sr"><span></span><div class="eks">{isaret}</div></div>')
    return f'<div class="pk-s">{"".join(h)}</div>'


def oneriler(ozet: str) -> list[str]:
    """ozet.txt içindeki "Öneriler:" maddeleri."""
    if "Öneriler:" not in ozet:
        return []
    return [s.strip()[1:].strip() for s in ozet.split("Öneriler:", 1)[1].splitlines() if s.strip().startswith("•")]


def oneri_listesi(maddeler: list[str]) -> str:
    return '<div class="pk-o">' + "".join(f"<div>{html.escape(m)}</div>" for m in maddeler) + "</div>"


def soru_karti(no: int, toplam: int, soru: str, kalan: float, sure: float) -> str:
    return (f'<div class="pk-soru"><small>Kayıtta · soru {no}/{toplam} · kalan {kalan:.0f} sn</small>'
            f'<p>{html.escape(soru)}</p><div class="sy"><i style="width:{100 * kalan / sure:.0f}%"></i></div></div>')


def ozet_markdown(text: str) -> str:
    """Özetin öneriler dışındaki kısmı, Markdown olarak."""
    md = []
    for line in text.split("Öneriler:", 1)[0].splitlines()[2:]:
        s = line.strip()
        if s.isupper() or s.startswith("DURUŞ") or s == "Zaman aralıkları:":
            md.append(f"\n**{s.rstrip(':').replace('(YOLO-POSE)', '(YOLO-pose)')}**\n")
        elif s.startswith("•"):
            md.append(f"- {s[1:].strip()}")
        elif s:
            md += ["", s, ""]
    return "\n".join(md)
