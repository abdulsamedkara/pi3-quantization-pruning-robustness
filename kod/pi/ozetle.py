"""gecikme_*.csv dosyalarından özet tablo üretir (yalnızca GEÇERLİ turlar).

Kullanım:
  .venv\\Scripts\\python.exe kod\\pi\\ozetle.py olcumler\\gecikme_20261203_120000.csv [--yaz sonuclar\\gecikme_ozet.csv]

Çıktı: model etiketi başına n, ortanca, ortalama ± std (örnek std., ddof=1), p95, en küçük/büyük,
tur ortancalarının aralığı (turlar arası kayma) ve geçersiz tur sayısı. İki etiket 'fp32' ve 'int8' varsa
ortancalar oranı (FP32 / INT8) de yazılır. Hız oranı bir ÖLÇÜMDÜR; yorum için tur kaymasına bakın.
"""
import argparse
import csv
import statistics
import sys
from collections import defaultdict

import numpy as np


def oku(yollar):
    satirlar = []
    for y in yollar:
        with open(y, newline="", encoding="utf-8") as f:
            satirlar += list(csv.DictReader(f))
    return satirlar


def ozetle(satirlar):
    grup = defaultdict(list)
    turlar = defaultdict(lambda: defaultdict(list))
    gecersiz = defaultdict(set)
    for r in satirlar:
        e = r["model_etiket"]
        anahtar = (int(r["tur"]), int(r["deneme"]))
        if r["gecerli"] == "1":
            grup[e].append(float(r["gecikme_ms"]))
            turlar[e][anahtar].append(float(r["gecikme_ms"]))
        else:
            gecersiz[e].add(anahtar)
    sonuc = {}
    for e, v in grup.items():
        v = np.array(v)
        tur_med = [float(np.median(x)) for x in turlar[e].values()]
        sonuc[e] = {"etiket": e, "n": int(len(v)), "tur_sayisi": len(turlar[e]),
                    "ortanca_ms": float(np.median(v)), "ortalama_ms": float(v.mean()),
                    "std_ms": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                    "p95_ms": float(np.percentile(v, 95)), "en_kucuk_ms": float(v.min()), "en_buyuk_ms": float(v.max()),
                    "tur_ortanca_min_ms": min(tur_med), "tur_ortanca_max_ms": max(tur_med),
                    "gecersiz_tur": len(gecersiz[e])}
    return sonuc


def hizlanma(sonuc):
    """Etiketi 'fp32' ile biten her model için aynı önekli '...int8' varsa ortancalar oranı (FP32 / INT8).
    Anahtar: önek ('' -> 'onnx', 'tflite_' -> 'tflite_')."""
    cikti = {}
    for e in sonuc:
        if e.endswith("fp32") and (e[:-4] + "int8") in sonuc:
            cikti[e[:-4] or "onnx"] = sonuc[e]["ortanca_ms"] / sonuc[e[:-4] + "int8"]["ortanca_ms"]
    return cikti


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--yaz", default="")
    a = p.parse_args()
    sonuc = ozetle(oku(a.csv))
    if not sonuc:
        sys.exit("HATA: geçerli satır yok")
    print(f"{'model':<10}{'n':>6}{'tur':>5}{'ortanca':>10}{'ort±std':>16}{'p95':>9}{'tur ort. aralığı':>22}{'geçersiz':>9}")
    for e, s in sonuc.items():
        print(f"{e:<10}{s['n']:>6}{s['tur_sayisi']:>5}{s['ortanca_ms']:>10.2f}"
              f"{s['ortalama_ms']:>9.2f}±{s['std_ms']:<6.2f}{s['p95_ms']:>9.2f}"
              f"{s['tur_ortanca_min_ms']:>12.2f}–{s['tur_ortanca_max_ms']:<8.2f}{s['gecersiz_tur']:>9}")
    for ad, h in hizlanma(sonuc).items():
        print(f"ortanca oranı FP32 / INT8 [{ad}] = {h:.3f}  (>1: INT8 daha hızlı)")
    if a.yaz:
        with open(a.yaz, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(next(iter(sonuc.values())).keys()))
            w.writeheader()
            w.writerows(sonuc.values())
        print("yazıldı:", a.yaz)


if __name__ == "__main__":
    main()
