"""TFLite (LiteRT) modellerini DOĞRULAMA kümesinde PyTorch FP32 ve ONNX Runtime INT8 ile karşılaştırır. Test kümesine dokunmaz.

Kullanım (proje kökünden, tflite_donustur.py çalıştırıldıktan sonra):
  .venv\\Scripts\\python.exe kod\\tflite\\tflite_dogrula.py --pt sonuclar\\egitim\\mnv2B_s0_e100\\best.pt

Çıktı: sonuclar/tflite_dogrulama.csv (her model bir satır): doğruluk, standart hata, PyTorch FP32 ile tahmin uyuşması,
dosya boyutu ve FP32 ONNX / FP32 TFLite boyutuna oranlar.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pi"))
import ortak  # noqa: E402
import olcum_gecikme as og  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pt", required=True)
    p.add_argument("--klasor", default="", help="varsayılan sonuclar/modeller/<kosu>")
    p.add_argument("--bolme_tohumu", type=int, default=0)
    p.add_argument("--cikti", default=os.path.join(ortak.KOK, "sonuclar"))
    a = p.parse_args()

    pt_yol = os.path.abspath(a.pt)
    kosu = os.path.basename(os.path.dirname(pt_yol))
    klasor = os.path.abspath(a.klasor) if a.klasor else os.path.join(ortak.KOK, "sonuclar", "modeller", kosu)
    yollar = {"onnx_fp32": os.path.join(klasor, "fp32.onnx"), "onnx_int8": os.path.join(klasor, "int8_ptq.onnx"),
              "tflite_fp32": os.path.join(klasor, "tflite", "tflite_fp32.tflite"),
              "tflite_int8": os.path.join(klasor, "tflite", "tflite_int8.tflite")}
    for ad, y in yollar.items():
        if not os.path.exists(y):
            sys.exit(f"HATA: {ad} yok: {y}")

    _, _, xv, yv, _, _ = ortak.egitim_ve_dogrulama(a.bolme_tohumu)
    x, y = xv.numpy(), yv.numpy()
    model, ck = ortak.pt_model_yukle(pt_yol, "cpu")
    mantik = {"pt_fp32": ortak.pt_mantik(model, xv)}
    for ad, yol in yollar.items():
        print(f"değerlendiriliyor: {ad} ...", flush=True)
        mantik[ad] = og.oturum(yol, 1).toplu(x)
    ref = mantik["pt_fp32"].argmax(1)
    boyut = {ad: os.path.getsize(y_) for ad, y_ in yollar.items()}
    csv_yolu = os.path.join(a.cikti, "tflite_dogrulama.csv")
    print(f"{'model':<13}{'doğruluk':>9}{'SH':>8}{'PT FP32 ile uyuşma':>20}{'MB':>8}")
    for ad, m in mantik.items():
        d, n, sh = ortak.dogruluk(m, y)
        uyum = float((m.argmax(1) == ref).mean())
        mb = boyut.get(ad, os.path.getsize(pt_yol)) / 2**20
        print(f"{ad:<13}{d:>9.4f}{sh:>8.4f}{uyum:>20.4f}{mb:>8.3f}")
        ortak.csv_ekle(csv_yolu, {
            "tarih": ortak.simdi(), "kosu": kosu, "kume": "dogrulama", "n": n, "model": ad,
            "dogruluk": f"{d:.4f}", "standart_hata": f"{sh:.4f}", "pt_fp32_ile_tahmin_uyusma": f"{uyum:.4f}",
            "boyut_mb": f"{mb:.4f}" if ad in boyut else "",
            "oran_onnx_fp32": f"{boyut[ad] / boyut['onnx_fp32']:.4f}" if ad in boyut else "",
            "oran_tflite_fp32": f"{boyut[ad] / boyut['tflite_fp32']:.4f}" if ad in boyut else ""})
    print("kaydedildi:", csv_yolu)


if __name__ == "__main__":
    main()
