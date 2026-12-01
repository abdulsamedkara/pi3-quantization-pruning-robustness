"""Bir modeli (.pt veya .onnx) temiz doğruluk için değerlendirir.

Kullanım (proje kökünden):
  # nihai değerlendirme, TEST kümesi (bir model dosyası için YALNIZCA BİR KEZ)
  .venv\\Scripts\\python.exe kod\\test_degerlendir.py --model sonuclar\\egitim\\mnv2B_s0_e100\\best.pt
  # geliştirme/denetim, DOĞRULAMA kümesi (tekrar serbest)
  .venv\\Scripts\\python.exe kod\\test_degerlendir.py --model <dosya> --kume val

Kurallar:
- Test kümesi için aynı model dosyası (içerik özeti SHA-256) ikinci kez değerlendirilmez;
  gerekirse --yine verilir ve kayıtta "tekrar" olarak işaretlenir.
- Sonuçlar sonuclar/test_dogruluk.csv (test) veya sonuclar/dogrulama_dogruluk.csv (val) dosyasına eklenir.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ortak  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help=".pt (eğitim kaydı) veya .onnx")
    p.add_argument("--kume", default="test", choices=["test", "val"])
    p.add_argument("--bolme_tohumu", type=int, default=0)
    p.add_argument("--yine", action="store_true", help="test kümesinde aynı model dosyasını tekrar değerlendir")
    p.add_argument("--not", dest="notlar", default="")
    a = p.parse_args()

    yol = os.path.abspath(a.model)
    if not os.path.exists(yol):
        sys.exit(f"HATA: model yok: {yol}")
    ozet = ortak.sha256(yol)
    csv_yolu = os.path.join(ortak.KOK, "sonuclar",
                            "test_dogruluk.csv" if a.kume == "test" else "dogrulama_dogruluk.csv")

    tekrar = False
    if a.kume == "test" and os.path.exists(csv_yolu):
        with open(csv_yolu, newline="", encoding="utf-8") as f:
            onceki = [r for r in csv.DictReader(f) if r["model_sha256_16"] == ozet]
        if onceki and not a.yine:
            sys.exit(f"DURDUM: bu model dosyası ({ortak.rel(yol)}) test kümesinde zaten değerlendirildi "
                     f"({onceki[0]['tarih']}). Tekrar gerekiyorsa --yine verin; kayıtta 'tekrar' yazılır.")
        tekrar = bool(onceki)

    if a.kume == "test":
        x, y = ortak.test_kumesi()
    else:
        _, _, x, y, _, _ = ortak.egitim_ve_dogrulama(a.bolme_tohumu)
        kosu = os.path.dirname(yol)
        ok = ortak.bolme_dogrula(kosu, a.bolme_tohumu)
        if ok is False:
            sys.exit("HATA: doğrulama bölmesi eğitimde kaydedilenle uyuşmuyor (bolme_tohumu?).")
    y = y.numpy()

    ek = {"checkpoint_epoch": "", "egitim_dogrulama_dogr": ""}  # sütunlar her satırda sabit
    if yol.endswith(".pt"):
        aygit = "cuda" if torch.cuda.is_available() else "cpu"
        model, ck = ortak.pt_model_yukle(yol, aygit)
        mantik = ortak.pt_mantik(model, x, aygit)
        ek = {"checkpoint_epoch": ck["epoch"], "egitim_dogrulama_dogr": f"{ck['val_acc']:.4f}"}
        calisma = f"pytorch {torch.__version__} ({aygit})"
        bicim = "pt_fp32"
    elif yol.endswith(".onnx"):
        import onnxruntime as ort
        sess = ortak.ort_oturumu(yol)
        mantik = ortak.ort_mantik(sess, x)
        calisma = f"onnxruntime {ort.__version__} (CPU)"
        bicim = "onnx"
    else:
        sys.exit("HATA: yalnızca .pt veya .onnx desteklenir")

    d, n, sh = ortak.dogruluk(mantik, y)
    print(f"{a.kume}: doğruluk = {d:.4f}  ({int(round(d * n))}/{n})  standart hata ≈ {sh:.4f}")
    satir = {"tarih": ortak.simdi(), "model": ortak.rel(yol), "model_sha256_16": ozet, "bicim": bicim,
             "kume": a.kume, "n": n, "dogruluk": f"{d:.4f}", "standart_hata": f"{sh:.4f}",
             "calisma_zamani": calisma, "tekrar": "evet" if tekrar else "", "notlar": a.notlar}
    satir.update(ek)
    ortak.csv_ekle(csv_yolu, satir)
    print(f"kaydedildi: {ortak.rel(csv_yolu)}")


if __name__ == "__main__":
    main()
