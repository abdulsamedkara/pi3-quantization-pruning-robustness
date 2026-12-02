"""FP32 ONNX modelinden FP32 ve INT8 (TensorFlow eğitim sonrası tam tamsayı nicemleme) .tflite üretir.

Bu betik ANA ortamda (.venv) çalışır; dönüştürme için ayrı ortamdaki (.venv-tflite) onnx2tf + TensorFlow'u çağırır.
(Google'ın litert-torch aracı Windows'ta çalışmaz; ONNX -> TF -> TFLite yolu kullanılır.)

Kullanım (proje kökünden):
  .venv\\Scripts\\python.exe kod\\tflite\\tflite_donustur.py --pt sonuclar\\egitim\\mnv2B_s0_e100\\best.pt

Çıktılar (varsayılan): sonuclar/modeller/<kosu_adi>/tflite/{tflite_fp32.tflite, tflite_int8.tflite, meta.json}
Not: INT8 .tflite, ONNX Runtime INT8'inden FARKLI bir nicemleme hattından gelir (farklı kalibrasyon ve yuvarlama);
aynı FP32 ağırlıklardan üretilir. İki hattın doğruluğu ayrı ölçülür (kod/tflite/tflite_dogrula.py).
Kalibrasyon resimleri EĞİTİM kümesinden (test değil), int8_donustur.py ile aynı tohum ve sayıyla seçilir.
Girdi NHWC (1,32,32,3) olur; normalizasyon modelin içindedir (kalibrasyonda ortalama 0, std 1).
"""
import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ortak  # noqa: E402

TFLITE_VENV = os.path.join(ortak.KOK, ".venv-tflite")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pt", required=True, help="eğitim kaydı (best.pt); ağırlıklar ve kalibrasyon bölmesi buradan")
    p.add_argument("--cikti", default="", help="çıktı klasörü (varsayılan sonuclar/modeller/<kosu>/tflite)")
    p.add_argument("--kalibrasyon_sayisi", type=int, default=500)
    p.add_argument("--kalibrasyon_tohumu", type=int, default=0)
    p.add_argument("--bolme_tohumu", type=int, default=0)
    p.add_argument("--arka_uc", default="tf_converter", choices=["tf_converter", "flatbuffer_direct"],
                   help="onnx2tf TFLite arka ucu; flatbuffer_direct bu model için tam tamsayı nicemlemede başarısız oldu")
    a = p.parse_args()

    kosu = os.path.basename(os.path.dirname(os.path.abspath(a.pt)))
    cikti = os.path.abspath(a.cikti) if a.cikti else os.path.join(ortak.KOK, "sonuclar", "modeller", kosu, "tflite")
    os.makedirs(cikti, exist_ok=True)
    exe = os.path.join(TFLITE_VENV, "Scripts", "onnx2tf.exe")
    if not os.path.exists(exe):
        sys.exit(f"HATA: {exe} yok; .venv-tflite kurulu mu?")

    xt, _, _, _, tr_idx, _ = ortak.egitim_ve_dogrulama(a.bolme_tohumu)
    sec = np.random.RandomState(a.kalibrasyon_tohumu).choice(len(xt), a.kalibrasyon_sayisi, replace=False)
    kalib = np.ascontiguousarray(xt[sec].numpy().transpose(0, 2, 3, 1), dtype=np.float32)  # NHWC
    gecici = tempfile.mkdtemp()
    kalib_yol = os.path.join(gecici, "kalibrasyon_nhwc.npy")
    np.save(kalib_yol, kalib)
    uretim = os.path.join(gecici, "onnx2tf_cikti")

    # TFLite için SABİT batch=1 ONNX (dinamik batch'li fp32.onnx, onnx2tf'te katman düzeni hatası verdi)
    import torch
    model, _ = ortak.pt_model_yukle(os.path.abspath(a.pt), "cpu")
    onnx_yol = os.path.join(gecici, "statik_batch1.onnx")
    torch.onnx.export(model, torch.zeros(1, 3, 32, 32), onnx_yol, input_names=["input"], output_names=["logits"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    onnx_sha = ortak.sha256(onnx_yol)

    env = dict(os.environ, PYTHONUTF8="1", TF_CPP_MIN_LOG_LEVEL="3", TF_ENABLE_ONEDNN_OPTS="0")
    # -nuo: onnx-simplifier kapalı (açıkken MobileNetV2'de katman düzeni hatası alındı)
    komut = [exe, "-i", onnx_yol, "-o", uretim, "-tb", a.arka_uc, "-nuo", "-oiqt", "-qt",
             "per-channel", "-cind", "input", kalib_yol, "[0.0]", "[1.0]"]
    print("onnx2tf çalışıyor (birkaç dakika sürebilir)...")
    r = subprocess.run(komut, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    ham = os.path.join(cikti, "onnx2tf_ham_cikti.txt")
    ham_metin = "# komut: " + " ".join(komut) + "\n" + r.stdout + "\n" + r.stderr
    ham_metin = ham_metin.replace(gecici, "<gecici>")  # kişisel yerel yol izi bırakma
    with open(ham, "w", encoding="utf-8") as f:
        f.write(ham_metin)
    if r.returncode:
        sys.exit(f"HATA: onnx2tf başarısız (ham çıktı: {ham})\n" + (r.stdout + r.stderr)[-1500:])

    def bul(desen):
        bulunan = glob.glob(os.path.join(uretim, desen))
        if len(bulunan) != 1:
            sys.exit(f"HATA: {desen} için {len(bulunan)} dosya bulundu: {os.listdir(uretim)}")
        return bulunan[0]

    fp32 = bul("statik_batch1_float32.tflite")
    # float girdi/çıktılı tam tamsayı nicemleme (ara işlemler INT8); 'full_integer_quant' (INT8 girdi/çıktı) değil
    int8 = bul("statik_batch1_integer_quant.tflite")
    shutil.copy(fp32, os.path.join(cikti, "tflite_fp32.tflite"))
    shutil.copy(int8, os.path.join(cikti, "tflite_int8.tflite"))
    shutil.rmtree(gecici, ignore_errors=True)

    sv = subprocess.run([os.path.join(TFLITE_VENV, "Scripts", "python.exe"), "-c",
                         "import importlib.metadata as m; print(m.version('tensorflow'), m.version('onnx2tf'))"],
                        capture_output=True, text=True, env=env).stdout.split()
    b32, b8 = (os.path.getsize(os.path.join(cikti, f"tflite_{k}.tflite")) for k in ("fp32", "int8"))
    meta = {"tarih": ortak.simdi(), "kaynak_pt": ortak.rel(os.path.abspath(a.pt)),
            "kaynak_pt_sha256_16": ortak.sha256(os.path.abspath(a.pt)),
            "ara_onnx": "sabit batch=1, opset 17 (geçici dosya; sha256_16 " + onnx_sha + ")",
            "boyut_bayt": {"fp32": b32, "int8": b8, "oran_int8_fp32": b8 / b32},
            "sha256_16": {"fp32": ortak.sha256(os.path.join(cikti, "tflite_fp32.tflite")),
                          "int8": ortak.sha256(os.path.join(cikti, "tflite_int8.tflite"))},
            "kalibrasyon": {"sayi": a.kalibrasyon_sayisi, "tohum": a.kalibrasyon_tohumu,
                            "ilk10_indeks": tr_idx[sec][:10].tolist(), "kaynak": "resmi EĞİTİM kümesi (45 000'lik bölme)",
                            "nicemleme": "onnx2tf -oiqt (TensorFlow tam tamsayı), kanal başına, float girdi/çıktı"},
            "surumler": {"tensorflow": sv[0] if sv else "", "onnx2tf": sv[1] if len(sv) > 1 else "",
                         "python": sys.version.split()[0], "isletim_sistemi": platform.platform()},
            "komut": " ".join(komut[1:]).replace(kalib_yol, "<kalibrasyon_nhwc.npy>").replace(uretim, "<cikti>")
            .replace(onnx_yol, "<statik_batch1.onnx>"),
            "betik": "kod/tflite/tflite_donustur.py", "argumanlar": vars(a)}
    with open(os.path.join(cikti, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"tflite_fp32: {b32 / 2**20:.3f} MB | tflite_int8: {b8 / 2**20:.3f} MB | oran {b8 / b32:.3f}")
    print("çıktılar:", cikti)


if __name__ == "__main__":
    main()
