"""FP32 eğitim kaydından ONNX (FP32) üretir, eğitim sonrası INT8 nicemleme (PTQ) uygular, boyut ve
DOĞRULAMA kümesinde doğruluk raporlar. TEST kümesine dokunmaz.

Kullanım (proje kökünden):
  .venv\\Scripts\\python.exe kod\\int8_donustur.py --model sonuclar\\egitim\\mnv2B_s0_e100\\best.pt

Çıktılar (varsayılan): sonuclar/modeller/<kosu_adi>/{fp32.onnx, fp32_pre.onnx, int8_ptq.onnx, meta.json}
  (.onnx dosyaları git dışındadır); boyut/doğrulama özeti sonuclar/boyut.csv dosyasına eklenir.

Tasarım (rapora gerekçe):
- Format: QDQ (QuantizeLinear/DequantizeLinear). Ağırlıklar kanal başına (per-channel) ölçekli, INT8.
- Aktivasyon aralığı statik kalibrasyonla; kalibrasyon resimleri EĞİTİM kümesinden (test değil),
  sabit tohumla seçilir, indeks özeti kayda yazılır.
- Varsayılan: ağırlık QInt8, aktivasyon QInt8 (S8S8), MinMax kalibrasyon. Bunlar bir seçimdir;
  başka ayarlarla denemek için bayraklar var. Ayarlar doğrulama kümesine bakılarak seçilebilir,
  test kümesine bakılarak asla.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ortak  # noqa: E402

TIPLER = {"qint8": QuantType.QInt8, "quint8": QuantType.QUInt8}
YONTEMLER = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
             "percentile": CalibrationMethod.Percentile}


class Kalibrasyon(CalibrationDataReader):
    def __init__(self, x, girdi_adi, bs=50):
        self.x, self.ad, self.bs, self.k = x.numpy(), girdi_adi, bs, 0

    def get_next(self):
        if self.k >= len(self.x):
            return None
        b = self.x[self.k:self.k + self.bs]
        self.k += self.bs
        return {self.ad: b}

    def rewind(self):
        self.k = 0


def op_sayilari(yol):
    return dict(Counter(n.op_type for n in onnx.load(yol).graph.node))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="eğitim .pt dosyası (best.pt)")
    p.add_argument("--cikti", default="", help="çıktı klasörü (varsayılan sonuclar/modeller/<kosu_adi>)")
    p.add_argument("--kalibrasyon_sayisi", type=int, default=500)
    p.add_argument("--kalibrasyon_tohumu", type=int, default=0)
    p.add_argument("--agirlik_tipi", default="qint8", choices=list(TIPLER))
    p.add_argument("--aktivasyon_tipi", default="qint8", choices=list(TIPLER))
    p.add_argument("--kalibrasyon_yontemi", default="minmax", choices=list(YONTEMLER))
    p.add_argument("--kanal_basina_yok", action="store_true", help="kanal başına ölçeği kapat (tensör başına)")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--bolme_tohumu", type=int, default=0)
    p.add_argument("--deneme", action="store_true", help="sonuclar/boyut.csv dosyasına yazma (geliştirme)")
    a = p.parse_args()

    model_yolu = os.path.abspath(a.model)
    kosu_klasoru = os.path.dirname(model_yolu)
    kosu_adi = os.path.basename(kosu_klasoru)
    cikti = os.path.abspath(a.cikti) if a.cikti else os.path.join(ortak.KOK, "sonuclar", "modeller", kosu_adi)
    os.makedirs(cikti, exist_ok=True)
    fp32 = os.path.join(cikti, "fp32.onnx")
    fp32_pre = os.path.join(cikti, "fp32_pre.onnx")
    int8 = os.path.join(cikti, "int8_ptq.onnx")

    # 1) PyTorch modelini yükle, bölmeyi doğrula
    model, ck = ortak.pt_model_yukle(model_yolu, "cpu")
    ok = ortak.bolme_dogrula(kosu_klasoru, a.bolme_tohumu)
    if ok is False:
        sys.exit("HATA: bölme eğitimde kaydedilenle uyuşmuyor.")
    xt, yt, xv, yv, tr_idx, val_idx = ortak.egitim_ve_dogrulama(a.bolme_tohumu)
    print(f"model: {ortak.rel(model_yolu)} | epoch {ck['epoch']} | eğitim-sırasında doğrulama doğruluğu {ck['val_acc']:.4f}")

    # 2) ONNX (FP32) dışa aktarım
    t0 = time.time()
    ornek = torch.zeros(1, 3, 32, 32)
    torch.onnx.export(model, ornek, fp32, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=a.opset, do_constant_folding=True, dynamo=False)
    print(f"ONNX FP32 yazıldı ({time.time() - t0:.1f} s): {os.path.getsize(fp32) / 2**20:.2f} MB")

    # 3) PyTorch ile ONNX FP32 aynı sayıları üretiyor mu?
    sess32 = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"])
    x256 = xv[:256]
    fark = float(np.abs(ortak.pt_mantik(model, x256) - ortak.ort_mantik(sess32, x256)).max())
    print(f"PyTorch ↔ ONNX(FP32) en büyük mutlak logit farkı (256 doğrulama resmi): {fark:.2e}")

    # 4) Ön işleme (şekil çıkarımı + optimizasyon) ve kalibrasyon
    quant_pre_process(fp32, fp32_pre)
    girdi_adi = ort.InferenceSession(fp32_pre, providers=["CPUExecutionProvider"]).get_inputs()[0].name
    sec = np.random.RandomState(a.kalibrasyon_tohumu).choice(len(xt), a.kalibrasyon_sayisi, replace=False)
    kalib_idx = tr_idx[sec]  # resmi eğitim kümesindeki indeksler
    okuyucu = Kalibrasyon(xt[sec], girdi_adi)
    t0 = time.time()
    quantize_static(fp32_pre, int8, okuyucu, quant_format=QuantFormat.QDQ,
                    per_channel=not a.kanal_basina_yok,
                    weight_type=TIPLER[a.agirlik_tipi], activation_type=TIPLER[a.aktivasyon_tipi],
                    calibrate_method=YONTEMLER[a.kalibrasyon_yontemi])
    print(f"INT8 (PTQ) yazıldı ({time.time() - t0:.1f} s)")

    # 5) boyut
    b32, bpre, b8 = (os.path.getsize(f) for f in (fp32, fp32_pre, int8))
    oran = b8 / b32
    print(f"boyut: FP32 {b32 / 2**20:.3f} MB | FP32(ön işlenmiş) {bpre / 2**20:.3f} MB | "
          f"INT8 {b8 / 2**20:.3f} MB | INT8/FP32 = {oran:.3f}  (ölçüt: ≤ 0,30)")

    # 6) doğrulama kümesinde doğruluk (TEST DEĞİL) ve FP32↔INT8 tahmin uyuşması
    sess8 = ort.InferenceSession(int8, providers=["CPUExecutionProvider"])
    m32 = ortak.ort_mantik(sess32, xv)
    m8 = ortak.ort_mantik(sess8, xv)
    d32, n, sh = ortak.dogruluk(m32, yv.numpy())
    d8, _, _ = ortak.dogruluk(m8, yv.numpy())
    uyum = float((m32.argmax(1) == m8.argmax(1)).mean())
    print(f"doğrulama (n={n}): FP32(ONNX) {d32:.4f} | INT8 {d8:.4f} | fark {100 * (d32 - d8):+.2f} puan | "
          f"FP32↔INT8 tahmin uyuşması {uyum:.4f} | standart hata ≈ {sh:.4f}")
    ops8 = op_sayilari(int8)
    print("INT8 grafiğindeki işlemler:", {k: v for k, v in sorted(ops8.items())})

    meta = {
        "tarih": ortak.simdi(), "kaynak_model": ortak.rel(model_yolu), "kaynak_epoch": ck["epoch"],
        "argumanlar": vars(a),
        "boyut_bayt": {"fp32": b32, "fp32_on_islenmis": bpre, "int8": b8, "oran_int8_fp32": oran},
        "dogrulama": {"n": n, "fp32_onnx": d32, "int8": d8, "fark_puan": 100 * (d32 - d8),
                      "tahmin_uyusmasi": uyum, "standart_hata": sh},
        "pytorch_onnx_en_buyuk_logit_farki": fark,
        "kalibrasyon": {"sayi": a.kalibrasyon_sayisi, "tohum": a.kalibrasyon_tohumu,
                        "indeks_ozeti_sha256_16": hashlib.sha256(np.sort(kalib_idx).tobytes()).hexdigest()[:16],
                        "ilk10_indeks": kalib_idx[:10].tolist(), "kaynak": "resmi EĞİTİM kümesi (45 000'lik eğitim bölmesi)"},
        "sha256_16": {"fp32": ortak.sha256(fp32), "int8": ortak.sha256(int8)},
        "int8_islem_sayilari": ops8,
        "surumler": {"python": sys.version.split()[0], "torch": torch.__version__, "onnx": onnx.__version__,
                     "onnxruntime": ort.__version__, "numpy": np.__version__, "isletim_sistemi": platform.platform()},
        "betik": "kod/int8_donustur.py",
    }
    with open(os.path.join(cikti, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    if not a.deneme:
        ortak.csv_ekle(os.path.join(ortak.KOK, "sonuclar", "boyut.csv"), {
            "tarih": meta["tarih"], "kosu": kosu_adi, "kaynak_epoch": ck["epoch"],
            "fp32_onnx_mb": f"{b32 / 2**20:.4f}", "int8_onnx_mb": f"{b8 / 2**20:.4f}", "oran_int8_fp32": f"{oran:.4f}",
            "dogr_n": n, "dogr_fp32": f"{d32:.4f}", "dogr_int8": f"{d8:.4f}", "dogr_fark_puan": f"{100 * (d32 - d8):+.2f}",
            "tahmin_uyusmasi": f"{uyum:.4f}", "agirlik": a.agirlik_tipi, "aktivasyon": a.aktivasyon_tipi,
            "kalibrasyon": f"{a.kalibrasyon_yontemi}/{a.kalibrasyon_sayisi}/tohum{a.kalibrasyon_tohumu}",
            "kanal_basina": "hayir" if a.kanal_basina_yok else "evet"})
        print("kaydedildi: sonuclar/boyut.csv")
    print(f"çıktılar: {cikti}")


if __name__ == "__main__":
    main()
