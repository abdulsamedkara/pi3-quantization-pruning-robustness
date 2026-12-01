"""Ortak yardımcılar: veri bölmesi, test kümesi, model yükleme, ONNX çıkarım, CSV kaydı.

Not: Bölme mantığı kod/egitim.py'deki veri_yukle ile BİREBİR aynı olmalıdır
(np.random.RandomState(bolme_tohumu).permutation(50000); ilk 5000 doğrulama).
`bolme_dogrula` bunu eğitim koşusunun config.json dosyasındaki indekslerle karşılaştırır.
"""
import csv
import hashlib
import json
import math
import os
import sys
from datetime import datetime

import numpy as np
import torch
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeller import mobilenetv2_cifar  # noqa: E402

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI = os.path.join(KOK, "veri")


def _uint8_to_float(arr):
    """N,32,32,3 uint8 -> N,3,32,32 float32 (0-1)."""
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().float().div_(255)


def bolme_indeksleri(bolme_tohumu=0):
    idx = np.random.RandomState(bolme_tohumu).permutation(50000)
    return idx[5000:], idx[:5000]  # (egitim_idx, dogrulama_idx)


def egitim_ve_dogrulama(bolme_tohumu=0):
    """Resmi EĞİTİM kümesinden (50 000) döner: (x_egitim, y_egitim, x_dogr, y_dogr, tr_idx, val_idx)."""
    tr = torchvision.datasets.CIFAR10(VERI, train=True, download=False)
    x = _uint8_to_float(tr.data)
    y = torch.tensor(tr.targets, dtype=torch.long)
    tr_idx, val_idx = bolme_indeksleri(bolme_tohumu)
    return x[tr_idx], y[tr_idx], x[val_idx], y[val_idx], tr_idx, val_idx


def test_kumesi():
    """Resmi TEST kümesi (10 000). Yalnızca nihai değerlendirmelerde çağrılmalıdır."""
    te = torchvision.datasets.CIFAR10(VERI, train=False, download=False)
    return _uint8_to_float(te.data), torch.tensor(te.targets, dtype=torch.long)


def bolme_dogrula(kosu_klasoru, bolme_tohumu=0):
    """Betiğin bölmesi, eğitimde kaydedilen bölmeyle aynı mı? (config.json ilk 5 indeks)"""
    yol = os.path.join(kosu_klasoru, "config.json")
    if not os.path.exists(yol):
        return None
    with open(yol, encoding="utf-8") as f:
        cfg = json.load(f)
    tr_idx, val_idx = bolme_indeksleri(bolme_tohumu)
    return (cfg.get("bolme_tr_idx_ilk5") == tr_idx[:5].tolist()
            and cfg.get("bolme_val_idx_ilk5") == val_idx[:5].tolist())


def pt_model_yukle(yol, aygit="cpu"):
    """eğitim .pt dosyasından modeli kurar ve eval moduna alır. (model, ckpt) döner."""
    ck = torch.load(yol, map_location="cpu", weights_only=True)
    m = mobilenetv2_cifar(ck["mean"], ck["std"], ck["varyant"])
    m.load_state_dict(ck["state_dict"])
    return m.to(aygit).eval(), ck


def ort_oturumu(onnx_yolu, is_parcacigi=0):
    import onnxruntime as ort
    so = ort.SessionOptions()
    if is_parcacigi:
        so.intra_op_num_threads = is_parcacigi
    return ort.InferenceSession(onnx_yolu, so, providers=["CPUExecutionProvider"])


def ort_mantik(sess, x, bs=500):
    """x: torch tensor N,3,32,32 (0-1). ONNX modelinden logitleri numpy olarak döner."""
    ad = sess.get_inputs()[0].name
    cikis = []
    xn = x.numpy()
    for k in range(0, len(xn), bs):
        cikis.append(sess.run(None, {ad: xn[k:k + bs]})[0])
    return np.concatenate(cikis)


@torch.no_grad()
def pt_mantik(model, x, aygit="cpu", bs=500):
    cikis = []
    for k in range(0, len(x), bs):
        cikis.append(model(x[k:k + bs].to(aygit)).float().cpu())
    return torch.cat(cikis).numpy()


def dogruluk(mantik, y):
    p = float((np.argmax(mantik, axis=1) == np.asarray(y)).mean())
    n = len(y)
    return p, n, math.sqrt(p * (1 - p) / n)  # standart hata (Bölüm 3'teki formül)


def sha256(yol, kisa=16):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()[:kisa]


def csv_ekle(yol, satir):
    """sözlüğü CSV'ye ekler; dosya yoksa başlık yazar. Sütunlar ilk yazımdaki gibi sabit kalır."""
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    var = os.path.exists(yol)
    if var:
        with open(yol, newline="", encoding="utf-8") as f:
            sutunlar = next(csv.reader(f))
        eksik = set(satir) - set(sutunlar)
        if eksik:
            sys.exit(f"HATA: {yol} sütunları {sorted(eksik)} içermiyor; yeni dosya adı kullanın.")
    else:
        sutunlar = list(satir)
    with open(yol, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sutunlar)
        if not var:
            w.writeheader()
        w.writerow({k: satir.get(k, "") for k in sutunlar})


def simdi():
    return datetime.now().isoformat(timespec="seconds")


def rel(yol):
    """Depo köküne göreli yol; başka sürücüdeyse (göreli yol kurulamaz) mutlak yolu döndürür."""
    try:
        return os.path.relpath(yol, KOK).replace("\\", "/")
    except ValueError:
        return str(yol).replace("\\", "/")
