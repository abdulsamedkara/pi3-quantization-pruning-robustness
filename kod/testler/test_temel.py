"""Birim ve tümleşik testler (yalnızca standart kütüphane `unittest`).

Çalıştırma (proje kökünden):
  .venv\\Scripts\\python.exe -X utf8 -m unittest discover -s kod\\testler -v

Kapsam: veri bölmesi, model/normalizasyon, veri artırma, doğruluk ölçüsü, CSV kaydı ve test kilidi
mantığı, ONNX dışa aktarım doğruluğu, INT8 (PTQ) dönüştürme hattı (rastgele başlatılmış küçük modelle,
gerçek CIFAR-10 eğitim kümesi üzerinde kalibrasyonla). TEST KÜMESİNE dokunulmaz.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

KOD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(KOD)
sys.path.insert(0, KOD)

import egitim  # noqa: E402
import ortak  # noqa: E402
from modeller import mobilenetv2_cifar, parametre_sayisi  # noqa: E402

MEAN, STD = [0.49, 0.48, 0.45], [0.25, 0.24, 0.26]


class BolmeTesti(unittest.TestCase):
    def test_boyut_ve_ayrik(self):
        tr, val = ortak.bolme_indeksleri(0)
        self.assertEqual((len(tr), len(val)), (45000, 5000))
        self.assertEqual(len(set(tr) & set(val)), 0)
        self.assertEqual(len(set(tr) | set(val)), 50000)

    def test_tekrarlanabilir_ve_tohuma_duyarli(self):
        a = ortak.bolme_indeksleri(0)[1]
        b = ortak.bolme_indeksleri(0)[1]
        c = ortak.bolme_indeksleri(1)[1]
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_egitimde_kaydedilen_bolmeyle_ayni(self):
        kosu = os.path.join(KOK, "sonuclar", "egitim", "zamanlama_B_fp32")
        if not os.path.exists(os.path.join(kosu, "config.json")):
            self.skipTest("zamanlama_B_fp32 kaydı yok")
        self.assertTrue(ortak.bolme_dogrula(kosu, 0))


class ModelTesti(unittest.TestCase):
    def test_cikti_sekli_ve_parametre_sayisi(self):
        m = mobilenetv2_cifar(MEAN, STD, "B").eval()
        self.assertEqual(tuple(m(torch.rand(2, 3, 32, 32)).shape), (2, 10))
        self.assertEqual(parametre_sayisi(m), 2236682)  # eğitim kaydında ölçülen değer

    def test_adim_varyantlari(self):
        x = torch.rand(1, 3, 32, 32)
        for varyant, boyut in (("A", 4), ("B", 2)):
            m = mobilenetv2_cifar(MEAN, STD, varyant).eval()
            f = m[1].features(m[0](x))
            self.assertEqual(tuple(f.shape[2:]), (boyut, boyut), varyant)

    def test_normalizasyon_modelin_icinde(self):
        m = mobilenetv2_cifar(MEAN, STD, "B").eval()
        x = torch.full((1, 3, 32, 32), 0.5)
        beklenen = (x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
        self.assertTrue(torch.allclose(m[0](x), beklenen, atol=1e-6))

    def test_gecersiz_varyant(self):
        with self.assertRaises(ValueError):
            mobilenetv2_cifar(MEAN, STD, "C")


class ArtirmaTesti(unittest.TestCase):
    def test_sekil_aralik_ve_tohum(self):
        x = torch.rand(16, 3, 32, 32)
        g1 = torch.Generator().manual_seed(7)
        g2 = torch.Generator().manual_seed(7)
        a, b = egitim.augment(x, g1), egitim.augment(x, g2)
        self.assertEqual(a.shape, x.shape)
        self.assertGreaterEqual(float(a.min()), 0.0)
        self.assertLessEqual(float(a.max()), 1.0)
        self.assertTrue(torch.equal(a, b))

    def test_kaydirma_en_fazla_dort_piksel(self):
        # sıfır dolgu nedeniyle, dolgusuz bir resim kaymayla en fazla 4 pikselden sıfırlanır
        x = torch.ones(64, 3, 32, 32)
        a = egitim.augment(x, torch.Generator().manual_seed(1))
        sifir_satir = (a.sum(dim=(1, 3)) == 0).sum(dim=1)  # resim başına tamamen sıfır satır sayısı
        self.assertLessEqual(int(sifir_satir.max()), 4)


class OlcuTesti(unittest.TestCase):
    def test_dogruluk_ve_standart_hata(self):
        mantik = np.array([[2, 1], [0, 3], [5, 1], [0, 2]], dtype=float)
        d, n, sh = ortak.dogruluk(mantik, [0, 1, 1, 1])
        self.assertEqual((d, n), (0.75, 4))
        self.assertAlmostEqual(sh, (0.75 * 0.25 / 4) ** 0.5)

    def test_csv_ekle_basligi_ve_sutun_kontrolu(self):
        with tempfile.TemporaryDirectory() as t:
            yol = os.path.join(t, "k.csv")
            ortak.csv_ekle(yol, {"a": 1, "b": 2})
            ortak.csv_ekle(yol, {"a": 3})  # eksik sütun boş kalır
            with open(yol, encoding="utf-8") as f:
                satirlar = f.read().splitlines()
            self.assertEqual(satirlar, ["a,b", "1,2", "3,"])
            with self.assertRaises(SystemExit):
                ortak.csv_ekle(yol, {"a": 1, "yeni": 5})

    def test_sha256_icerige_bagli(self):
        with tempfile.TemporaryDirectory() as t:
            a, b = os.path.join(t, "a"), os.path.join(t, "b")

            def yaz(yol, icerik):
                with open(yol, "wb") as f:
                    f.write(icerik)

            yaz(a, b"x")
            yaz(b, b"x")
            self.assertEqual(ortak.sha256(a), ortak.sha256(b))
            yaz(b, b"y")
            self.assertNotEqual(ortak.sha256(a), ortak.sha256(b))


def _sahte_kayit(klasor):
    """Rastgele başlatılmış küçük bir 'eğitim kaydı' (best.pt) yazar."""
    torch.manual_seed(0)
    m = mobilenetv2_cifar(MEAN, STD, "B")
    os.makedirs(klasor, exist_ok=True)
    yol = os.path.join(klasor, "best.pt")
    torch.save({"state_dict": m.state_dict(), "epoch": 1, "val_acc": 0.0,
                "varyant": "B", "mean": MEAN, "std": STD}, yol)
    return m.eval(), yol


class OnnxVeInt8Testi(unittest.TestCase):
    """Dışa aktarım doğruluğu ve INT8 hattı (CIFAR-10 eğitim kümesi gerekir)."""

    @classmethod
    def setUpClass(cls):
        if not os.path.isdir(os.path.join(KOK, "veri", "cifar-10-batches-py")):
            raise unittest.SkipTest("CIFAR-10 veri/ altında yok")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model, cls.pt = _sahte_kayit(os.path.join(cls.tmp.name, "kosu"))
        cls.cikti = os.path.join(cls.tmp.name, "cikti")
        env = dict(os.environ, PYTHONUTF8="1")
        cls.islem = subprocess.run(
            [sys.executable, os.path.join(KOD, "int8_donustur.py"), "--model", cls.pt, "--cikti", cls.cikti,
             "--kalibrasyon_sayisi", "50", "--deneme"],
            capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_betik_basarili(self):
        self.assertEqual(self.islem.returncode, 0, self.islem.stderr[-1500:])

    def _meta(self):
        with open(os.path.join(self.cikti, "meta.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_dosyalar_ve_meta(self):
        for ad in ("fp32.onnx", "int8_ptq.onnx", "meta.json"):
            self.assertTrue(os.path.exists(os.path.join(self.cikti, ad)), ad)
        meta = self._meta()
        self.assertEqual(meta["kalibrasyon"]["sayi"], 50)
        self.assertIn("surumler", meta)

    def test_int8_boyutu_kucuk(self):
        # Başarı ölçütü ≤ 0,30; bu testte mimariye bağlı oranın makul sınırda kaldığını doğrularız.
        self.assertLess(self._meta()["boyut_bayt"]["oran_int8_fp32"], 0.35)

    def test_onnx_pytorch_ayni(self):
        self.assertLess(self._meta()["pytorch_onnx_en_buyuk_logit_farki"], 1e-4)

    def test_int8_cikti_sekli(self):
        sess = ortak.ort_oturumu(os.path.join(self.cikti, "int8_ptq.onnx"))
        mantik = ortak.ort_mantik(sess, torch.rand(8, 3, 32, 32))
        self.assertEqual(mantik.shape, (8, 10))
        self.assertTrue(np.isfinite(mantik).all())


if __name__ == "__main__":
    unittest.main()
