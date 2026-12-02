"""Saldırı çekirdeği ve değerlendirme komutu için testler. Test kümesine dokunmaz (yalnızca doğrulama bölmesi)."""
import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import TensorProto, helper

KOD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KOK = os.path.dirname(KOD)
sys.path.insert(0, KOD)

import ortak  # noqa: E402
import saldiri_ortak as so  # noqa: E402
from test_temel import _sahte_kayit  # noqa: E402


class YuvarlaSteTesti(unittest.TestCase):
    def test_ileri_yuvarlar_geri_kimlik(self):
        x = torch.tensor([0.4, 0.5, 1.5, 2.6, -0.5], requires_grad=True)
        y = so.yuvarla_ste(x)
        self.assertTrue(torch.equal(y.detach(), torch.round(x.detach())))  # yarıya-çifte: 0, 2, -0
        y.sum().backward()
        self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))


class KenarKaybiTesti(unittest.TestCase):
    def test_deger(self):
        m = np.array([[3.0, 1.0, 0.0], [0.0, 2.0, 5.0]])
        np.testing.assert_allclose(so.kenar_kaybi(m, np.array([0, 1])), [2.0, -3.0])

    def test_p_secim_azalir(self):
        degerler = [so.p_secim(0.05, i, 1000) for i in range(0, 1000, 50)]
        self.assertTrue(all(b <= a for a, b in zip(degerler, degerler[1:])))


class PgdTesti(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                   nn.Linear(4, 10)).eval()
        self.x = torch.rand(64, 3, 8, 8)
        self.y = self.model(self.x).argmax(1)  # model başlangıçta %100 "doğru"

    def test_sinirlar(self):
        eps = 0.05
        xa = so.pgd(self.model, self.x, self.y, eps, alpha=2.5 * eps / 10, adim=10)
        self.assertLessEqual(float((xa - self.x).abs().max()), eps + 1e-6)
        self.assertGreaterEqual(float(xa.min()), 0.0)
        self.assertLessEqual(float(xa.max()), 1.0)

    def test_kaybi_artirir_ve_yanilitir(self):
        eps = 0.2
        xa = so.pgd(self.model, self.x, self.y, eps, alpha=2.5 * eps / 20, adim=20)
        kayip = lambda z: float(nn.functional.cross_entropy(self.model(z), self.y).detach())  # noqa: E731
        self.assertGreater(kayip(xa), kayip(self.x))
        self.assertLess(float((self.model(xa).argmax(1) == self.y).float().mean()), 1.0)

    def test_tohumla_tekrarlanir(self):
        g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
        a = so.pgd(self.model, self.x, self.y, 0.05, 0.01, 5, uretec=g1)
        b = so.pgd(self.model, self.x, self.y, 0.05, 0.01, 5, uretec=g2)
        self.assertTrue(torch.equal(a, b))

    def test_fgsm_tek_adim_eps_kadar(self):
        xa = so.fgsm(self.model, self.x, self.y, 0.03)
        fark = (xa - self.x).abs()
        self.assertLessEqual(float(fark.max()), 0.03 + 1e-6)
        self.assertGreater(float(fark.max()), 0.0)

    def test_restart_en_az_kadar_iyi(self):
        eps = 0.1
        d1 = float((self.model(so.pgd(self.model, self.x, self.y, eps, 0.01, 5, restart=1,
                                      uretec=torch.Generator().manual_seed(0))).argmax(1) == self.y).float().mean())
        d3 = float((self.model(so.pgd(self.model, self.x, self.y, eps, 0.01, 5, restart=3,
                                      uretec=torch.Generator().manual_seed(0))).argmax(1) == self.y).float().mean())
        self.assertLessEqual(d3, d1 + 1e-9)


class KareSaldirisiTesti(unittest.TestCase):
    def test_sinirlar_ve_marj_azalir(self):
        rng = np.random.RandomState(0)
        w = rng.randn(3 * 8 * 8, 10).astype(np.float32)
        fn = lambda a: a.reshape(len(a), -1) @ w  # noqa: E731
        x = rng.rand(40, 3, 8, 8).astype(np.float32)
        y = fn(x).argmax(1)
        eps = 0.1
        xa = so.kare_saldirisi(fn, x, y, eps, n_sorgu=60, rng=np.random.RandomState(1))
        self.assertEqual(xa.shape, x.shape)
        self.assertLessEqual(float(np.abs(xa - x).max()), eps + 1e-6)
        self.assertGreaterEqual(float(xa.min()), 0.0)
        self.assertLessEqual(float(xa.max()), 1.0)
        self.assertLessEqual(float((fn(xa).argmax(1) == y).mean()), 1.0)
        # başlangıç (yalnızca dikey çizgi) sürümüne göre kenar kaybı ortalaması azalmış olmalı
        x0 = so.kare_saldirisi(fn, x, y, eps, n_sorgu=0, rng=np.random.RandomState(1))
        self.assertLessEqual(float(so.kenar_kaybi(fn(xa), y).mean()), float(so.kenar_kaybi(fn(x0), y).mean()) + 1e-6)


class DesteklenmeyenDugumTesti(unittest.TestCase):
    def test_hata_verir(self):
        girdi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
        cikti = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
        g = helper.make_graph([helper.make_node("Softmax", ["x"], ["y"])], "g", [girdi], [cikti])
        with tempfile.TemporaryDirectory() as t:
            yol = os.path.join(t, "m.onnx")
            onnx.save(helper.make_model(g), yol)
            with self.assertRaises(NotImplementedError):
                so.QDQModel(yol)

    def test_gecersiz_ste(self):
        with self.assertRaises(ValueError):
            so.QDQModel.__new__(so.QDQModel).__init__("yok.onnx", ste="x")


class QdqVeKomutTesti(unittest.TestCase):
    """Rastgele başlatılmış MobileNetV2 -> INT8; yorumlayıcı gerçek INT8 ile karşılaştırılır; komut uçtan uca."""

    @classmethod
    def setUpClass(cls):
        if not os.path.isdir(os.path.join(KOK, "veri", "cifar-10-batches-py")):
            raise unittest.SkipTest("CIFAR-10 veri/ altında yok")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.model, cls.pt = _sahte_kayit(os.path.join(cls.tmp.name, "kosu"))
        cls.cikti = os.path.join(cls.tmp.name, "cikti")
        env = dict(os.environ, PYTHONUTF8="1")
        r = subprocess.run([sys.executable, os.path.join(KOD, "int8_donustur.py"), "--model", cls.pt, "--cikti",
                            cls.cikti, "--kalibrasyon_sayisi", "50", "--deneme"], capture_output=True, text=True,
                           env=env, encoding="utf-8", errors="replace")
        if r.returncode:
            raise RuntimeError(r.stderr[-800:])
        cls.int8 = os.path.join(cls.cikti, "int8_ptq.onnx")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_benzetim_gercek_int8_yakin(self):
        _, _, xv, _, _, _ = ortak.egitim_ve_dogrulama(0)
        x = xv[:128]
        gercek = ortak.ort_mantik(ortak.ort_oturumu(self.int8), x)
        for ste in ("kirpilmis", "kimlik"):
            with torch.no_grad():
                sim = so.QDQModel(self.int8, ste=ste)(x).numpy()
            fark = np.abs(sim - gercek)
            self.assertLess(float(fark.mean()), 0.1, ste)
            self.assertLess(float(fark.max()), 1.0, ste)

    def test_gradyan_akar(self):
        _, _, xv, _, _, _ = ortak.egitim_ve_dogrulama(0)
        x = xv[:4].clone().requires_grad_(True)
        so.QDQModel(self.int8)(x).sum().backward()
        self.assertGreater(float(x.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_komut_uctan_uca(self):
        cikti = os.path.join(self.tmp.name, "saldiri_cikti")
        r = subprocess.run([sys.executable, os.path.join(KOD, "saldiri_degerlendir.py"), "--pt", self.pt, "--int8",
                            self.int8, "--kume", "val", "--n", "40", "--eps", "2,8", "--adim", "3", "--fgsm",
                            "--kontrol_gradyansiz", "--kare_n", "20", "--kare_sorgu", "5", "--kare_eps", "8",
                            "--cihaz", "cpu", "--batch", "20", "--cikti", cikti],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONUTF8="1"),
                           encoding="utf-8", errors="replace")
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-800:])
        with open(os.path.join(cikti, "saldiri_sonuclari.csv"), newline="", encoding="utf-8") as f:
            satirlar = list(csv.DictReader(f))
        self.assertTrue(satirlar)
        self.assertTrue(all(s["kume"] == "val" for s in satirlar))
        self.assertTrue({"temiz", "fgsm", "pgd", "kare"} <= {s["saldiri"] for s in satirlar})
        for s in satirlar:
            self.assertTrue(0.0 <= float(s["dogruluk"]) <= 1.0)
        metalar = [f for f in os.listdir(os.path.join(cikti, "saldiri")) if f.endswith("_meta.json")]
        with open(os.path.join(cikti, "saldiri", metalar[0]), encoding="utf-8") as f:
            meta = json.load(f)
        self.assertIn("benzetim_gercek_int8", meta["dogrulamalar"])
        self.assertTrue(meta["saglik"])


if __name__ == "__main__":
    unittest.main()
