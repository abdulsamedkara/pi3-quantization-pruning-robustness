"""Pi ölçüm betikleri için testler (Pi gerekmez; vcgencmd yokken laptopta çalışır)."""
import csv
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

KOD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(KOD, "pi"))

import olcum_gecikme as og  # noqa: E402
import ozetle  # noqa: E402


class TurDegerlendirTesti(unittest.TestCase):
    def test_temiz(self):
        self.assertEqual(og.tur_degerlendir(0x0, 0x0, 0), (True, 0, ""))

    def test_anlik_bayrak_gecersiz(self):
        gecerli, _, neden = og.tur_degerlendir(0x0, 0x5, 0)
        self.assertFalse(gecerli)
        self.assertIn("anlik_bayrak", neden)

    def test_yeni_yapiskan_bit_gecersiz_sonra_baz_guncellenir(self):
        gecerli, baz, neden = og.tur_degerlendir(0x0, 0x40000, 0)
        self.assertFalse(gecerli)
        self.assertIn("yeni_yapiskan", neden)
        # aynı bit sonraki turda 'yeni' sayılmaz
        gecerli2, _, _ = og.tur_degerlendir(0x40000, 0x40000, baz)
        self.assertTrue(gecerli2)

    def test_eski_yapiskan_bit_gecerli(self):
        # açılışta zaten olmuş olaylar (baz) tur geçerliliğini bozmaz
        self.assertTrue(og.tur_degerlendir(0x50000, 0x50000, 0x50000)[0])

    def test_bilinmeyen_kisma(self):
        gecerli, _, neden = og.tur_degerlendir(-1, -1, 0)
        self.assertTrue(gecerli)
        self.assertEqual(neden, "kisma_bilinmiyor")


class SiraTesti(unittest.TestCase):
    def test_permutasyon_ve_tekrarlanabilirlik(self):
        e = ["fp32", "int8"]
        a = og.karisik_sira(e, 0, 3)
        self.assertEqual(sorted(a), sorted(e))
        self.assertEqual(a, og.karisik_sira(e, 0, 3))

    def test_turlar_arasi_sira_degisir(self):
        e = ["a", "b", "c", "d"]
        siralar = {tuple(og.karisik_sira(e, 0, t)) for t in range(1, 15)}
        self.assertGreater(len(siralar), 1)


def _csv_yaz(yol, satirlar):
    with open(yol, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=og.SUTUNLAR)
        w.writeheader()
        for s in satirlar:
            w.writerow({k: s.get(k, "") for k in og.SUTUNLAR})


class OzetleTesti(unittest.TestCase):
    def test_istatistik_ve_gecersiz_dislama(self):
        with tempfile.TemporaryDirectory() as t:
            yol = os.path.join(t, "g.csv")
            satirlar = []
            for tur in (1, 2):
                for i in range(1, 31):
                    satirlar.append({"model_etiket": "fp32", "tur": tur, "deneme": 1, "tekrar_no": i,
                                     "gecikme_ms": 10.0 + tur, "gecerli": 1})
                    satirlar.append({"model_etiket": "int8", "tur": tur, "deneme": 1, "tekrar_no": i,
                                     "gecikme_ms": 5.0 + tur, "gecerli": 1})
            satirlar.append({"model_etiket": "fp32", "tur": 3, "deneme": 1, "tekrar_no": 1,
                             "gecikme_ms": 999.0, "gecerli": 0})
            _csv_yaz(yol, satirlar)
            s = ozetle.ozetle(ozetle.oku([yol]))
            self.assertEqual(s["fp32"]["n"], 60)  # geçersiz satır sayılmaz
            self.assertAlmostEqual(s["fp32"]["ortanca_ms"], 11.5)
            self.assertAlmostEqual(s["fp32"]["ortalama_ms"], 11.5)
            self.assertEqual(s["fp32"]["gecersiz_tur"], 1)
            self.assertEqual((s["fp32"]["tur_ortanca_min_ms"], s["fp32"]["tur_ortanca_max_ms"]), (11.0, 12.0))
            self.assertAlmostEqual(ozetle.hizlanma(s)["onnx"], 11.5 / 6.5)

    def test_hizlanma_onekli_etiketler(self):
        s = {"tflite_fp32": {"ortanca_ms": 20.0}, "tflite_int8": {"ortanca_ms": 10.0}, "fp32": {"ortanca_ms": 9.0}}
        self.assertEqual(ozetle.hizlanma(s), {"tflite_": 2.0})  # 'fp32' için int8 yok


class UcAUcTesti(unittest.TestCase):
    """olcum_gecikme.py'yi laptopta (vcgencmd olmadan) küçük bir modelle çalıştırır."""

    def test_calistir(self):
        import torch
        with tempfile.TemporaryDirectory() as t:
            model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.AdaptiveAvgPool2d(1),
                                        torch.nn.Flatten(), torch.nn.Linear(4, 10)).eval()
            yol = os.path.join(t, "kucuk.onnx")
            torch.onnx.export(model, torch.zeros(1, 3, 32, 32), yol, input_names=["input"], output_names=["o"],
                              dynamic_axes={"input": {0: "b"}, "o": {0: "b"}}, dynamo=False)
            cikti = os.path.join(t, "cikti")
            r = subprocess.run([sys.executable, os.path.join(KOD, "pi", "olcum_gecikme.py"), "--model", f"a={yol}",
                                "--model", f"b={yol}", "--tur", "2", "--tekrar", "30", "--isinma", "2",
                                "--vcgencmd_yok", "--cikti", cikti], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONUTF8="1"))
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            csvler = [f for f in os.listdir(cikti) if f.endswith(".csv")]
            self.assertEqual(len(csvler), 1)
            with open(os.path.join(cikti, csvler[0]), newline="", encoding="utf-8") as f:
                satirlar = list(csv.DictReader(f))
            self.assertEqual(len(satirlar), 2 * 2 * 30)  # 2 model x 2 tur x 30 tekrar
            self.assertTrue(all(float(s["gecikme_ms"]) > 0 for s in satirlar))
            self.assertTrue(all(s["batch"] == "1" and s["thread"] == "1" for s in satirlar))
            self.assertTrue(any(f.endswith("_meta.json") for f in os.listdir(cikti)))

    def test_az_tekrar_reddedilir(self):
        r = subprocess.run([sys.executable, os.path.join(KOD, "pi", "olcum_gecikme.py"), "--model", "a=x.onnx",
                            "--tekrar", "10", "--vcgencmd_yok"], capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("en az 30", r.stderr + r.stdout)


if __name__ == "__main__":
    unittest.main()
