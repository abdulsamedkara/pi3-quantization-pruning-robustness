"""Raspberry Pi'de gecikme ölçümü (ONNX Runtime). Pi üzerinde çalışır.

Protokol (CLAUDE.md / Bölüm 6):
- batch = 1, iş parçacığı sayısı sabit (varsayılan 1), tek iş yükü.
- Model yükleme süresi ölçüme girmez. Her ölçüm turundan önce ısınma çıkarımları atılır.
- Her tur: --tekrar (varsayılan 30) ölçülen çıkarım. Turlar yapılandırmalar arasında KARIŞIK sırayla
  (sabit tohumlu) tekrarlanır; böylece ısınma/sıcaklık etkisi yapılandırmalara eşit dağılır.
- Her turdan önce sıcaklık --basla_sicaklik altına inene kadar beklenir.
- Her turun başında ve sonunda sıcaklık, kısma bayrağı (get_throttled) ve ARM saat hızı kaydedilir.
  Anlık bit (0x1, 0x2, 0x4, 0x8) veya YENİ yapışkan bit (0x10000...) görülen tur geçersiz sayılır,
  CSV'de gecerli=0 olarak kalır ve --maks_yeniden kez tekrarlanır.
- Bellek: her model ayrı bir süreçte yüklenip çalıştırılır ve /proc/self/status VmHWM okunur.

Çıktılar (--cikti): gecikme_<damga>.csv (her çıkarım bir satır), gecikme_<damga>_meta.json.
Özetleme: kod/pi/ozetle.py.  Uyum modu: --uyum_girdi girdi.npy (sunucu ile tahmin karşılaştırması için).
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

ANLIK_MASKE = 0xF          # 0x1 düşük voltaj, 0x2 frekans sınırı, 0x4 kısılmış, 0x8 sıcaklık sınırı (şu an)
YAPISKAN_MASKE = 0xF0000   # açılıştan beri olmuş olaylar

SUTUNLAR = ["tarih", "model_etiket", "model_sha256_16", "cihaz", "runtime", "tohum", "batch", "thread", "tur",
            "deneme", "tekrar_no", "gecikme_ms", "sicaklik_once_c", "sicaklik_sonra_c", "throttled_once",
            "throttled_sonra", "saat_mhz_sonra", "gecerli", "notlar"]


# ---- saf mantık (test edilebilir) -------------------------------------------------------------
def tur_degerlendir(once, sonra, baz_yapiskan):
    """(gecerli, yeni_baz_yapiskan, neden). once/sonra: get_throttled tamsayıları (-1 = bilinmiyor)."""
    if once < 0 or sonra < 0:
        return True, baz_yapiskan, "kisma_bilinmiyor"
    nedenler = []
    if once & ANLIK_MASKE or sonra & ANLIK_MASKE:
        nedenler.append("anlik_bayrak")
    yeni = (sonra & YAPISKAN_MASKE) & ~baz_yapiskan
    if yeni:
        nedenler.append("yeni_yapiskan_bit_0x%x" % yeni)
    return (not nedenler), baz_yapiskan | (sonra & YAPISKAN_MASKE), ";".join(nedenler)


def karisik_sira(etiketler, tohum, tur):
    sira = list(etiketler)
    random.Random(tohum * 1000 + tur).shuffle(sira)
    return sira


# ---- cihaz okumaları --------------------------------------------------------------------------
def vc(*a):
    try:
        return subprocess.run(["vcgencmd", *a], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def sicaklik():
    m = re.search(r"temp=([\d.]+)", vc("measure_temp"))
    return float(m.group(1)) if m else float("nan")


def kisma():
    m = re.search(r"0x([0-9a-fA-F]+)", vc("get_throttled"))
    return int(m.group(1), 16) if m else -1


def saat_mhz():
    m = re.search(r"=(\d+)", vc("measure_clock", "arm"))
    return round(int(m.group(1)) / 1e6, 1) if m else float("nan")


def dosya_oku(yol, varsayilan=""):
    try:
        with open(yol, encoding="utf-8", errors="replace") as f:
            return f.read().strip()
    except OSError:
        return varsayilan


def sha256_16(yol):
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


class OrtOturum:
    """ONNX Runtime oturumu. Girdi: (N,3,32,32) float32 (NCHW)."""

    def __init__(self, yol, thread):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = thread
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.s = ort.InferenceSession(yol, so, providers=["CPUExecutionProvider"])
        self.ad = self.s.get_inputs()[0].name
        self.runtime = f"onnxruntime {ort.__version__}"

    def calistir(self, x):
        return self.s.run(None, {self.ad: x})[0]

    def toplu(self, girdi):
        return np.concatenate([self.calistir(girdi[k:k + 16]) for k in range(0, len(girdi), 16)])


class TfliteOturum:
    """LiteRT (TFLite) yorumlayıcısı. Girdi: (1,3,32,32) float32; model NHWC ise dönüştürülür, tamsayı girdi/çıktı
    modellerinde nicemleme parametreleriyle (ölçek, sıfır noktası) çevrilir."""

    def __init__(self, yol, thread):
        import importlib.metadata as md
        from ai_edge_litert.interpreter import Interpreter
        self.i = Interpreter(model_path=yol, num_threads=thread)
        self.i.allocate_tensors()
        g, c = self.i.get_input_details()[0], self.i.get_output_details()[0]
        self.g_idx, self.g_dtype, self.g_q = g["index"], g["dtype"], g["quantization"]
        self.c_idx, self.c_dtype, self.c_q = c["index"], c["dtype"], c["quantization"]
        sekil = list(g["shape"])
        self.nhwc = len(sekil) == 4 and sekil[-1] == 3
        self.runtime = "ai-edge-litert " + md.version("ai-edge-litert")

    def calistir(self, x):
        a = np.transpose(x, (0, 2, 3, 1)) if self.nhwc else x
        if self.g_dtype != np.float32:
            olcek, sifir = self.g_q
            bilgi = np.iinfo(self.g_dtype)
            a = np.clip(np.round(a / olcek + sifir), bilgi.min, bilgi.max)
        self.i.set_tensor(self.g_idx, np.ascontiguousarray(a, dtype=self.g_dtype))
        self.i.invoke()
        y = self.i.get_tensor(self.c_idx)
        if self.c_dtype != np.float32:
            olcek, sifir = self.c_q
            y = (y.astype(np.float32) - sifir) * olcek
        return y

    def toplu(self, girdi):
        return np.concatenate([self.calistir(girdi[k:k + 1]) for k in range(len(girdi))])


def oturum(yol, thread):
    return TfliteOturum(yol, thread) if yol.endswith(".tflite") else OrtOturum(yol, thread)


def girdi_uret(tohum):
    return np.random.RandomState(tohum).rand(1, 3, 32, 32).astype(np.float32)


# ---- bellek modu ------------------------------------------------------------------------------
def bellek_modu(a):
    s = oturum(a.model_yolu, a.thread)
    x = girdi_uret(a.tohum)
    for _ in range(a.isinma + 20):
        s.calistir(x)
    durum = dosya_oku("/proc/self/status")
    hwm = re.search(r"VmHWM:\s+(\d+)", durum)
    rss = re.search(r"VmRSS:\s+(\d+)", durum)
    print(json.dumps({"vmhwm_kb": int(hwm.group(1)) if hwm else None, "vmrss_kb": int(rss.group(1)) if rss else None}))


# ---- uyum modu --------------------------------------------------------------------------------
def uyum_modu(a):
    girdi = np.load(a.uyum_girdi).astype(np.float32)
    os.makedirs(a.cikti, exist_ok=True)
    for kayit in a.model:
        etiket, yol = kayit.split("=", 1)
        s = oturum(yol, a.thread)
        cikti = s.toplu(girdi)
        np.save(os.path.join(a.cikti, f"uyum_{etiket}.npy"), cikti)
        print(f"uyum: {etiket} {cikti.shape}")


# ---- ana akış ---------------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="append", default=[], help="etiket=yol (birden çok verilebilir)")
    p.add_argument("--model_yolu", default="", help="(dahili) bellek modu için tek model")
    p.add_argument("--bellek_modu", action="store_true")
    p.add_argument("--uyum_girdi", default="")
    p.add_argument("--thread", type=int, default=1)
    p.add_argument("--tur", type=int, default=10)
    p.add_argument("--tekrar", type=int, default=30)
    p.add_argument("--isinma", type=int, default=20)
    p.add_argument("--basla_sicaklik", type=float, default=60.0)
    p.add_argument("--bekleme_en_cok_s", type=int, default=300)
    p.add_argument("--maks_yeniden", type=int, default=3)
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--cikti", default=".")
    p.add_argument("--betik_surum", default="")
    p.add_argument("--not", dest="notlar", default="")
    p.add_argument("--vcgencmd_yok", action="store_true", help="yalnızca laptopta deneme için")
    a = p.parse_args()

    if a.bellek_modu:
        return bellek_modu(a)
    if a.uyum_girdi:
        return uyum_modu(a)
    if a.tekrar < 30:
        sys.exit("HATA: --tekrar en az 30 olmalı (proje ölçütü)")
    if not a.model:
        sys.exit("HATA: en az bir --model etiket=yol verin")
    if not a.vcgencmd_yok and not vc("measure_temp"):
        sys.exit("HATA: vcgencmd çalışmıyor; sıcaklık ve kısma kaydı olmadan ölçüm yapılmaz")

    modeller = {}
    for kayit in a.model:
        etiket, yol = kayit.split("=", 1)
        modeller[etiket] = yol
    os.makedirs(a.cikti, exist_ok=True)
    damga = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_yolu = os.path.join(a.cikti, f"gecikme_{damga}.csv")
    cihaz = dosya_oku("/proc/device-tree/model", platform.machine()).replace("\x00", "")
    meta = {
        "tarih": datetime.now().isoformat(timespec="seconds"), "cihaz": cihaz, "runtime": "",
        "python": sys.version.split()[0], "makine": platform.machine(), "betik_surum": a.betik_surum,
        "betik_sha256_16": sha256_16(os.path.abspath(__file__)), "argumanlar": vars(a),
        "baslangic": {"sicaklik_c": sicaklik(), "throttled": kisma(), "saat_mhz": saat_mhz(),
                      "governor": dosya_oku("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")},
        "modeller": {}, "turlar": [],
    }

    # bellek (her model ayrı süreç)
    for etiket, yol in modeller.items():
        meta["modeller"][etiket] = {"yol": os.path.basename(yol), "sha256_16": sha256_16(yol),
                                    "boyut_bayt": os.path.getsize(yol)}
        sonuc = subprocess.run([sys.executable, os.path.abspath(__file__), "--bellek_modu", "--model_yolu", yol,
                                "--thread", str(a.thread), "--tohum", str(a.tohum), "--isinma", str(a.isinma)],
                               capture_output=True, text=True)
        try:
            b = json.loads(sonuc.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            b = {"vmhwm_kb": None, "vmrss_kb": None}
        meta["modeller"][etiket]["bellek_tepe_mb"] = round(b["vmhwm_kb"] / 1024, 1) if b["vmhwm_kb"] else None

    # oturumlar (yükleme süresi ölçüme girmez) ve ilk çağrı
    oturumlar, runtimeler = {}, {}
    x = girdi_uret(a.tohum)
    for etiket, yol in modeller.items():
        t0 = time.perf_counter()
        s = oturum(yol, a.thread)
        meta["modeller"][etiket]["yukleme_s"] = round(time.perf_counter() - t0, 3)
        t1 = time.perf_counter()
        s.calistir(x)
        meta["modeller"][etiket]["ilk_cagri_ms"] = round((time.perf_counter() - t1) * 1000, 2)
        oturumlar[etiket], runtimeler[etiket] = s, s.runtime
        meta["modeller"][etiket]["runtime"] = s.runtime
    runtime = " + ".join(sorted(set(runtimeler.values())))
    meta["runtime"] = runtime

    baz = kisma() & YAPISKAN_MASKE if kisma() >= 0 else 0
    print(f"{cihaz} | {runtime} | thread={a.thread} | tur={a.tur} x tekrar={a.tekrar} | baslangic "
          f"{meta['baslangic']['sicaklik_c']} C, throttled={meta['baslangic']['throttled']:#x}")

    with open(csv_yolu, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUTUNLAR)
        w.writeheader()
        for tur in range(1, a.tur + 1):
            for etiket in karisik_sira(modeller, a.tohum, tur):
                s = oturumlar[etiket]
                for deneme in range(1, a.maks_yeniden + 2):
                    # soğuma
                    t_bekle = time.time()
                    while sicaklik() > a.basla_sicaklik and time.time() - t_bekle < a.bekleme_en_cok_s:
                        time.sleep(5)
                    notlar = [a.notlar] if a.notlar else []
                    if sicaklik() > a.basla_sicaklik:
                        notlar.append("sicak_basladi")
                    t_once, k_once = sicaklik(), kisma()
                    for _ in range(a.isinma):
                        s.calistir(x)
                    sureler = []
                    for _ in range(a.tekrar):
                        t0 = time.perf_counter_ns()
                        s.calistir(x)
                        sureler.append((time.perf_counter_ns() - t0) / 1e6)
                    t_sonra, k_sonra, mhz = sicaklik(), kisma(), saat_mhz()
                    gecerli, baz, neden = tur_degerlendir(k_once, k_sonra, baz)
                    if neden:
                        notlar.append(neden)
                    for i, ms in enumerate(sureler, start=1):
                        w.writerow({"tarih": datetime.now().isoformat(timespec="seconds"), "model_etiket": etiket,
                                    "model_sha256_16": meta["modeller"][etiket]["sha256_16"], "cihaz": cihaz,
                                    "runtime": runtimeler[etiket], "tohum": a.tohum, "batch": 1, "thread": a.thread,
                                    "tur": tur, "deneme": deneme, "tekrar_no": i, "gecikme_ms": round(ms, 4),
                                    "sicaklik_once_c": t_once, "sicaklik_sonra_c": t_sonra,
                                    "throttled_once": hex(k_once) if k_once >= 0 else "",
                                    "throttled_sonra": hex(k_sonra) if k_sonra >= 0 else "",
                                    "saat_mhz_sonra": mhz, "gecerli": int(gecerli), "notlar": ";".join(notlar)})
                    f.flush()
                    med = float(np.median(sureler))
                    meta["turlar"].append({"tur": tur, "model": etiket, "deneme": deneme, "gecerli": gecerli,
                                           "ortanca_ms": round(med, 3), "sicaklik_sonra_c": t_sonra,
                                           "throttled_sonra": k_sonra})
                    print(f"tur {tur:>2} {etiket:<8} deneme {deneme} ortanca {med:7.2f} ms | {t_once}->{t_sonra} C | "
                          f"throttled {k_sonra:#x} | {'GECERLI' if gecerli else 'GECERSIZ ' + neden}")
                    if gecerli:
                        break
    meta["bitis"] = datetime.now().isoformat(timespec="seconds")
    with open(os.path.join(a.cikti, f"gecikme_{damga}_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("CSV:", csv_yolu)


if __name__ == "__main__":
    main()
