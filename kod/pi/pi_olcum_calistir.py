"""Laptop tarafı yürütücü: modelleri ve ölçüm betiğini Pi'ye kopyalar, ölçümü çalıştırır, sonuçları geri alır,
sunucu (laptop) ile cihaz arasındaki tahmin uyumunu doğrulama kümesinde kontrol eder.

Kullanım (proje kökünden):
  .venv\\Scripts\\python.exe kod\\pi\\pi_olcum_calistir.py --kullanici <pi_kullanicisi> ^
      --model fp32=sonuclar\\modeller\\mnv2B_s0_e100\\fp32.onnx --model int8=sonuclar\\modeller\\mnv2B_s0_e100\\int8_ptq.onnx

Gerekenler: Pi'de ~/tez-venv içinde numpy + onnxruntime; SSH anahtarı (varsayılan ~/.ssh/pi3_tez).
Kullanıcı adı ve ağ adresi depoya yazılmaz; komut satırından verilir.
Uyum kontrolü DOĞRULAMA kümesi resimleriyle yapılır (test kümesi değil).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ortak  # noqa: E402
import olcum_gecikme as og  # noqa: E402

PI_BETIK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "olcum_gecikme.py")


def calistir(komut, **kw):
    return subprocess.run(komut, capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def git_surum():
    try:
        h = calistir(["git", "rev-parse", "--short", "HEAD"], cwd=ortak.KOK).stdout.strip()
        kirli = calistir(["git", "status", "--porcelain", "--", "kod"], cwd=ortak.KOK).stdout.strip()
        return h + ("+kirli" if kirli else "")
    except Exception:  # noqa: BLE001
        return ""


def adres_coz(ad):
    if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", ad):
        return ad
    cikti = calistir(["ping", "-4", "-n", "1", "-w", "3000", ad]).stdout
    m = re.search(r"\[(\d+\.\d+\.\d+\.\d+)\]", cikti)
    if not m:
        sys.exit(f"HATA: {ad} çözülemedi; Pi açık ve ağda mı?")
    return m.group(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kullanici", required=True)
    p.add_argument("--host", default="pi3tez.local")
    p.add_argument("--anahtar", default=os.path.join(os.path.expanduser("~"), ".ssh", "pi3_tez"))
    p.add_argument("--model", action="append", required=True, help="etiket=yol (örn. fp32=...onnx)")
    p.add_argument("--cikti", default=os.path.join(ortak.KOK, "olcumler"))
    p.add_argument("--thread", type=int, default=1)
    p.add_argument("--tur", type=int, default=10)
    p.add_argument("--tekrar", type=int, default=30)
    p.add_argument("--isinma", type=int, default=20)
    p.add_argument("--basla_sicaklik", type=float, default=60.0)
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--uyum_n", type=int, default=256, help="0 = uyum kontrolü yapma")
    p.add_argument("--not", dest="notlar", default="")
    a = p.parse_args()

    ip = adres_coz(a.host)
    hedef = f"{a.kullanici}@{ip}"
    ssh = ["ssh", "-i", a.anahtar, "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", hedef]
    scp = ["scp", "-i", a.anahtar, "-o", "BatchMode=yes"]
    damga = datetime.now().strftime("%Y%m%d_%H%M%S")
    uzak = f"~/olcum/{damga}"
    modeller = {}
    for k in a.model:
        etiket, yol = k.split("=", 1)
        if not os.path.exists(yol):
            sys.exit(f"HATA: model yok: {yol}")
        modeller[etiket] = os.path.abspath(yol)
    os.makedirs(a.cikti, exist_ok=True)

    # 1) kopyala
    r = calistir(ssh + [f"mkdir -p {uzak}/cikti"])
    if r.returncode:
        sys.exit("HATA: Pi'ye bağlanılamadı: " + r.stderr[-300:])
    dosyalar = [PI_BETIK] + list(modeller.values())
    r = calistir(scp + dosyalar + [f"{hedef}:{uzak}/"])
    if r.returncode:
        sys.exit("HATA: kopyalama: " + r.stderr[-300:])
    model_arg = " ".join(f"--model {e}={os.path.basename(y)}" for e, y in modeller.items())
    # aynı dosya adı iki etikette çakışmasın
    if len({os.path.basename(y) for y in modeller.values()}) != len(modeller):
        sys.exit("HATA: model dosya adları farklı olmalı (kopyalama çakışır)")

    # 2) ölçüm
    surum = git_surum()
    kmd = (f"cd {uzak} && ~/tez-venv/bin/python olcum_gecikme.py {model_arg} --thread {a.thread} --tur {a.tur} "
           f"--tekrar {a.tekrar} --isinma {a.isinma} --basla_sicaklik {a.basla_sicaklik} --tohum {a.tohum} "
           f"--cikti cikti --betik_surum '{surum}' --not '{a.notlar}'")
    print("ölçüm başlıyor (Pi'de)...")
    r = calistir(ssh + [kmd])
    ham = os.path.join(a.cikti, f"ham_{damga}.txt")
    with open(ham, "w", encoding="utf-8") as f:
        f.write(f"# komut: {kmd}\n# laptop betik sürümü: {surum}\n{r.stdout}\n{r.stderr}")
    print(r.stdout[-1500:])
    if r.returncode:
        sys.exit(f"HATA: ölçüm betiği başarısız (ham çıktı: {ham})\n{r.stderr[-500:]}")

    # 3) sonuçları geri al
    gecici = tempfile.mkdtemp()
    r = calistir(scp + ["-r", f"{hedef}:{uzak}/cikti", gecici])
    if r.returncode:
        sys.exit("HATA: sonuç alma: " + r.stderr[-300:])
    for ad in os.listdir(os.path.join(gecici, "cikti")):
        shutil.copy(os.path.join(gecici, "cikti", ad), os.path.join(a.cikti, ad))
    shutil.rmtree(gecici)

    # 4) uyum kontrolü (doğrulama kümesi)
    if a.uyum_n:
        _, _, xv, _, _, _ = ortak.egitim_ve_dogrulama(0)
        girdi = xv[:a.uyum_n].numpy()
        gecici = tempfile.mkdtemp()
        np.save(os.path.join(gecici, "girdi.npy"), girdi)
        calistir(scp + [os.path.join(gecici, "girdi.npy"), f"{hedef}:{uzak}/"])
        r = calistir(ssh + [f"cd {uzak} && ~/tez-venv/bin/python olcum_gecikme.py {model_arg} --thread {a.thread} "
                            f"--uyum_girdi girdi.npy --cikti uyum"])
        if r.returncode:
            sys.exit("HATA: uyum çalıştırma: " + r.stderr[-300:])
        r = calistir(scp + ["-r", f"{hedef}:{uzak}/uyum", gecici])
        if r.returncode:
            sys.exit("HATA: uyum sonucu alma: " + r.stderr[-300:])
        sonuc = {}
        for etiket, yol in modeller.items():
            pi = np.load(os.path.join(gecici, "uyum", f"uyum_{etiket}.npy"))
            lap = og.oturum(yol, 1).toplu(girdi)  # laptopta aynı sarmalayıcı: .onnx -> ONNX Runtime, .tflite -> LiteRT
            sonuc[etiket] = {"n": int(len(girdi)),
                             "tahmin_uyusma": float((pi.argmax(1) == lap.argmax(1)).mean()),
                             "en_buyuk_mutlak_logit_farki": float(np.abs(pi - lap).max())}
        shutil.rmtree(gecici)
        yol = os.path.join(a.cikti, f"uyum_{damga}.json")
        with open(yol, "w", encoding="utf-8") as f:
            json.dump({"tarih": ortak.simdi(), "kume": "dogrulama (resmi egitim kumesinin ayrilan 5000'i)",
                       "sonuc": sonuc}, f, indent=2, ensure_ascii=False)
        print("uyum:", json.dumps(sonuc, ensure_ascii=False))
    print("tamam. çıktılar:", a.cikti)


if __name__ == "__main__":
    main()
