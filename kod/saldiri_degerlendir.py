"""Hasımsal değerlendirme: FP32 ve INT8 (PTQ) model, PGD / FGSM, STE ile benzetim, aktarım ve gradyansız kontrol.

Kullanım (proje kökünden):
  .venv\\Scripts\\python.exe kod\\saldiri_degerlendir.py ^
      --pt sonuclar\\egitim\\mnv2B_s0_e100\\best.pt --int8 sonuclar\\modeller\\mnv2B_s0_e100\\int8_ptq.onnx ^
      --kume val --n 1000 --eps 1,2,4,8

Üretim ve değerlendirme (rapordaki protokol):
  1. FP32 (PyTorch) üzerinde beyaz kutu PGD/FGSM  -> değerlendir: FP32, INT8-benzetim, GERÇEK INT8 (aktarım kontrolü)
  2. INT8 benzetim (QDQ + STE/BPDA) üzerinde PGD/FGSM -> değerlendir: benzetim, GERÇEK INT8 (ana sonuç), FP32
  3. (--kontrol_gradyansiz) Gerçek INT8 üzerinde gradyansız Square Attack -> gerçek INT8
Başlık sonucu "saldırı altında INT8 doğruluğu": uretim=int8_benzetim, hedef=int8_ort.

Kurallar:
- ε değerleri 0-1 piksel ölçeğinde ve /255 birimiyle verilir (--eps 2,8 = 2/255, 8/255).
- Saldırı ayarları (adım, alpha, restart, STE türü) DOĞRULAMA kümesinde (--kume val) seçilir; TEST kümesi
  (--kume test) aynı model çifti için bir kez çalıştırılır (--yine ile tekrar, 'tekrar' olarak işaretlenir).
- Doğruluk, seçilen n örneğin TAMAMI üzerinde hesaplanır (saldırı öncesi yanlış olanlar dahil).
- Sağlık kontrolleri (ε arttıkça düşüş, PGD <= FGSM, STE saldırısı <= aktarım, gradyansız >= STE) sonuçla birlikte raporlanır.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ortak  # noqa: E402
from saldiri_ortak import QDQModel, fgsm, kare_saldirisi, pgd  # noqa: E402

SUTUNLAR = ["tarih", "kume", "n", "altkume_tohumu", "fp32_sha256_16", "int8_sha256_16", "saldiri", "uretim", "hedef",
            "eps_255", "adim", "alpha_255", "restart", "ste", "ilk_dogru_n", "dogru_n", "dogruluk", "standart_hata",
            "tekrar", "notlar"]


def altkume(kume, n, tohum, bolme):
    if kume == "test":
        x, y = ortak.test_kumesi()
    else:
        _, _, x, y, _, _ = ortak.egitim_ve_dogrulama(bolme)
    if n > len(x):
        sys.exit(f"HATA: n={n} kümeden büyük ({len(x)})")
    idx = np.sort(np.random.RandomState(tohum).choice(len(x), n, replace=False))
    return x[idx], y[idx].numpy(), idx


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pt", required=True, help="FP32 eğitim kaydı (.pt)")
    p.add_argument("--int8", required=True, help="INT8 (QDQ) ONNX modeli")
    p.add_argument("--kume", default="val", choices=["val", "test"])
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--altkume_tohumu", type=int, default=0)
    p.add_argument("--bolme_tohumu", type=int, default=0)
    p.add_argument("--eps", default="1,2,4,8", help="/255 biriminde, virgülle")
    p.add_argument("--adim", type=int, default=20)
    p.add_argument("--alpha_carpan", type=float, default=2.5, help="alpha = carpan * eps / adim")
    p.add_argument("--restart", type=int, default=1)
    p.add_argument("--ste", default="kirpilmis", choices=["kirpilmis", "kimlik"])
    p.add_argument("--fgsm", action="store_true", help="FGSM'yi de çalıştır (sağlık kontrolü için)")
    p.add_argument("--kontrol_gradyansiz", action="store_true", help="gerçek INT8'de Square Attack")
    p.add_argument("--kare_sorgu", type=int, default=200)
    p.add_argument("--kare_n", type=int, default=200)
    p.add_argument("--kare_eps", default="", help="Square için ε listesi (/255); boşsa --eps'in ilk ikisi")
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--tohum", type=int, default=0)
    p.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cikti", default=os.path.join(ortak.KOK, "sonuclar"))
    p.add_argument("--yine", action="store_true")
    p.add_argument("--not", dest="notlar", default="")
    a = p.parse_args()
    if a.n < 1000 and a.kume == "test":
        print("UYARI: proje ölçütü en az 1000 test örneğidir.")

    pt_yol, int8_yol = os.path.abspath(a.pt), os.path.abspath(a.int8)
    fp_sha, i8_sha = ortak.sha256(pt_yol), ortak.sha256(int8_yol)
    csv_yolu = os.path.join(a.cikti, "saldiri_sonuclari.csv")
    tekrar = False
    if a.kume == "test" and os.path.exists(csv_yolu):
        import csv
        with open(csv_yolu, newline="", encoding="utf-8") as f:
            onceki = [r for r in csv.DictReader(f) if r["fp32_sha256_16"] == fp_sha and r["int8_sha256_16"] == i8_sha
                      and r["kume"] == "test"]
        if onceki and not a.yine:
            sys.exit(f"DURDUM: bu model çifti test kümesinde zaten saldırıyla değerlendirildi ({onceki[0]['tarih']}). "
                     f"Ayarları doğrulama kümesinde seçin; gerekirse --yine verin ('tekrar' olarak işaretlenir).")
        tekrar = bool(onceki)

    torch.manual_seed(a.tohum)
    np.random.seed(a.tohum)
    cihaz = a.cihaz
    uretec = torch.Generator(device=cihaz)
    uretec.manual_seed(a.tohum)
    epsler = [float(e) for e in a.eps.split(",")]

    # modeller
    fp, _ = ortak.pt_model_yukle(pt_yol, cihaz)
    for q in fp.parameters():
        q.requires_grad_(False)
    sim = QDQModel(int8_yol, ste=a.ste).cihaza(cihaz)
    ort_oturum = ortak.ort_oturumu(int8_yol)
    x, y, idx = altkume(a.kume, a.n, a.altkume_tohumu, a.bolme_tohumu)
    print(f"{a.kume} alt kümesi: n={len(x)} | cihaz {cihaz} | ε(/255)={epsler} | adım {a.adim} | STE {a.ste}")

    hedefler = {"fp32_pt": lambda xt: ortak.pt_mantik(fp, xt, cihaz),
                "int8_benzetim": lambda xt: ortak.pt_mantik(sim, xt, cihaz),
                "int8_ort": lambda xt: ortak.ort_mantik(ort_oturum, xt)}
    uretim_fn = {"fp32_pt": fp, "int8_benzetim": sim}

    satirlar, sonuclar, maskeler = [], {}, {}
    meta = {"tarih": datetime.now().isoformat(timespec="seconds"), "argumanlar": vars(a),
            "dogrulamalar": {}, "saglik": [],
            "surumler": {"torch": torch.__version__, "numpy": np.__version__}}
    import onnxruntime
    meta["surumler"]["onnxruntime"] = onnxruntime.__version__
    meta["altkume_ilk10_indeks"] = idx[:10].tolist()

    def kaydet(saldiri, uretim, hedef, eps255, mantik, adim="", alpha255=""):
        d, nn_, sh = ortak.dogruluk(mantik, y)
        ilk = ilk_dogru.get(hedef, 0)
        satirlar.append({"tarih": ortak.simdi(), "kume": a.kume, "n": nn_, "altkume_tohumu": a.altkume_tohumu,
                         "fp32_sha256_16": fp_sha, "int8_sha256_16": i8_sha, "saldiri": saldiri, "uretim": uretim,
                         "hedef": hedef, "eps_255": eps255, "adim": adim, "alpha_255": alpha255,
                         "restart": a.restart if saldiri == "pgd" else "", "ste": a.ste if uretim == "int8_benzetim" else "",
                         "ilk_dogru_n": ilk, "dogru_n": int(round(d * nn_)), "dogruluk": f"{d:.4f}",
                         "standart_hata": f"{sh:.4f}", "tekrar": "evet" if tekrar else "", "notlar": a.notlar})
        sonuclar[(saldiri, uretim, hedef, eps255)] = d
        maskeler[(saldiri, uretim, hedef, eps255)] = (np.asarray(mantik).argmax(1) == y)
        return d

    # temiz doğruluk ve benzetim-gerçek farkı
    temiz = {ad: fn(x) for ad, fn in hedefler.items()}
    ilk_dogru = {ad: int((m.argmax(1) == y).sum()) for ad, m in temiz.items()}  # hedef başına saldırı öncesi doğru sayısı
    for ad, m in temiz.items():
        kaydet("temiz", "-", ad, 0, m)
    meta["dogrulamalar"]["benzetim_gercek_int8"] = {
        "tahmin_uyusma": float((temiz["int8_benzetim"].argmax(1) == temiz["int8_ort"].argmax(1)).mean()),
        "en_buyuk_mutlak_logit_farki": float(np.abs(temiz["int8_benzetim"] - temiz["int8_ort"]).max()),
        "ortalama_mutlak_logit_farki": float(np.abs(temiz["int8_benzetim"] - temiz["int8_ort"]).mean())}
    print("temiz doğruluk:", {ad: round(float((m.argmax(1) == y).mean()), 4) for ad, m in temiz.items()})
    print("benzetim ↔ gerçek INT8:", meta["dogrulamalar"]["benzetim_gercek_int8"])

    def uret(saldiri, model, eps, alpha):
        cikti = []
        for k in range(0, len(x), a.batch):
            xb = x[k:k + a.batch].to(cihaz)
            yb = torch.from_numpy(y[k:k + a.batch]).to(cihaz)
            if saldiri == "fgsm":
                xa = fgsm(model, xb, yb, eps)
            else:
                xa = pgd(model, xb, yb, eps, alpha, a.adim, True, a.restart, uretec)
            cikti.append(xa.cpu())
        xa = torch.cat(cikti)
        fark = float((xa - x).abs().max())
        gecerli = fark <= eps + 1e-5 and float(xa.min()) >= 0 and float(xa.max()) <= 1
        return xa, fark, gecerli

    saldirilar = (["fgsm"] if a.fgsm else []) + ["pgd"]
    for e255 in epsler:
        eps = e255 / 255.0
        alpha = a.alpha_carpan * eps / a.adim
        for saldiri in saldirilar:
            for ad, model in uretim_fn.items():
                t0 = time.time()
                xa, fark, gecerli = uret(saldiri, model, eps, alpha)
                meta["dogrulamalar"][f"{saldiri}_{ad}_eps{e255:g}"] = {"en_buyuk_bozucu": fark, "sinir_icinde": gecerli}
                if not gecerli:
                    sys.exit(f"HATA: {saldiri}/{ad}/ε={e255}: bozucu sınırı aşıldı ({fark:.5f} > {eps:.5f})")
                sonuc = {}
                for hedef, fn in hedefler.items():
                    sonuc[hedef] = kaydet(saldiri, ad, hedef, e255, fn(xa), 1 if saldiri == "fgsm" else a.adim,
                                          f"{(eps if saldiri == 'fgsm' else alpha) * 255:.4f}")
                print(f"ε={e255:g}/255 {saldiri:<4} üretim={ad:<14} -> " +
                      " | ".join(f"{h}:{v:.3f}" for h, v in sonuc.items()) + f"   ({time.time() - t0:.0f} s)")

    # gradyansız kontrol (gerçek INT8)
    if a.kontrol_gradyansiz:
        kare_eps = [float(e) for e in (a.kare_eps.split(",") if a.kare_eps else a.eps.split(",")[:2])]
        n2 = min(a.kare_n, len(x))
        xs, ys = x[:n2].numpy(), y[:n2]
        mant = lambda arr: ortak.ort_mantik(ort_oturum, torch.from_numpy(arr))  # noqa: E731
        for e255 in kare_eps:
            t0 = time.time()
            rng = np.random.RandomState(a.tohum)
            xa = kare_saldirisi(mant, xs, ys, e255 / 255.0, a.kare_sorgu, rng=rng)
            fark = float(np.abs(xa - xs).max())
            if fark > e255 / 255.0 + 1e-5:
                sys.exit("HATA: Square bozucu sınırı aşıldı")
            d, nn_, sh = ortak.dogruluk(mant(xa), ys)
            satirlar.append({"tarih": ortak.simdi(), "kume": a.kume, "n": nn_, "altkume_tohumu": a.altkume_tohumu,
                             "fp32_sha256_16": fp_sha, "int8_sha256_16": i8_sha, "saldiri": "kare", "uretim": "int8_ort",
                             "hedef": "int8_ort", "eps_255": e255, "adim": a.kare_sorgu, "alpha_255": "", "restart": "",
                             "ste": "", "ilk_dogru_n": int((mant(xs).argmax(1) == ys).sum()), "dogru_n": int(round(d * nn_)),
                             "dogruluk": f"{d:.4f}", "standart_hata": f"{sh:.4f}", "tekrar": "evet" if tekrar else "",
                             "notlar": (a.notlar + "; " if a.notlar else "") + f"alt küme n={n2}, {a.kare_sorgu} sorgu"})
            sonuclar[("kare", "int8_ort", "int8_ort", e255)] = d
            maskeler[("kare", "int8_ort", "int8_ort", e255)] = (mant(xa).argmax(1) == ys)
            print(f"ε={e255:g}/255 kare (gradyansız, n={n2}, {a.kare_sorgu} sorgu): int8_ort:{d:.3f}   ({time.time() - t0:.0f} s)")

    # sağlık kontrolleri
    def kontrol(ad, tamam, ayrinti=""):
        meta["saglik"].append({"kontrol": ad, "tamam": bool(tamam), "ayrinti": ayrinti})
        print(("  [ok] " if tamam else "  [UYARI] ") + ad + (f" ({ayrinti})" if ayrinti else ""))

    print("sağlık kontrolleri:")
    for saldiri in saldirilar:
        for ad in uretim_fn:
            for hedef in hedefler:
                dizi = [sonuclar[(saldiri, ad, hedef, e)] for e in sorted(epsler)]
                artis = max([b - a_ for a_, b in zip(dizi, dizi[1:])] + [0.0])
                kontrol(f"ε arttıkça doğruluk düşüyor: {saldiri} {ad}->{hedef}", artis <= 0.005,
                        f"en büyük artış {artis * 100:.2f} puan" if artis > 0.005 else "")
    if a.fgsm:
        for ad in uretim_fn:
            for e in epsler:
                kontrol(f"PGD <= FGSM (kendi hedefinde) ε={e:g} {ad}",
                        sonuclar[("pgd", ad, ad, e)] <= sonuclar[("fgsm", ad, ad, e)] + 0.005)
    for e in epsler:
        ste_d = sonuclar[("pgd", "int8_benzetim", "int8_ort", e)]
        akt_d = sonuclar[("pgd", "fp32_pt", "int8_ort", e)]
        kontrol(f"STE saldırısı, FP32'den aktarımdan zayıf değil (INT8 hedefi) ε={e:g}", ste_d <= akt_d + 0.01,
                f"STE {ste_d:.3f} / aktarım {akt_d:.3f}")
        if ("kare", "int8_ort", "int8_ort", e) in sonuclar:
            kare_m = maskeler[("kare", "int8_ort", "int8_ort", e)]
            ste_ayni = float(maskeler[("pgd", "int8_benzetim", "int8_ort", e)][:len(kare_m)].mean())  # aynı örnekler
            kontrol(f"gradyansız saldırı STE'den güçlü değil (gradyan maskelemesi şüphesi yok) ε={e:g}",
                    float(kare_m.mean()) >= ste_ayni - 0.02,
                    f"kare {float(kare_m.mean()):.3f} / STE {ste_ayni:.3f} (ilk {len(kare_m)} örnek)")

    # yaz
    os.makedirs(os.path.join(a.cikti, "saldiri"), exist_ok=True)
    for s in satirlar:
        ortak.csv_ekle(csv_yolu, {k: s.get(k, "") for k in SUTUNLAR})
    yol = os.path.join(a.cikti, "saldiri", f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_meta.json")
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"kaydedildi: {os.path.relpath(csv_yolu, ortak.KOK) if csv_yolu.startswith(ortak.KOK) else csv_yolu} ({len(satirlar)} satır), {yol}")


if __name__ == "__main__":
    main()
