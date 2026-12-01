"""FP32 temel model eğitimi (MobileNetV2, CIFAR-10).

Kullanım (proje kökünden):
  .venv\\Scripts\\python.exe kod\\egitim.py --ad deneme --epochs 1 --seed 0

Önemli:
- Eğitim 45 000, doğrulama 5 000 örnek. Ayrım sabit (--bolme_tohumu, varsayılan 0) ve
  tüm eğitim tohumlarında aynıdır. TEST KÜMESİNE BU BETİKTE BAKILMAZ.
- En iyi epoch doğrulama doğruluğuna göre seçilir (best.pt); son epoch ayrıca final.pt.
- Çıktılar: sonuclar/egitim/<ad>/{config.json, log.csv, best.pt, final.pt}
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeller import mobilenetv2_cifar, parametre_sayisi  # noqa: E402

KOK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tohum_ayarla(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def veri_yukle(bolme_tohumu, aygit):
    kok = os.path.join(KOK, "veri")
    tr = torchvision.datasets.CIFAR10(kok, train=True, download=False)
    x = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,32,32
    y = torch.tensor(tr.targets, dtype=torch.long)
    idx = np.random.RandomState(bolme_tohumu).permutation(len(x))
    val_idx, tr_idx = idx[:5000], idx[5000:]
    xt, yt = x[tr_idx], y[tr_idx]
    xv, yv = x[val_idx], y[val_idx]
    xt = xt.to(aygit).float().div_(255)
    xv = xv.to(aygit).float().div_(255)
    return xt, yt.to(aygit), xv, yv.to(aygit), tr_idx, val_idx


def augment(x, g):
    """Rastgele kırpma (4 piksel sıfır dolgu) + yatay çevirme, GPU'da, kendi üretecimizle."""
    b = x.size(0)
    dev = x.device
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), device=dev, generator=g)
    j = torch.randint(0, 9, (b,), device=dev, generator=g)
    ar = torch.arange(32, device=dev)
    rows = (i[:, None] + ar)[:, None, :, None]
    cols = (j[:, None] + ar)[:, None, None, :]
    bi = torch.arange(b, device=dev)[:, None, None, None]
    ci = torch.arange(3, device=dev)[None, :, None, None]
    out = xp[bi, ci, rows, cols]
    flip = torch.rand(b, device=dev, generator=g) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


@torch.no_grad()
def degerlendir(model, x, y, bs=500):
    model.eval()
    dogru, kayip = 0, 0.0
    for k in range(0, len(x), bs):
        o = model(x[k:k + bs])
        kayip += F.cross_entropy(o, y[k:k + bs], reduction="sum").item()
        dogru += (o.argmax(1) == y[k:k + bs]).sum().item()
    return dogru / len(x), kayip / len(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ad", required=True)
    p.add_argument("--varyant", default="B", choices=["A", "B"])
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bolme_tohumu", type=int, default=0)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--warmup_epochs", type=float, default=1.0)
    p.add_argument("--amp", action="store_true", help="karma duyarlıklı (fp16) eğitim; varsayılan kapalı")
    p.add_argument("--devam", action="store_true",
                   help="last.pt'den kaldığı yerden devam et (aynı --ad ve aynı ayarlarla)")
    p.add_argument("--en_fazla_epoch", type=int, default=0,
                   help="bu çalıştırmada bu epoch numarasına varınca dur (0 = sınırsız); sınama/kontrollü durdurma için")
    a = p.parse_args()

    aygit = "cuda" if torch.cuda.is_available() else "cpu"
    if aygit != "cuda":
        print("UYARI: CUDA yok, CPU'da çalışılıyor (çok yavaş).")
    tohum_ayarla(a.seed)

    cikti = os.path.join(KOK, "sonuclar", "egitim", a.ad)
    log_yolu = os.path.join(cikti, "log.csv")
    son_yolu = os.path.join(cikti, "last.pt")
    if a.devam:
        if not (os.path.exists(son_yolu) and os.path.exists(os.path.join(cikti, "config.json"))):
            sys.exit(f"HATA: devam için {son_yolu} ve config.json gerekli, bulunamadı.")
    elif os.path.exists(log_yolu):
        sys.exit(f"HATA: {cikti} zaten var; üzerine yazmamak için çıkıyorum. Başka --ad verin "
                 f"(veya kaldığı yerden sürdürmek için --devam).")
    os.makedirs(cikti, exist_ok=True)

    xt, yt, xv, yv, tr_idx, val_idx = veri_yukle(a.bolme_tohumu, aygit)
    mean = xt.mean(dim=(0, 2, 3)).tolist()
    std = xt.std(dim=(0, 2, 3)).tolist()

    model = mobilenetv2_cifar(mean, std, a.varyant).to(aygit)
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum,
                          weight_decay=a.wd, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp)

    adim_epoch = math.ceil(len(xt) / a.batch)
    toplam = adim_epoch * a.epochs
    isinma = int(adim_epoch * a.warmup_epochs)

    def lr_at(s):
        if s < isinma:
            return a.lr * (s + 1) / isinma
        t = (s - isinma) / max(1, toplam - isinma)
        return 0.5 * a.lr * (1 + math.cos(math.pi * t))

    config = {
        "baslangic": datetime.now().isoformat(timespec="seconds"),
        "argumanlar": vars(a),
        "egitim_ornek": len(xt), "dogrulama_ornek": len(xv),
        "bolme_tr_idx_ilk5": tr_idx[:5].tolist(), "bolme_val_idx_ilk5": val_idx[:5].tolist(),
        "normalizasyon_ortalama": mean, "normalizasyon_std": std,
        "parametre_sayisi": parametre_sayisi(model),
        "surumler": {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "torchvision": torchvision.__version__, "numpy": np.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if aygit == "cuda" else None,
            "isletim_sistemi": platform.platform(),
        },
        "betik": "kod/egitim.py",
    }
    cfg_yolu = os.path.join(cikti, "config.json")
    if not a.devam:
        with open(cfg_yolu, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
    else:
        with open(cfg_yolu, encoding="utf-8") as f:
            eski = json.load(f)
        for k in ("varyant", "epochs", "seed", "bolme_tohumu", "batch", "lr", "wd", "momentum",
                  "warmup_epochs", "amp"):
            if eski["argumanlar"].get(k) != vars(a)[k]:
                sys.exit(f"HATA: --{k} önceki çalıştırmadan farklı ({eski['argumanlar'].get(k)} != {vars(a)[k]}).")
    print(f"parametre sayısı: {config['parametre_sayisi']:,}  | adım/epoch: {adim_epoch}")

    g = torch.Generator(device=aygit)
    g.manual_seed(a.seed)
    en_iyi = -1.0
    adim = 0
    bas = 1
    if a.devam:
        ck = torch.load(son_yolu, map_location=aygit, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        g.set_state(ck["g"].cpu())
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if aygit == "cuda":
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        adim, en_iyi, bas = ck["adim"], ck["en_iyi"], ck["epoch"] + 1
        eski.setdefault("devamlar", []).append(
            {"zaman": datetime.now().isoformat(timespec="seconds"), "baslanan_epoch": bas})
        with open(cfg_yolu, "w", encoding="utf-8") as f:
            json.dump(eski, f, indent=2, ensure_ascii=False)
        print(f"devam: epoch {bas}'den sürdürülüyor (adım {adim}, en iyi doğrulama {en_iyi:.4f})")
        if bas > a.epochs:
            sys.exit("Eğitim zaten tamamlanmış.")
    va = float("nan")
    with open(log_yolu, "a" if a.devam else "w", newline="", encoding="utf-8") as lf:
        w = csv.writer(lf)
        if not a.devam:
            w.writerow(["epoch", "lr_son", "egitim_kayip", "egitim_dogruluk", "dogrulama_dogruluk",
                        "dogrulama_kayip", "epoch_sure_s", "gpu_bellek_tepe_mb"])
        for ep in range(bas, a.epochs + 1):
            model.train()
            t0 = time.time()
            perm = torch.randperm(len(xt), device=aygit, generator=g)
            toplam_kayip, dogru = 0.0, 0
            for k in range(0, len(xt), a.batch):
                ids = perm[k:k + a.batch]
                xb = augment(xt[ids], g).contiguous(memory_format=torch.channels_last)
                yb = yt[ids]
                for gr in opt.param_groups:
                    gr["lr"] = lr_at(adim)
                with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp):
                    o = model(xb)
                    kayip = F.cross_entropy(o, yb)
                opt.zero_grad(set_to_none=True)
                scaler.scale(kayip).backward()
                scaler.step(opt)
                scaler.update()
                toplam_kayip += kayip.item() * len(ids)
                dogru += (o.argmax(1) == yb).sum().item()
                adim += 1
            if aygit == "cuda":
                torch.cuda.synchronize()
            sure = time.time() - t0
            va, vk = degerlendir(model, xv.contiguous(memory_format=torch.channels_last), yv)
            tepe = torch.cuda.max_memory_allocated() / 2**20 if aygit == "cuda" else 0.0
            satir = [ep, f"{lr_at(adim - 1):.6f}", f"{toplam_kayip / len(xt):.4f}",
                     f"{dogru / len(xt):.4f}", f"{va:.4f}", f"{vk:.4f}", f"{sure:.1f}", f"{tepe:.0f}"]
            w.writerow(satir)
            lf.flush()
            print(" | ".join(map(str, satir)))
            if va > en_iyi:
                en_iyi = va
                torch.save({"state_dict": model.state_dict(), "epoch": ep, "val_acc": va,
                            "varyant": a.varyant, "mean": mean, "std": std},
                           os.path.join(cikti, "best.pt"))
            # Her epoch sonunda devam noktası (önce geçici dosyaya, sonra yer değiştir: yarım kalmasın)
            ck = {"state_dict": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                  "g": g.get_state(), "rng_cpu": torch.get_rng_state(),
                  "rng_cuda": torch.cuda.get_rng_state() if aygit == "cuda" else torch.zeros(1, dtype=torch.uint8),
                  "adim": adim, "en_iyi": en_iyi, "epoch": ep}
            torch.save(ck, son_yolu + ".tmp")
            os.replace(son_yolu + ".tmp", son_yolu)
            if a.en_fazla_epoch and ep >= a.en_fazla_epoch and ep < a.epochs:
                print(f"--en_fazla_epoch={a.en_fazla_epoch}: durdum. Devam için --devam ile çalıştırın.")
                return
    torch.save({"state_dict": model.state_dict(), "epoch": a.epochs, "val_acc": va,
                "varyant": a.varyant, "mean": mean, "std": std}, os.path.join(cikti, "final.pt"))
    print(f"bitti. en iyi doğrulama doğruluğu: {en_iyi:.4f}")


if __name__ == "__main__":
    main()
