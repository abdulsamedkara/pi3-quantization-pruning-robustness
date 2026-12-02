"""Saldırı çekirdeği: INT8 (QDQ) ONNX modelinin türevlenebilir benzetimi (STE) ve PGD / FGSM / Square Attack.

Neden QDQ yorumlayıcı?
  Gerçek INT8 modelden (ONNX Runtime) gradyan alınamaz. Saldırıyı, AYNI ölçek ve sıfır noktalarını kullanan ve
  nicemlemeyi (yuvarla + kırp) uygulayan türevlenebilir bir PyTorch benzetiminde üretiriz; yuvarlamanın türevi
  STE ile 1 sayılır (BPDA). Benzetim, INT8 ONNX grafiğinin kendisinden okunur; bu yüzden ölçekler ve sıfır noktaları
  gerçek modelle birebir aynıdır. Benzetim ile gerçek INT8 çalışma zamanı arasındaki sayısal fark ayrıca ölçülür.

Desteklenen düğümler: QuantizeLinear, DequantizeLinear, Conv, Add, Sub, Div, Gemm, GlobalAveragePool, Flatten,
Relu, Clip. Başka bir düğüm görülürse NotImplementedError verilir (sessizce yanlış sonuç üretilmez).
"""
import math

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import numpy_helper


def yuvarla_ste(x):
    """İleri geçişte yuvarla (yarıya-çifte), geri geçişte kimlik."""
    return x + (torch.round(x) - x).detach()


class QDQModel(nn.Module):
    def __init__(self, onnx_yolu, ste="kirpilmis"):
        """ste: 'kirpilmis' (yuvarlama kimlik, kırpma gerçek türev; varsayılan) veya 'kimlik' (QuantizeLinear'ın
        tamamı geri geçişte kimlik)."""
        super().__init__()
        if ste not in ("kirpilmis", "kimlik"):
            raise ValueError("ste 'kirpilmis' veya 'kimlik' olmalı")
        self.ste = ste
        g = onnx.load(onnx_yolu).graph
        self.init = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in g.initializer}
        self.dugumler = list(g.node)
        girdiler = [i.name for i in g.input if i.name not in self.init]
        if len(girdiler) != 1 or len(g.output) != 1:
            raise NotImplementedError("tek girdili ve tek çıktılı grafik bekleniyor")
        self.giris, self.cikis = girdiler[0], g.output[0].name
        desteklenen = {"QuantizeLinear", "DequantizeLinear", "Conv", "Add", "Sub", "Div", "Gemm",
                       "GlobalAveragePool", "Flatten", "Relu", "Clip"}
        bilinmeyen = {n.op_type for n in self.dugumler} - desteklenen
        if bilinmeyen:
            raise NotImplementedError(f"desteklenmeyen düğümler: {sorted(bilinmeyen)}")

    def cihaza(self, cihaz):
        self.init = {k: v.to(cihaz) for k, v in self.init.items()}
        return self

    @staticmethod
    def _nitelik(n, ad, varsayilan=None):
        for a in n.attribute:
            if a.name == ad:
                return onnx.helper.get_attribute_value(a)
        return varsayilan

    def forward(self, x):
        if next(iter(self.init.values())).device != x.device:
            self.cihaza(x.device)  # ağırlıklar girdinin bulunduğu cihaza taşınır
        t = {self.giris: x}

        def al(ad):
            return t[ad] if ad in t else self.init[ad]

        for n in self.dugumler:
            op, girdi, cikti = n.op_type, list(n.input), n.output[0]
            if op == "QuantizeLinear":
                v, s = al(girdi[0]), al(girdi[1]).float()
                zp = al(girdi[2]) if len(girdi) > 2 and girdi[2] else torch.zeros((), dtype=torch.int8)
                qmin, qmax = (0, 255) if zp.dtype == torch.uint8 else (-128, 127)
                q = v / s + zp.float()
                if self.ste == "kimlik":
                    q_son = torch.clamp(torch.round(q.detach()), qmin, qmax)
                    t[cikti] = q + (q_son - q).detach()
                else:
                    t[cikti] = torch.clamp(yuvarla_ste(q), qmin, qmax)
            elif op == "DequantizeLinear":
                q, s = al(girdi[0]).float(), al(girdi[1]).float()
                zp = al(girdi[2]).float() if len(girdi) > 2 and girdi[2] else torch.zeros(())
                eksen = self._nitelik(n, "axis", 1)
                if s.ndim == 1 and s.numel() > 1:
                    sekil = [1] * q.ndim
                    sekil[eksen if eksen >= 0 else eksen + q.ndim] = -1
                    s = s.view(sekil)
                    zp = zp.view(sekil) if zp.ndim == 1 and zp.numel() > 1 else zp
                t[cikti] = (q - zp) * s
            elif op == "Conv":
                w = al(girdi[1])
                b = al(girdi[2]) if len(girdi) > 2 and girdi[2] else None
                pads = self._nitelik(n, "pads", [0, 0, 0, 0])
                if self._nitelik(n, "auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
                    raise NotImplementedError("auto_pad desteklenmiyor")
                if pads[0] != pads[2] or pads[1] != pads[3]:
                    raise NotImplementedError("simetrik olmayan dolgu")
                t[cikti] = F.conv2d(al(girdi[0]), w, b, stride=tuple(self._nitelik(n, "strides", [1, 1])),
                                    padding=(pads[0], pads[1]), dilation=tuple(self._nitelik(n, "dilations", [1, 1])),
                                    groups=self._nitelik(n, "group", 1))
            elif op == "Add":
                t[cikti] = al(girdi[0]) + al(girdi[1])
            elif op == "Sub":
                t[cikti] = al(girdi[0]) - al(girdi[1])
            elif op == "Div":
                t[cikti] = al(girdi[0]) / al(girdi[1])
            elif op == "Gemm":
                a, b = al(girdi[0]), al(girdi[1])
                c = al(girdi[2]) if len(girdi) > 2 else None
                if self._nitelik(n, "transA", 0):
                    a = a.t()
                if self._nitelik(n, "transB", 0):
                    b = b.t()
                y = self._nitelik(n, "alpha", 1.0) * (a @ b)
                t[cikti] = y + self._nitelik(n, "beta", 1.0) * c if c is not None else y
            elif op == "GlobalAveragePool":
                t[cikti] = al(girdi[0]).mean(dim=(2, 3), keepdim=True)
            elif op == "Flatten":
                t[cikti] = al(girdi[0]).flatten(self._nitelik(n, "axis", 1))
            elif op == "Relu":
                t[cikti] = F.relu(al(girdi[0]))
            elif op == "Clip":
                lo = al(girdi[1]) if len(girdi) > 1 and girdi[1] else None
                hi = al(girdi[2]) if len(girdi) > 2 and girdi[2] else None
                t[cikti] = torch.clamp(al(girdi[0]), lo, hi)
        return t[self.cikis]


# ---- saldırılar -------------------------------------------------------------------------------
def pgd(mantik_fn, x, y, eps, alpha, adim, rastgele_baslangic=True, restart=1, uretec=None):
    """L-sonsuz PGD (Madry ve ark.). mantik_fn: tensor -> logit (türevlenebilir). x: [0,1]. Döndürür: x_adv.
    restart > 1 ise örnek başına en az bir kez yanılttığı sürüm tutulur."""
    en_iyi = None
    yanildi = None
    for _ in range(restart):
        if rastgele_baslangic:
            u = (torch.rand(x.shape, device=x.device, generator=uretec) * 2 - 1) * eps
            xa = (x + u).clamp(0, 1)
        else:
            xa = x.clone()
        for _ in range(adim):
            xa = xa.detach().requires_grad_(True)
            kayip = F.cross_entropy(mantik_fn(xa), y, reduction="sum")
            (g,) = torch.autograd.grad(kayip, xa)
            xa = xa.detach() + alpha * g.sign()
            xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
        with torch.no_grad():
            yanlis = mantik_fn(xa).argmax(1) != y
            if en_iyi is None:
                en_iyi, yanildi = xa.detach().clone(), yanlis.clone()
            else:
                yeni = yanlis & ~yanildi
                en_iyi[yeni] = xa[yeni]
                yanildi |= yanlis
    return en_iyi.detach()


def fgsm(mantik_fn, x, y, eps):
    return pgd(mantik_fn, x, y, eps, alpha=eps, adim=1, rastgele_baslangic=False)


def kenar_kaybi(mantik, y):
    """logit_y - max_{j != y} logit_j  (< 0 ise yanıltıldı)."""
    mantik = np.asarray(mantik, dtype=np.float64)
    d = mantik[np.arange(len(y)), y].copy()
    m = mantik.copy()
    m[np.arange(len(y)), y] = -np.inf
    return d - m.max(axis=1)


def p_secim(p_init, it, n_iters):
    it = int(it / n_iters * 10000)
    for ust, bolen in ((10, 1), (50, 2), (200, 4), (500, 8), (1000, 16), (2000, 32), (4000, 64), (6000, 128),
                       (8000, 256)):
        if it <= ust:
            return p_init / bolen
    return p_init / 512


def kare_saldirisi(mantik_fn, x, y, eps, n_sorgu, p_init=0.05, rng=None):
    """Gradyansız L-sonsuz Square Attack (Andriushchenko ve ark., 2020), yalnızca skor sorgusu.
    mantik_fn: numpy (N,C,H,W) -> numpy logit. x: numpy [0,1]. Döndürür: x_adv (numpy)."""
    rng = rng or np.random.RandomState(0)
    n, c, h, w = x.shape
    xa = np.clip(x + eps * rng.choice([-1.0, 1.0], size=(n, c, 1, w)), 0, 1).astype(np.float32)
    marj = kenar_kaybi(mantik_fn(xa), y)
    for i in range(n_sorgu):
        kal = np.where(marj > 0)[0]
        if len(kal) == 0:
            break
        s = int(round(math.sqrt(p_secim(p_init, i, n_sorgu) * h * w)))
        s = min(max(s, 1), h - 1)
        yeni = xa[kal].copy()
        for j, k in enumerate(kal):
            hh, ww = rng.randint(0, h - s + 1), rng.randint(0, w - s + 1)
            yeni[j, :, hh:hh + s, ww:ww + s] = np.clip(
                x[k, :, hh:hh + s, ww:ww + s] + eps * rng.choice([-1.0, 1.0], size=(c, 1, 1)), 0, 1)
        m_yeni = kenar_kaybi(mantik_fn(yeni), y[kal])
        iyi = m_yeni < marj[kal]
        xa[kal[iyi]] = yeni[iyi]
        marj[kal[iyi]] = m_yeni[iyi]
    return xa
