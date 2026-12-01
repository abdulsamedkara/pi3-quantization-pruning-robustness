"""Modeller: CIFAR-10'a uyarlanmış MobileNetV2.

Tasarım kararları (rapora gerekçe olarak girer):
- Normalizasyon modelin İÇİNDE. Model 0-1 aralığında piksel alır; saldırı epsilonları (ör. 8/255)
  bu ölçekte tanımlanır ve ONNX'e çevirirken de aynı yapı korunur.
- Varyant "B" (varsayılan): yalnızca ilk evrişimin adımı (stride) 2 -> 1. Toplam küçültme 32 -> 16 kat.
- Varyant "A": ilk evrişim + 24 kanallı ilk blok adımları 1. Toplam küçültme 8 kat; MAC sayısı çok daha fazla.
- Ağırlıklar sıfırdan (weights=None); dışarıdan ağırlık indirilmez.
"""
import torch
import torch.nn as nn
import torchvision


class NormalizeIcinde(nn.Module):
    """x (0-1 aralığı) -> (x - ortalama) / std. Ortalama/std sabit tampon olarak saklanır."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def mobilenetv2_cifar(mean, std, varyant="B", num_classes=10):
    m = torchvision.models.mobilenet_v2(weights=None, num_classes=num_classes)
    # İlk evrişim: Conv(3->32, stride 2)
    first = m.features[0][0]
    assert isinstance(first, nn.Conv2d) and first.stride == (2, 2), "beklenmeyen ilk evrişim"
    first.stride = (1, 1)
    if varyant == "A":
        blk = m.features[2].conv[1][0]  # 24 kanallı ilk blokun depthwise evrişimi
        assert isinstance(blk, nn.Conv2d) and blk.stride == (2, 2), "beklenmeyen blok"
        blk.stride = (1, 1)
    elif varyant != "B":
        raise ValueError("varyant 'A' veya 'B' olmalı")
    return nn.Sequential(NormalizeIcinde(mean, std), m)


def parametre_sayisi(model):
    return sum(p.numel() for p in model.parameters())
