# Pilot (Küçük Bulgu + Demo) Planı — TASLAK, onay bekliyor

## Amaç
Finalde (Milestone 2) gösterilecek **gerçek, küçük bir bulgu** ve **çalışan bir demo**. Aynı soruyu en küçük kapsamda cevaplar:
> INT8 modeli FP32'ye göre Pi 3 üzerinde ne kadar küçüldü ve hızlandı; temiz doğruluk ve PGD altındaki doğruluk nasıl değişti?

## Kapsam (en küçük)
| Öğe | Değer |
|---|---|
| Model | MobileNetV2 (CIFAR-10'a uyarlanmış) |
| Veri | CIFAR-10 (test: 10 000, saldırı için ≥ 1000 örnek alt küme) |
| Yapılandırma | FP32 (temel), eğitim sonrası INT8; isteğe bağlı: yapısal budama %20 / %50 |
| Saldırı | PGD, en az 2 ε (ε değerleri pilotta belirlenecek, kayıt altına alınacak) |
| Cihaz | Raspberry Pi 3 (boyut, gecikme; sıcaklık/kısma kaydı) |
| Tekrar | Gecikme ≥ 30 tekrar (ısınma sonrası), doğruluk için en az 3 tohum |

Genişletme sırası (zaman kalırsa): ResNet-18 → QAT → yapısal budama → budama+INT8 → FGSM/AutoAttack → CIFAR-100.

## Adımlar
1. **Ortam (laptop):** Python sürümü, PyTorch + CUDA, gerekli paketler; hepsi `requirements` dosyasında sürümleriyle. Veri indirmeden önce kullanıcıya sor.
2. **FP32 temel modeli eğit** (tohum sabit; eğitim ayarları kaydedilsin). Test doğruluğunu ölç.
3. **INT8'e çevir** (eğitim sonrası nicemleme, temsili kalibrasyon verisiyle). Boyut (MB) ve sunucuda doğruluk ölç.
4. **PGD saldırısı:** FP32 modelde (beyaz kutu) ve INT8 için sahte nicemleme üzerinde STE ile örnek üret → gerçek INT8 modelde değerlendir. Saldırı hiperparametrelerini (ε, adım, iterasyon) kaydet. FP32'den aktarım saldırısı ile gradyan maskelemesi kontrolü.
5. **Pi 3 hazırlığı** (`cihaz/PI3_KURULUM.md`): 64 bit işletim sistemi, SSH, çalışma zamanı kurulumu, sıcaklık/kısma komutları.
6. **Cihazda çıkarım:** FP32 ve INT8 modelleri çalıştır; gecikme (ortanca, ort ± std), bellek, sıcaklık; sonuçları `olcumler/` CSV'ye yaz. Aynı modelin cihazdaki doğruluğunun sunucudakiyle uyuştuğunu doğrula.
7. **Demo:** aynı görüntünün temiz ve saldırılı hâli için FP32 ve INT8 tahmini + süresi (cihazda canlı). Betik tek komutla çalışsın.
8. **Sonuç tablosu** (`sonuclar/`): boyut, gecikme, temiz doğruluk, PGD altında doğruluk; FP32 ve INT8 yan yana.

## Kabul ölçütü
Betikler sabit tohumla tekrar çalıştırılınca aynı sonuç; tablodaki her sayı betik çıktısından; hiçbir değer elle yazılmaz. Beklenmeyen sonuç olursa olduğu gibi raporlanır.

## Açık sorular (kullanıcıyla netleştir)
1. Pi tam modeli **3 B mi 3 B+ mı?** (raporda B+ yazıyor: B+ 1,4 GHz, B 1,2 GHz). Fark rapora yansıtılmalı.
2. Pi'de işletim sistemi var mı? 64 bit mi? Bağlantı: SSH mi monitör mü? microSD kapasitesi? Güç adaptörü 5 V / 2,5 A mı?
3. **Çalışma zamanı:** rapor LiteRT (TFLite) birincil, ONNX Runtime yedek diyor. Pi 3 + 64 bit OS'ta hangisinin kurulabildiği **doğrulanmadı**. Pipeline: PyTorch eğitim + dönüştürme mi, doğrudan TF/Keras mı? Önce küçük bir "cihazda çıkarım çalışıyor mu" denemesi öneriliyor (rapordaki risk: çalışma zamanı uyumsuzluğu).
4. Laptop ortamı (Python/PyTorch/CUDA) kontrol edilmedi; 4 GB GPU belleği batch boyutunu sınırlar.
5. Güç ölçer yok → enerji bu pilotta ölçülmeyecek (koşullu hedef).

## Riskler
Çalışma zamanı uyumsuzluğu; Pi 3'ün ısınması/yavaşlığı (ölçüm süresi, kısma); nicemleme benzetimi ile gerçek INT8 arasındaki sayısal fark; INT8'in doğruluğu ve beklenmedik saldırı sonuçları (olduğu gibi raporla).

## Rapora geri dönüş
Pilot sonuçları Milestone 2 raporunda "ön bulgular" olarak, yalnızca gerçekten ölçülenlerle girer. Rapor kaynağı: `D:\ceng\projeler\bitirme_tezi\O4_AraRapor\latex\`.
