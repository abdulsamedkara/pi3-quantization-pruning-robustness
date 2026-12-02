# Raspberry Pi'de nicemleme ve budama: doğruluk, hız ve saldırı dayanıklılığı (ön çalışma)

Bitirme tezi ön çalışması (takım kodu: YYI-1065). Soru: Bir görüntü sınıflandırma modelini nicemleme (FP16, INT8) ve budama ile küçülttüğümüzde, **boyut, doğruluk, Raspberry Pi 3 Model B üzerindeki gecikme ve saldırı dayanıklılığı** nasıl değişir?

Bu depodaki her sayı bir betik çıktısından gelmelidir. Çalıştırılmamış bir şey çalıştırılmış gibi yazılmaz.

## Durum

Son güncelleme: 2 Aralık 2026. Bu tablo yalnızca gerçekten yapılanları gösterir.

| İş | Durum |
|---|---|
| Laptop ortamı (Python 3.12, CUDA'lı PyTorch, onnx, onnxruntime) | Kuruldu, GPU çalışıyor |
| CIFAR-10 | İndirildi ve doğrulandı (50 000 eğitim, 10 000 test) |
| FP32 MobileNetV2 eğitim betiği (`kod/egitim.py`) | Yazıldı; durdurup devam etme sınandı |
| Tek epoch süre ölçümü (FP32 / AMP) | Yapıldı (`sonuclar/egitim/zamanlama_*`) |
| FP32 temel modeller, 3 tohum × 100 epoch | Eğitim sürüyor, sonuç henüz yok |
| Birim ve tümleşik testler (`kod/testler/`) | 17 test, hepsi geçiyor (veri bölmesi, model, veri artırma, ölçüler, ONNX dışa aktarım, INT8 hattı); test kümesine dokunmaz |
| Test değerlendirme betiği (`kod/test_degerlendir.py`) | Yazıldı. "Test kümesi bir model dosyası için yalnızca bir kez" kilidi sahte küçük kümeyle sınandı; gerçek test kümesine henüz bakılmadı |
| INT8 (PTQ) dönüştürme betiği (`kod/int8_donustur.py`) | Yazıldı; 1 epoch'lık atılabilir bir modelle işlem hattı denendi (bu sayılar sonuç değildir) |
| Test doğruluğu | Henüz yok |
| INT8 boyut ve doğruluk sonuçları | Henüz yok (eğitim bitince gerçek modellerle) |
| PGD saldırısı (STE ile benzetim, gerçek INT8'de değerlendirme) | Henüz yok |
| Raspberry Pi 3 Model B kurulumu | Yapıldı: Raspberry Pi OS Lite 64 bit, SSH, ONNX Runtime ve LiteRT kuruldu; ONNX Runtime çalışıyor, LiteRT yalnızca içe aktarıldı (`olcumler/`, `kod/pi/`) |
| Raspberry Pi 3 Model B güç ve ısı testi | Yapıldı (`olcumler/pi_guc_testi.txt`): laptop USB beslemesinde düşük voltaj, 5 V / 2,1 A duvar adaptöründe temiz açılış ve 4 çekirdek yükte kısma yok; soğutucu olmadığı için ölçümler 1 iş parçacığıyla planlandı |
| Raspberry Pi 3 Model B gecikme ölçümleri | Henüz yok |

Cihaz: Raspberry Pi 3 Model B Rev 1.2 (kart üzerindeki yazıdan ve cihazda `/proc/device-tree/model` ile doğrulandı).

## Kurulum

Windows, Python 3.12. Proje kökünde:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.13.0+cu126 torchvision==0.28.0+cu126 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install onnx==1.23.2 onnxruntime==1.32.0
```

Tam sürüm listesi `requirements.txt` içindedir. CIFAR-10 `veri/` klasörüne indirilir (depoya girmez):

```powershell
.\.venv\Scripts\python.exe -c "import torchvision; torchvision.datasets.CIFAR10('veri', train=True, download=True); torchvision.datasets.CIFAR10('veri', train=False, download=True)"
```

## Eğitim

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe kod\egitim.py --ad mnv2B_s0_e100 --epochs 100 --seed 0
```

Yarıda kalırsa aynı ayarlarla `--devam` ekleyerek kaldığı yerden sürdürülür.

- Eğitim 45 000, doğrulama 5 000 örnektir. Bölme sabittir (`--bolme_tohumu`). **Test kümesine bu betikte bakılmaz.**
- Model: MobileNetV2, yalnızca giriş evrişiminin adımı 1 yapılmış (varyant B). Normalizasyon modelin içindedir; model 0–1 aralığında girdi alır.
- Çıktılar `sonuclar/egitim/<ad>/` altına yazılır: `config.json` (ayarlar, sürümler, tohum), `log.csv`, model dosyaları (`*.pt`, depoya girmez).

## Testler

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s kod\testler -v
```

Yalnızca standart kütüphane (`unittest`) kullanılır. INT8 tümleşik testi CIFAR-10 eğitim kümesine ihtiyaç duyar; `veri/` yoksa o testler atlanır.

## Değerlendirme ve INT8

```powershell
# ONNX (FP32) üret, eğitim sonrası INT8 nicemle, boyut ve DOĞRULAMA kümesinde doğruluk raporla
.\.venv\Scripts\python.exe kod\int8_donustur.py --model sonuclar\egitim\mnv2B_s0_e100\best.pt

# Nihai temiz doğruluk: TEST kümesi, bir model dosyası için yalnızca bir kez
.\.venv\Scripts\python.exe kod\test_degerlendir.py --model sonuclar\egitim\mnv2B_s0_e100\best.pt
.\.venv\Scripts\python.exe kod\test_degerlendir.py --model sonuclar\modeller\mnv2B_s0_e100\int8_ptq.onnx
```

- INT8: QDQ biçimi, kanal başına ağırlık ölçeği, statik kalibrasyon. Kalibrasyon resimleri eğitim kümesinden, sabit tohumla seçilir (test kümesinden asla).
- Ayarlar doğrulama kümesine bakılarak seçilebilir; test kümesine bakılarak asla.
- Sonuçlar `sonuclar/boyut.csv`, `sonuclar/test_dogruluk.csv` dosyalarına eklenir; `.onnx` ve `.pt` dosyaları depoya girmez.

## Klasörler

| Klasör | İçerik |
|---|---|
| `kod/` | Betikler (`modeller.py`, `egitim.py`) |
| `plan/` | Pilot planı, devam notları |
| `cihaz/` | Raspberry Pi kurulum kontrol listesi |
| `olcumler/` | Cihaz ölçümleri (CSV) |
| `sonuclar/` | Eğitim kayıtları, tablolar, grafikler |

## Tekrarlanabilirlik

- Rastgele tohum sabit; Python, torch ve CUDA sürümleri her koşuda `config.json` dosyasına yazılır.
- Gecikme ölçümü (planlanan): ısınmadan sonra en az 30 tekrar, ortanca ve ortalama ± std; Raspberry Pi'de sıcaklık ve kısma durumu her ölçümde kaydedilir.
- Güç ölçer olmadığı için enerji ölçülmez; MAC ve BitOPs yalnızca vekil ölçüt olarak ayrı etiketlenecektir.

