# Raspberry Pi 3 Kurulum Kontrol Listesi (genel; adımlar cihazda doğrulanacak)

Bu liste bir iskelettir; hiçbir adım bu cihazda henüz denenmedi. Her adımdan sonra çıktıyı `olcumler/pi_kurulum_notlari.txt` dosyasına yaz (komut, çıktı, tarih).

## 0. Kayıt
- [ ] Tam model (kart üzerinde yazar): 3 B / 3 B+  →  `cat /proc/device-tree/model`
- [ ] microSD kapasitesi, güç adaptörü (5 V, ≥ 2,5 A), ağ (kablo/Wi-Fi), soğutucu var mı
- [ ] Başlangıç sıcaklığı ve frekans (boşta)

## 1. İşletim sistemi
- [ ] 64 bit olduğunu doğrula: `uname -m` (beklenen: aarch64). Değilse 64 bit sürümü kurmayı kullanıcıyla konuş (kart yeniden yazılır, veri silinir, **önce sor**).
- [ ] Güncel paket listesi, Python sürümü: `python3 --version`
- [ ] SSH açık, laptoptan bağlanılabiliyor

## 2. Çalışma ortamı
- [ ] Sanal ortam (venv) oluştur; sürümleri kaydet (`pip freeze`)
- [ ] Çalışma zamanı kurulumu: LiteRT/TFLite **ve/veya** ONNX Runtime. Hangisinin Pi 3 + bu OS'ta kurulabildiğini dene ve kaydet (önce paket adı ve sürüm uyumluluğunu resmî dokümandan doğrula)
- [ ] Çok küçük bir deneme modeliyle "çıkarım çalışıyor" testi

## 3. Ölçüm düzeni (tekrarlanabilirlik)
- [ ] Ölçüm sırasında tek iş yükü (arka plan servislerini kaydet/kapat)
- [ ] İş parçacığı sayısını sabitle ve kaydet; batch = 1
- [ ] Her ölçüm turunda: `vcgencmd measure_temp`, `vcgencmd get_throttled`, `vcgencmd measure_clock arm`
- [ ] Isınma: ilk N çıkarımı at; sıcaklık kararlı değilse bekle
- [ ] Güç kaynağı değişmesin; kısma (throttling) olursa ölçümü işaretle

## 4. Ölçüm CSV sütunları (öneri)
`tarih, model, yapilandirma, cihaz, runtime_surum, tohum, batch, thread, tekrar_no, gecikme_ms, sicaklik_c, throttled, notlar`

## Notlar
- Enerji ölçümü için güç ölçer gerekir; yoksa enerji raporlanmaz.
- Eldeki 1 GB'lık cihazın sınırı: büyük modeller bellekte sığmayabilir; bellek kullanımını da kaydet.
