# Richardson–Lucy Algoritması ile Hareket Bulanıklığının Giderilmesi ve Görüntü Kalitesinin Değerlendirilmesi

Bu proje, net görüntülere farklı seviyelerde yapay doğrusal hareket bulanıklığı uygulanarak oluşturulan kontrollü bir test seti üzerinde Richardson–Lucy algoritmasının başarımını PSNR, SSIM ve işlem süresi ölçütleriyle değerlendirmeyi amaçlar.

## Proje Kapsamı

1. `data/original/` içindeki net görüntüler gri tonlamaya dönüştürülür (`data/gray/`).
2. Her gri görüntüye 0° açıda 5 farklı PSF uzunluğunda (`5, 9, 15, 21, 31` piksel) doğrusal hareket bulanıklığı uygulanır (`data/blurred/`).
3. *(Sonraki aşamalar)* Bulanık görüntülere Richardson–Lucy algoritması uygulanır, sonuçlar orijinal görüntülerle PSNR ve SSIM metrikleri üzerinden karşılaştırılır ve işlem süreleri ölçülür.

## Klasör Yapısı

```text
motion-deblurring-rl/
├── data/
│   ├── original/       # 512x512 boyutunda net PNG görüntüler
│   ├── gray/           # Gri tonlamalı PNG görüntüler
│   └── blurred/        # Yapay hareket bulanıklığı uygulanmış PNG görüntüler
├── results/            # Deney çıktıları ve değerlendirme sonuçları
├── src/
│   ├── __init__.py
│   └── dataset.py      # Gri dönüşüm, PSF üretimi ve bulanıklaştırma fonksiyonları
├── main.py             # Proje çalışma noktası
├── prepare_images.py   # Ham fotoğrafları hazırlama betiği
├── requirements.txt    # Gerekli Python paketleri
└── README.md
```

## Kurulum

Sanal ortamı etkinleştirip gerekli bağımlılıkları yükleyin:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma (1. Aşama)

Gri dönüşüm ve kontrollü bulanık test setinin oluşturulması için:

```bash
python3 main.py
```
