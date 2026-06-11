<div align="center">

# 🚗 VROOM — Araç Gövde Tipi Sınıflandırma

**EfficientNet-B2 tabanlı derin öğrenme ile 8 farklı araç gövde tipini sınıflandıran yapay zeka projesi**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Flask](https://img.shields.io/badge/Flask-3.0+-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)

<br>

*Farklı kaynaklardan özelleştirilmiş veri seti oluşturularak eğitilen bu model, araç görsellerini gerçek zamanlı olarak sınıflandırır.*

</div>

---

## 📋 İçindekiler

- [Sınıflar](#-sınıflar)
- [Model Mimarisi](#-model-mimarisi)
- [Performans Sonuçları](#-performans-sonuçları)
- [Web Arayüzü (VROOM)](#-web-arayüzü-vroom)
- [Proje Yapısı](#-proje-yapısı)
- [Kurulum ve Kullanım](#-kurulum-ve-kullanım)
- [Veri Seti Kaynakları](#-veri-seti-kaynakları)
- [Teknik Detaylar](#-teknik-detaylar)
- [Geliştirici](#-geliştirici)

---

## 🏷️ Sınıflar

Projede tahmin edilen **8 araba gövde tipi** sınıfı:

| ID | Sınıf | Açıklama |
|----|-------|----------|
| 1 | **SUV** | Yüksek şasili, geniş gövdeli spor araçlar |
| 2 | **VAN** | Ticari ve yolcu taşıma amaçlı kapalı kasa araçlar |
| 3 | **STATION WAGON** | Uzatılmış tavan hattına sahip geniş bagajlı araçlar |
| 4 | **MICRO** | Kompakt şehir içi kullanıma uygun küçük araçlar |
| 5 | **AÇIK TEKERLEKLİ** | Tekerlekleri gövde dışında kalan yarış araçları (F1, IndyCar) |
| 6 | **SEDAN** | Kapalı bagajlı, 3 hacimli klasik otomobiller |
| 7 | **HATCHBACK** | Bagajı kabin ile bütünleşik, 2 hacimli araçlar |
| 8 | **PICK UP** | Açık kasalı, yük taşıma kapasiteli araçlar |

---

## 🧠 Model Mimarisi

```
EfficientNet-B2 (ImageNet Ön-Eğitimli — Transfer Learning)
  └── Classifier: Linear(1408 → 8)
```

| Parametre | Değer |
|-----------|-------|
| **Toplam Parametre** | ~7.7 Milyon |
| **Giriş Çözünürlüğü** | 260 × 260 |
| **Optimizer** | AdamW (lr=1e-4, wd=1e-4) |
| **Scheduler** | Lineer Warm-up (3 epoch) + Cosine Annealing |
| **Loss** | CrossEntropyLoss (Label Smoothing=0.1) |
| **Sınıf Dengesi** | WeightedRandomSampler |
| **Batch Size** | 32 |
| **Early Stopping** | Patience=7 (Val Macro-F1 tabanlı) |
| **Mixed Precision** | AMP (float16) — GPU varsa otomatik etkin |
| **Inference** | 4 varyantlı Test-Time Augmentation (TTA) |

---

## 📊 Performans Sonuçları

### Genel Metrikler

| Metrik | Değer |
|--------|-------|
| **Validation Accuracy** | **96.78%** |
| **Macro F1-Score** | **0.9688** |
| **Weighted F1-Score** | **0.9678** |
| **Macro Precision** | 0.9689 |
| **Macro Recall** | 0.9688 |

### Sınıf Bazlı Sonuçlar

| Sınıf | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| ACIK_TEKERLEKLI | 1.0000 | 0.9917 | 0.9958 | 240 |
| HATCHBACK | 0.9286 | 0.9208 | 0.9247 | 240 |
| MICRO | 0.9841 | 0.9841 | 0.9841 | 126 |
| PICK_UP | 0.9834 | 0.9875 | 0.9854 | 240 |
| SEDAN | 0.9139 | 0.9292 | 0.9215 | 240 |
| STATION_WAGON | 0.9789 | 0.9957 | 0.9872 | 233 |
| SUV | 0.9828 | 0.9542 | 0.9683 | 240 |
| VAN | 0.9793 | 0.9875 | 0.9834 | 240 |

### Veri Seti Dağılımı

| Sınıf | Toplam | Train | Val | Oran |
|-------|--------|-------|-----|------|
| SUV | 1200 | 960 | 240 | 80/20 |
| VAN | 1200 | 960 | 240 | 80/20 |
| STATION_WAGON | 1161 | 928 | 233 | 80/20 |
| MICRO | 630 | 504 | 126 | 80/20 |
| ACIK_TEKERLEKLI | 1200 | 960 | 240 | 80/20 |
| SEDAN | 1200 | 960 | 240 | 80/20 |
| HATCHBACK | 1200 | 960 | 240 | 80/20 |
| PICK_UP | 1200 | 960 | 240 | 80/20 |
| **TOPLAM** | **8991** | **7192** | **1799** | **80/20** |

> **Not:** Sınıf başına 1200 görüntü üst limiti (undersampling) uygulanmıştır. Dengesizlik oranı: 1.90× ile yeterli seviyeye çekilmiştir.

### Eğitim Grafikleri

<div align="center">

**Training & Validation Loss**

![Loss Curve](outputs/loss_curve.png)

**Training & Validation Accuracy**

![Accuracy Curve](outputs/accuracy_curve.png)

**Normalized Confusion Matrix (8×8)**

![Confusion Matrix](outputs/confusion_matrix.png)

</div>

---

## 🖥️ Web Arayüzü (VROOM)

VROOM, eğitilmiş modeli canlı olarak test etmek için geliştirilen **Flask tabanlı modern web arayüzü**dür. Araç fotoğrafı yükleyerek anında sınıflandırma yapabilirsiniz.

### ✨ Arayüz Özellikleri

- 🖼️ **Sürükle & Bırak / Dosya Seçme** ile görüntü yükleme
- 👁️ Yüklenen görüntünün **anlık önizlemesi**
- 🚀 Tek tıkla **"Sınıflandır"** butonu ile tahmin
- 🎯 Tahmin edilen sınıf adı **büyük ve belirgin** şekilde gösterilir
- 📊 Tüm 8 sınıf için **olasılık dağılım çubuğu (bar chart)**
- 🌡️ **Güven skoru göstergesi** (dairesel gauge)
- 🎨 Sınıfa özel **dinamik renk teması**
- ⚡ **Test-Time Augmentation (TTA)** ile güçlendirilmiş tahmin

### 📸 Ekran Görüntüleri

<div align="center">

| | |
|:-:|:-:|
| ![Fotoğraf Yükleme Ekranı](screenshots/upload.png) | ![Fotoğraf Yüklendikten Sonra](screenshots/uploaded.png) |
| **Fotoğraf Yükleme** | **Yükleme Sonrası Önizleme** |

| | |
|:-:|:-:|
| ![Tahmin Sonucu 1](screenshots/result1.png) | ![Tahmin Sonucu 2](screenshots/result2.png) |
| **Tahmin Sonucu — Örnek 1** | **Tahmin Sonucu — Örnek 2** |

| | |
|:-:|:-:|
| ![Tahmin Sonucu 3](screenshots/result3.png) | ![Tahmin Sonucu 4](screenshots/result4.png) |
| **Tahmin Sonucu — Örnek 3** | **Tahmin Sonucu — Örnek 4** |

</div>

---

## 📁 Proje Yapısı

```
arabagovdetipisiniflandirma/
│
├── config.py                    # Merkezi yapılandırma sabitleri
├── download_data.py             # Kaggle veri seti indirme ve sınıf eşleme
├── dataset_prep.py              # Corrupt temizleme + stratified train/val bölme
├── train.py                     # Model eğitimi (AMP, EarlyStopping, WarmupCosine)
├── predict.py                   # Toplu tahmin (TTA ile predictions.txt üretir)
├── AutoVehicleClassifier.ipynb  # Colab notebook (uçtan uca pipeline)
├── requirements.txt             # Python bağımlılıkları
├── .gitignore
│
├── web/                         # Flask web arayüzü
│   ├── app.py                   # Backend — model servisi + TTA
│   └── templates/
│       └── index.html           # Frontend — VROOM arayüzü
│
├── dataset/                     # Eğitim ve doğrulama verileri
│   ├── train/                   # 8 sınıf alt klasörü
│   └── val/                     # 8 sınıf alt klasörü
│
├── outputs/                     # Eğitim çıktıları
│   ├── best_model.pth           # En iyi model ağırlıkları
│   ├── loss_curve.png           # Kayıp eğrisi
│   ├── accuracy_curve.png       # Doğruluk eğrisi
│   └── confusion_matrix.png    # Karmaşıklık matrisi
│
└── screenshots/                 # Web arayüzü ekran görüntüleri
    ├── result1.png
    ├── result2.png
    ├── result3.png
    ├── result4.png
    ├── upload.png
    └── uploaded.png
```

---

## 🚀 Kurulum ve Kullanım

### Gereksinimler

- **Python 3.10+**
- **Google Colab** — Model eğitimi için (T4 GPU önerilir)
- **Lokal ortam** — VSCode + Python (web arayüzü ve diğer işlemler)

```bash
pip install -r requirements.txt
```

### Workflow (Hibrit: Lokal + Colab)

```
┌─────────────────── LOKAL (VSCode) ───────────────────┐
│ 1. python download_data.py    # Kaggle veri indir    │
│ 2. (ek zip'leri dataset/ altına çıkar)               │
│ 3. python dataset_prep.py     # train/val bölme      │
│ 4. dataset/ klasörünü zip'le → Colab'a yükle         │
└──────────────────────────────────────────────────────┘
          ↓ dataset.zip yükle
┌─────────────────── COLAB (GPU) ──────────────────────┐
│ 5. AutoVehicleClassifier.ipynb → Eğitim              │
│ 6. best_model.pth indir                              │
└──────────────────────────────────────────────────────┘
          ↓ best_model.pth indir
┌─────────────────── LOKAL (VSCode) ───────────────────┐
│ 7. outputs/best_model.pth olarak kaydet              │
│ 8. python web/app.py          # Web arayüzü          │
│ 9. python predict.py --test_dir ./testdata           │
└──────────────────────────────────────────────────────┘
```

### 1️⃣ Veri Hazırlama (Lokal)

```bash
# kaggle.json dosyanızı ~/.kaggle/ altına koyun
python download_data.py    # Kaggle veri setlerini indir
python dataset_prep.py     # Stratified train/val bölme
```

### 2️⃣ Model Eğitimi (Colab)

`AutoVehicleClassifier.ipynb` notebook'unu Google Colab'da açın ve sırasıyla çalıştırın.

**Çıktılar:**
| Dosya | Açıklama |
|-------|----------|
| `best_model.pth` | En iyi model ağırlıkları |
| `loss_curve.png` | Training & Validation Loss grafiği |
| `accuracy_curve.png` | Training & Validation Accuracy grafiği |
| `confusion_matrix.png` | 8×8 Normalized Confusion Matrix |

### 3️⃣ Web Arayüzü (Lokal)

```bash
python web/app.py
# → http://localhost:5000
```

Tarayıcınızda VROOM arayüzü açılacaktır. Araç fotoğrafı yükleyip **"Sınıflandır"** butonuna basarak canlı tahmin alabilirsiniz.

### 4️⃣ Toplu Tahmin (Lokal)

```bash
python predict.py --test_dir ./testdata
```

**Çıktı formatı** (`predictions.txt`):
```
goruntu1.jpg	SUV	confidence=0.9441	class_id=1
goruntu2.jpg	SEDAN	confidence=0.8785	class_id=6
```

> **Not:** Test görselleri `1/`-`8/` numaralı alt klasörlerde organize edilirse, script otomatik olarak ground truth karşılaştırması yapar ve sınıf bazlı doğruluk raporu üretir.

---

## 📚 Veri Seti Kaynakları

Proje kapsamında farklı açık kaynaklardan toplanan görsellerle **özelleştirilmiş (customized) bir veri seti** oluşturulmuştur:

| Sınıf | Kaynak | Slug / Yöntem |
|-------|--------|---------------|
| SUV, VAN, SEDAN, HATCHBACK, PICK_UP | Cars Body Type Cropped (Kaggle) | `ademboukhris/cars-body-type-cropped` |
| STATION_WAGON, VAN | Stanford Car Body Type Data (Kaggle) | `mayurmahurkar/stanford-car-body-type-data` |
| ACIK_TEKERLEKLI | Formula One Cars (Kaggle) | `vesuvius13/formula-one-cars`|
| STATION_WAGON | Wagon Dataset (Roboflow) | [main-projects/wagon-zwzh9](https://universe.roboflow.com/main-projects-ceyx1/wagon-zwzh9/dataset/1) → `station_wagon_ek.zip` |
| MICRO | Wikimedia Commons | API script → `micro_ek.zip` |

> **Not:** Sınıflar arası denge sağlanması için hedefli veri toplama yapılmış, ham veri setindeki ~4.6x dengesizlik oranı minimize edilmiştir.

> ⬇️ **Releases:** Aşağıdaki dosyalar repo boyutunu şişirmemek adına GitHub'a dahil edilmemiştir. [Releases](../../releases) sayfasından indirilebilir:
>
> | Dosya | Açıklama |
> |-------|----------|
> | `best_model.pth` | Eğitilmiş model ağırlıkları (~30MB) |
> | `station_wagon_ek.zip` | Station Wagon ek görselleri (~78MB) |
> | `micro_ek_part1.zip` | Micro ek görselleri — 1. parça (~1.14GB) |
> | `micro_ek_part2.zip` | Micro ek görselleri — 2. parça (~1.05GB) |
>
> ⚠️ `micro_ek` dosyalarını kullanmak için: İki zip'i de indirin ve içeriklerini `micro_ek` adlı tek bir klasöre çıkarıp zipleyin.

---

## 🔧 Teknik Detaylar

### Veri Artırma (Data Augmentation)

Eğitim sırasında modelin genelleme kapasitesini artırmak için optimize edilmiş augmentation pipeline'ı:

| Dönüşüm | Parametre | Amaç |
|----------|-----------|------|
| `RandomCrop` | 260px (292→260) | Pozisyon değişkenliği |
| `RandomHorizontalFlip` | p=0.5 | Yatay yansıma |
| `RandomRotation` | ±10° | Hafif açı sapmaları |
| `ColorJitter` | B=0.3, C=0.3, S=0.2, H=0.05 | Işık koşulu değişkenliği |
| `RandomGrayscale` | p=0.1 | Renksiz ortam dayanıklılığı |
| `GaussianBlur` | σ=(0.1, 2.0), p=0.2 | Bulanıklık direnci |
| `RandomAdjustSharpness` | factor=0.5, p=0.15 | Netlik değişkenliği |
| `RandomAutocontrast` | p=0.2 | Kontrast normalizasyonu |

> **Tasarım Kararı:** `RandomPerspective` ve `RandomErasing` dönüşümleri bilinçli olarak çıkarılmıştır. `RandomPerspective` araçların geometrik şekillerini bozarak yanlış öğrenmeye neden olabilir, `RandomErasing` ise açık kasa/bagaj gibi kritik gövde bölgelerini siyah kutularla kapatarak sınıf ayırt edici özelliklerin kaybolmasına yol açabilir.

### Test-Time Augmentation (TTA)

Tahmin sırasında 4 varyant üzerinden olasılık ortalaması alınarak daha güvenilir sonuçlar elde edilir:

| # | Varyant | Açıklama |
|---|---------|----------|
| 1 | Orijinal görüntü | Temel tahmin |
| 2 | Yatay çevirme | Ayna yansıması |
| 3 | Karartma (×0.5) | Düşük ışık simülasyonu |
| 4 | Aydınlatma (×1.5) | Parlak ortam simülasyonu |

### Sınıf Dengesizliği Yönetimi

Ham veri setinde dengesizlik oranı ~4.6x'e ulaşmaktadır. Üç katmanlı strateji ile bu sorun minimize edilmiştir:

1. **Hedefli Veri Toplama** — Az örnekli sınıflar için ek Kaggle/Roboflow/Wikimedia veri setleri
2. **WeightedRandomSampler** — Mini-batch düzeyinde dengeli örnekleme
3. **Label Smoothing (0.1)** — Aşırı güvenli tahminlerin önüne geçme

### Overfitting Önleme Stratejileri

- **EarlyStopping** — 7 epoch boyunca val F1 iyileşmezse eğitim durur
- **Weight Decay (1e-4)** — L2 regularization
- **Label Smoothing (0.1)** — Soft target etiketleri
- **Warm-up + Cosine Annealing** — Stabil öğrenme oranı programı
- **Veri Artırma** — Eğitim setini yapay olarak çeşitlendirme

---

## 👩‍💻 Geliştiriciler

| | İsim | GitHub |
|:-:|---|---|
| 👩‍💻 | **Rabia Başak** | [@rabiabasak](https://github.com/rabiabasak) |
| 👩‍💻 | **Zeynep İrem Onur** | [@zeyneponur](https://github.com/zeyneponur) |

