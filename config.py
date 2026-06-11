"""
config.py
=========
Proje genelindeki yapılandırma sabitleri.
Tüm betikler buradan içe aktarır; değişiklik tek noktadan yapılır.
"""

import pathlib
import torch


def _is_colab() -> bool:
    """Google Colab ortamında çalışıp çalışmadığını döndürür."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


# ── Dizinler ──────────────────────────────────────────────────────────────────
# Colab'da: /content altında çalışır (GPU eğitimi)
# Lokalde:  proje kök dizini altında çalışır (VSCode geliştirme)
if _is_colab():
    BASE_DIR = pathlib.Path("/content")
else:
    BASE_DIR = pathlib.Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR   = DATASET_DIR / "train"
VAL_DIR     = DATASET_DIR / "val"
RAW_DIR     = BASE_DIR / "raw_downloads"
OUTPUT_DIR  = BASE_DIR / "outputs"
MODEL_PATH  = OUTPUT_DIR / "best_model.pth"

# ── Sınıflar ──────────────────────────────────────────────────────────────────
# ImageFolder alfabetik sıralamasına göre sabitlenmiştir.
CLASS_NAMES: list[str] = [
    "ACIK_TEKERLEKLI",
    "HATCHBACK",
    "MICRO",
    "PICK_UP",
    "SEDAN",
    "STATION_WAGON",
    "SUV",
    "VAN",
]
NUM_CLASSES: int = len(CLASS_NAMES)

# Sınıf adından indekse ve indeksten sınıf adına hızlı erişim
CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(CLASS_NAMES)}

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_NAME  = "efficientnet_b2"
IMG_SIZE    = 260          # EfficientNet-B2 varsayılan giriş çözünürlüğü
IN_FEATURES = 1408         # EfficientNet-B2 classifier girişi

# ImageNet normalizasyon parametreleri
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ── Eğitim ────────────────────────────────────────────────────────────────────
BATCH_SIZE    = 32
NUM_EPOCHS    = 50
LR            = 1e-4
WEIGHT_DECAY  = 1e-4
PATIENCE      = 7           # EarlyStopping: art arda iyileşme olmayan epoch sayısı
LABEL_SMOOTH  = 0.1         # CrossEntropyLoss label smoothing katsayısı
WARMUP_EPOCHS = 3           # LR warm-up süresi (epoch)

# ── Cihaz ─────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Veri hazırlama ────────────────────────────────────────────────────────────
TRAIN_RATIO   = 0.80
RANDOM_SEED   = 42
IMAGE_EXTENSIONS    = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_RECOMMENDED     = 300   # Sınıf başına minimum önerilen görüntü sayısı
MAX_SAMPLES_PER_CLASS = 1200  # Undersampling: sınıf başına maksimum görüntü sayısı
