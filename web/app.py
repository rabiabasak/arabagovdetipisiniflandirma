"""
app.py
======
Eğitilmiş EfficientNet-B2 modelini sunan Flask web arayüzü.

Kullanım (Colab — ngrok tüneli otomatik kurulur):
    !python web/app.py

Kullanım (yerel):
    python web/app.py
"""

import os
import pathlib
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import torchvision.transforms.functional as TF
from PIL import Image
from flask import Flask, request, jsonify, render_template

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from config import (
    MODEL_PATH, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    IDX_TO_CLASS, NUM_CLASSES, IN_FEATURES, DEVICE,
)

# Sınıf dizini → sınıf kimliği (1-8, harici değerlendirme uyumluluğu)
IDX_TO_CLASS_ID: dict[int, int] = {0: 5, 1: 7, 2: 4, 3: 8, 4: 6, 5: 3, 6: 1, 7: 2}

# Kullanıcıya gösterilen Türkçe sınıf adları
DISPLAY_NAMES: dict[str, str] = {
    "ACIK_TEKERLEKLI": "Açık Tekerlekli",
    "HATCHBACK":       "Hatchback",
    "MICRO":           "Micro",
    "PICK_UP":         "Pick-Up",
    "SEDAN":           "Sedan",
    "STATION_WAGON":   "Station Wagon",
    "SUV":             "SUV",
    "VAN":             "Van",
}

PORT = 5000


# ── Colab tespiti ─────────────────────────────────────────────────────────────

def _is_colab() -> bool:
    """Google Colab ortamında çalışıp çalışmadığını döndürür."""
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


# ── Model yükleme ─────────────────────────────────────────────────────────────

def load_model() -> nn.Module:
    """Uygulama başlangıcında modeli bir kez yükler."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model bulunamadı: {MODEL_PATH}\n"
            "Colab'da eğitimi tamamlayıp best_model.pth dosyasını\n"
            "outputs/ klasörüne yerleştirin."
        )

    m = models.efficientnet_b2(weights=None)
    m.classifier[1] = nn.Linear(IN_FEATURES, NUM_CLASSES)
    m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    m.to(DEVICE).eval()
    print(f"Model yüklendi : {MODEL_PATH} [{DEVICE}]")
    return m


model = load_model()

_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def _predict_tta(img: Image.Image) -> list[float]:
    """4 varyantlı TTA: orijinal + yatay çevirme + karartma + aydınlatma."""
    variants = [
        img,
        TF.hflip(img),
        TF.adjust_brightness(img, 0.5),
        TF.adjust_brightness(img, 1.5),
    ]
    with torch.no_grad():
        probs = torch.stack([
            F.softmax(model(_transform(v).unsqueeze(0).to(DEVICE)), dim=1)[0]
            for v in variants
        ]).mean(0)
    return probs.cpu().tolist()


# ── Flask ─────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict

    Gönderilen görüntü üzerinde sınıflandırma yapar.

    Returns (JSON):
        class_name     : Sınıf adı (büyük harf, iç format)
        display_name   : Kullanıcıya gösterilen Türkçe ad
        class_id       : Sınıf kimliği (1-8, harici uyumluluk)
        confidence     : En yüksek olasılık (%)
        probabilities  : {display_name: olasılık} tüm sınıflar
    """
    if "image" not in request.files:
        return jsonify({"error": "Görüntü dosyası gönderilmedi."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Dosya seçilmedi."}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "Geçersiz görüntü dosyası."}), 400

    probs = _predict_tta(img)

    pred_idx    = int(torch.tensor(probs).argmax().item())
    class_name  = IDX_TO_CLASS[pred_idx]
    class_id    = IDX_TO_CLASS_ID[pred_idx]
    confidence  = round(probs[pred_idx] * 100, 2)

    probabilities = {
        DISPLAY_NAMES[IDX_TO_CLASS[i]]: round(probs[i] * 100, 2)
        for i in range(NUM_CLASSES)
    }

    return jsonify({
        "class_name":    class_name,
        "display_name":  DISPLAY_NAMES[class_name],
        "class_id":      class_id,
        "confidence":    confidence,
        "probabilities": probabilities,
    })


# ── Başlatma ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not _is_colab():
        print(f"\nWeb arayüzü başlatılıyor: http://localhost:{PORT}\n")

    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)

