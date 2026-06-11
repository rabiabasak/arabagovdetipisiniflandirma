"""
train.py
========
Araba gövde tipi sınıflandırma modeli eğitimi.
Mimari: EfficientNet-B2 (ImageNet ön-eğitimli, tam ince ayar)
"""

import pathlib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
from sklearn.metrics import f1_score, classification_report, confusion_matrix

from config import (
    TRAIN_DIR, VAL_DIR, OUTPUT_DIR, MODEL_PATH,
    BATCH_SIZE, NUM_EPOCHS, LR, WEIGHT_DECAY, PATIENCE,
    NUM_CLASSES, IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    DEVICE, LABEL_SMOOTH, WARMUP_EPOCHS,
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Colab GPU optimizasyonu: cudnn autotuner en hızlı conv algoritmasını seçer
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
else:
    print(
        "\n[UYARI] GPU bulunamadı!"
    )

USE_AMP = torch.cuda.is_available()   # AMP sadece CUDA'da etkin


# ── Veri dönüşümleri ──────────────────────────────────────────────────────────

train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.1),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.2),
    transforms.RandomAdjustSharpness(sharpness_factor=0.5, p=0.15),
    transforms.RandomAutocontrast(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ── Veri yükleyiciler ─────────────────────────────────────────────────────────

def build_dataloaders() -> tuple[DataLoader, DataLoader, list[str]]:
    """
    Train ve validation DataLoader nesnelerini oluşturur.

    Train setinde WeightedRandomSampler kullanarak sınıf dengesizliğini
    mini-batch düzeyinde azaltır. Validation seti karışımsız yüklenir.

    Returns:
        train_loader: Eğitim veri yükleyicisi
        val_loader:   Doğrulama veri yükleyicisi
        class_names:  ImageFolder'ın belirlediği alfabetik sınıf listesi
    """
    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transforms)
    val_dataset   = datasets.ImageFolder(VAL_DIR,   transform=val_transforms)

    class_names = train_dataset.classes
    assert len(class_names) == NUM_CLASSES, (
        f"Beklenen {NUM_CLASSES} sınıf, bulunan: {len(class_names)}"
    )

    targets       = [label for _, label in train_dataset.samples]
    class_counts  = np.bincount(targets)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[t] for t in targets]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=2,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=pin,
    )

    print(f"Sınıflar      : {class_names}")
    print(f"Sınıf dağılımı: {dict(zip(class_names, class_counts))}")
    print(f"Dengesizlik   : {class_counts.max() / class_counts.min():.1f}x\n")

    return train_loader, val_loader, class_names


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model() -> nn.Module:
    """
    EfficientNet-B2'yi ImageNet ağırlıklarıyla yükler ve
    son sınıflandırıcı katmanını NUM_CLASSES çıkışına göre ayarlar.

    Returns:
        Eğitime hazır model (DEVICE üzerinde)
    """
    model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model         : EfficientNet-B2")
    print(f"Parametreler  : {total:,} toplam / {trainable:,} eğitilebilir\n")

    return model.to(DEVICE)


# ── Eğitim döngüsü ────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
) -> tuple[float, float]:
    """
    Tek epoch eğitim adımı. GPU mevcutsa AMP (float16) ile çalışır.

    Returns:
        avg_loss: Epoch ortalama kaybı
        accuracy: Epoch doğruluğu (%)
    """
    model.train()
    running_loss = correct = total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        with torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
            outputs = model(images)
            loss    = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        _, predicted  = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)

    return running_loss / total, 100.0 * correct / total


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """
    Validation seti üzerinde model değerlendirmesi.

    Returns:
        avg_loss, accuracy, predictions, ground_truth
    """
    model.eval()
    running_loss = correct = total = 0
    all_preds, all_labels = [], []

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss    = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted  = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return (
        running_loss / total,
        100.0 * correct / total,
        np.array(all_preds),
        np.array(all_labels),
    )


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> dict:
    """
    Ana eğitim döngüsü.

    Optimizer : AdamW
    Scheduler : Lineer warm-up + CosineAnnealingLR
    Erken dur : Val macro-F1'e göre patience tabanlı
    Kayıt     : En yüksek val F1'de best_model.pth

    Returns:
        history: train/val loss ve accuracy geçmişi
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler    = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    if USE_AMP:
        print(f"AMP           : Etkin ")

    def lr_lambda(epoch: int) -> float:
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        progress = (epoch - WARMUP_EPOCHS) / max(NUM_EPOCHS - WARMUP_EPOCHS, 1)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_f1      = 0.0
    patience_counter = 0

    print(f"Cihaz         : {DEVICE}")
    print(f"Epoch / Batch : {NUM_EPOCHS} / {BATCH_SIZE}")
    print(f"LR / WD       : {LR} / {WEIGHT_DECAY}")
    print(f"Label smooth  : {LABEL_SMOOTH}")
    print("─" * 90)
    print(
        f"{'Epoch':>7}  {'Tr.Loss':>8}  {'Tr.Acc':>7}  "
        f"{'Val.Loss':>9}  {'Val.Acc':>8}  {'Val.F1':>7}  {'LR':>9}"
    )
    print("─" * 90)

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler
        )
        val_loss, val_acc, val_preds, val_labels = evaluate(model, val_loader, criterion)
        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        val_f1     = f1_score(val_labels, val_preds, average="macro", zero_division=0)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"[{epoch:>3}/{NUM_EPOCHS}]  "
            f"{train_loss:>8.4f}  {train_acc:>6.2f}%  "
            f"{val_loss:>9.4f}  {val_acc:>7.2f}%  "
            f"{val_f1:>7.4f}  {current_lr:>9.2e}"
        )

        if val_f1 > best_val_f1:
            best_val_f1      = val_f1
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"         --> En iyi model kaydedildi (val_f1={best_val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\nEarlyStopping: {PATIENCE} epoch boyunca iyileşme olmadı.")
                break

    print("─" * 90)
    print(f"Eğitim tamamlandı. En iyi val_f1: {best_val_f1:.4f}")
    print(f"Model kaydedildi: {MODEL_PATH}\n")
    return history


# ── Görselleştirme ────────────────────────────────────────────────────────────

def plot_loss_curve(history: dict) -> None:
    """Train ve validation kayıp eğrilerini kaydeder."""
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train")
    plt.plot(epochs, history["val_loss"],   "r-o", markersize=4, label="Validation")
    plt.title("Loss Curve", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    path = OUTPUT_DIR / "loss_curve.png"
    plt.savefig(path, dpi=150); plt.close()
    print(f"Kaydedildi: {path}")


def plot_accuracy_curve(history: dict) -> None:
    """Train ve validation doğruluk eğrilerini kaydeder."""
    epochs = range(1, len(history["train_acc"]) + 1)
    plt.figure(figsize=(9, 5))
    plt.plot(epochs, history["train_acc"], "b-o", markersize=4, label="Train")
    plt.plot(epochs, history["val_acc"],   "r-o", markersize=4, label="Validation")
    plt.title("Accuracy Curve", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy (%)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    path = OUTPUT_DIR / "accuracy_curve.png"
    plt.savefig(path, dpi=150); plt.close()
    print(f"Kaydedildi: {path}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list) -> None:
    """Normalize edilmiş karmaşıklık matrisini kaydeder."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(11, 9))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, vmin=0, vmax=1,
    )
    plt.title("Normalized Confusion Matrix", fontsize=14, fontweight="bold")
    plt.ylabel("Gerçek"); plt.xlabel("Tahmin")
    plt.xticks(rotation=35, ha="right"); plt.yticks(rotation=0)
    plt.tight_layout()
    path = OUTPUT_DIR / "confusion_matrix.png"
    plt.savefig(path, dpi=150); plt.close()
    print(f"Kaydedildi: {path}")


def print_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
) -> None:
    """Sınıf bazlı precision, recall, F1 ve ortalama metrikleri yazdırır."""
    print("\n" + "═" * 70)
    print("  Sınıflandırma Raporu")
    print("═" * 70)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0))
    print(f"  Macro F1    : {f1_score(y_true, y_pred, average='macro',    zero_division=0):.4f}")
    print(f"  Weighted F1 : {f1_score(y_true, y_pred, average='weighted', zero_division=0):.4f}")
    print("═" * 70)


# ── Giriş noktası ─────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 70)
    print("  Araba Gövde Tipi Sınıflandırma — Model Eğitimi")
    print("=" * 70 + "\n")

    if USE_AMP:
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
        print(f"VRAM          : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\n")

    train_loader, val_loader, class_names = build_dataloaders()
    model   = build_model()
    history = train(model, train_loader, val_loader)

    print("En iyi model yükleniyor...")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    _, _, val_preds, val_labels = evaluate(model, val_loader, nn.CrossEntropyLoss())

    plot_loss_curve(history)
    plot_accuracy_curve(history)
    plot_confusion_matrix(val_labels, val_preds, class_names)
    print_classification_report(val_labels, val_preds, class_names)

    print(f"\nTüm çıktılar: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
