"""
predict.py
========
Tahmin Scripti - Toplu Tahmin
"""

import argparse
import pathlib
import sys
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import torchvision.transforms.functional as TF
from PIL import Image

from config import (
    MODEL_PATH as DEFAULT_MODEL_PATH,
    IMG_SIZE, IMAGENET_MEAN, IMAGENET_STD,
    IDX_TO_CLASS, IMAGE_EXTENSIONS, DEVICE,
    NUM_CLASSES, IN_FEATURES,
)

OUTPUT_FILE = pathlib.Path(__file__).resolve().parent / "predictions.txt"

# Sınıf dizini → sınıf kimliği (1-8, ImageFolder alfabetik sırası)
# Harici değerlendirme scriptleriyle uyumluluk için korunur.
IDX_TO_CLASS_ID: dict[int, int] = {0: 5, 1: 7, 2: 4, 3: 8, 4: 6, 5: 3, 6: 1, 7: 2}


# ── Model ─────────────────────────────────────────────────────────────────────

def load_model(model_path: pathlib.Path) -> nn.Module:
    """
    EfficientNet-B2 mimarisini kurar ve kaydedilmiş ağırlıkları yükler.

    Args:
        model_path: .pth dosyasının konumu

    Returns:
        Evaluation modunda model
    """
    if not model_path.exists():
        sys.exit(f"Model bulunamadı: {model_path}")

    model = models.efficientnet_b2(weights=None)
    model.classifier[1] = nn.Linear(IN_FEATURES, NUM_CLASSES)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE).eval()
    print(f"Model yüklendi: {model_path} [{DEVICE}]")
    return model


# ── Inference ─────────────────────────────────────────────────────────────────

_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def _predict_tta(model: nn.Module, img: Image.Image) -> torch.Tensor:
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
    return probs.cpu()


def predict_single(
    model: nn.Module,
    image_path: pathlib.Path,
) -> tuple[int, str, int, float] | None:
    """
    Tek görüntü için tahmin yapar.

    Returns:
        (model_idx, class_name, class_id, confidence) veya None (hata durumunda)
    """
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as exc:
        print(f"  Uyarı — açılamadı ({image_path.name}): {exc}")
        return None

    probs      = _predict_tta(model, img)
    model_idx  = int(probs.argmax().item())
    confidence = float(probs[model_idx])

    return model_idx, IDX_TO_CLASS[model_idx], IDX_TO_CLASS_ID[model_idx], confidence


def predict_batch(model: nn.Module, test_dir: pathlib.Path) -> None:
    """
    Verilen dizindeki tüm görüntüleri tahmin eder ve predictions.txt yazar.

    Desteklenen yapılar:
        1) Düz dizin:  test_dir/*.jpg  → sadece tahmin
        2) Alt klasör:  test_dir/1/*.jpg ... test_dir/8/*.jpg → tahmin + doğruluk raporu
           Klasör adı (1-8) ground truth class_id olarak kullanılır.

    Çıktı formatı (sekme ayrılmış):
        dosya_adı  SINIF_ADI  class_id=N  confidence=0.XXXX  [✓/✗]
    """
    if not test_dir.exists():
        sys.exit(f"Test dizini bulunamadı: {test_dir}")

    # ── Görüntüleri topla (düz veya alt klasör) ──────────────────────────────
    # class_id → folder_id eşleşmesi (ters mapping)
    CLASS_ID_TO_IDX: dict[int, int] = {v: k for k, v in IDX_TO_CLASS_ID.items()}

    image_entries: list[tuple[pathlib.Path, int | None]] = []  # (path, ground_truth_id or None)

    # Alt klasör yapısı var mı kontrol et (1/ - 8/)
    subdirs = sorted(
        d for d in test_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and 1 <= int(d.name) <= 8
    )

    if subdirs:
        # Alt klasör modu: ground truth biliniyor
        for subdir in subdirs:
            gt_id = int(subdir.name)
            for img in sorted(subdir.iterdir()):
                if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS:
                    image_entries.append((img, gt_id))
    else:
        # Düz dizin modu: ground truth yok
        for img in sorted(test_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS:
                image_entries.append((img, None))

    if not image_entries:
        sys.exit(f"Görüntü bulunamadı: {test_dir}")

    has_gt = image_entries[0][1] is not None

    print(f"\n{len(image_entries)} görüntü bulundu. Tahmin başlıyor...\n")

    if has_gt:
        print(f"{'#':>6}  {'Dosya':<35}  {'Tahmin':<18}  {'Güven':>7}  {'ID':>4}  {'GT':>6}  Sonuç")
    else:
        print(f"{'#':>6}  {'Dosya':<35}  {'Tahmin':<18}  {'Güven':>7}  {'ID':>4}")
    print("─" * 90)

    lines: list[str] = []
    errors: list[str] = []
    correct = 0
    total = 0

    # Sınıf bazlı istatistikler
    class_correct: dict[int, int] = Counter()
    class_total: dict[int, int] = Counter()
    prev_gt_id = None

    for i, (img_path, gt_id) in enumerate(image_entries, 1):
        # Klasör değiştiğinde boş satır ekle
        if has_gt and prev_gt_id is not None and gt_id != prev_gt_id:
            print()
        prev_gt_id = gt_id

        result = predict_single(model, img_path)
        if result is None:
            errors.append(img_path.name)
            continue

        _, class_name, pred_id, confidence = result

        if has_gt:
            is_correct = pred_id == gt_id
            total += 1
            class_total[gt_id] += 1
            if is_correct:
                correct += 1
                class_correct[gt_id] += 1
            mark = "✓" if is_correct else "✗"
            line = f"{img_path.name}\t{class_name}\tconfidence={confidence:.4f}\tclass_id={pred_id}\tgt={gt_id}\t{mark}"
            print(f"[{i:>4}]  {img_path.name:<35}  {class_name:<18}  {confidence:>7.2%}  {pred_id:>4}  {gt_id:>6}  {mark}")
        else:
            line = f"{img_path.name}\t{class_name}\tconfidence={confidence:.4f}\tclass_id={pred_id}"
            print(f"[{i:>4}]  {img_path.name:<35}  {class_name:<18}  {confidence:>7.2%}  {pred_id:>4}")

        lines.append(line)

    OUTPUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("─" * 90)
    print(f"Tahmin  : {len(lines)}")
    print(f"Hata    : {len(errors)}")
    print(f"Çıktı   : {OUTPUT_FILE}")

    # ── Sınıf dağılımı ───────────────────────────────────────────────────────
    dist = Counter(l.split("\t")[1] for l in lines)
    print("\nSınıf dağılımı:")
    for cls_name in sorted(dist):
        cid = IDX_TO_CLASS_ID[next(k for k, v in IDX_TO_CLASS.items() if v == cls_name)]
        print(f"  [{cid}] {cls_name:<20}: {dist[cls_name]}")

    # ── Doğruluk raporu (ground truth varsa) ─────────────────────────────────
    if has_gt and total > 0:
        # class_id → sınıf adı eşleşme tablosu
        cid_to_name: dict[int, str] = {}
        for idx, cid in IDX_TO_CLASS_ID.items():
            cid_to_name[cid] = IDX_TO_CLASS[idx]

        print("\n" + "═" * 60)
        print("  DOĞRULUK RAPORU")
        print("═" * 60)
        print(f"  {'ID':>4}  {'Sınıf':<20}  {'Doğru':>6}  {'Toplam':>7}  {'Oran':>8}")
        print("  " + "─" * 52)

        all_gt_ids = sorted(class_total.keys())
        for gt_id in all_gt_ids:
            c = class_correct.get(gt_id, 0)
            t = class_total[gt_id]
            name = cid_to_name.get(gt_id, f"ID-{gt_id}")
            acc = c / t if t > 0 else 0
            print(f"  {gt_id:>4}  {name:<20}  {c:>6}  {t:>7}  {acc:>7.1%}")

        print("  " + "─" * 52)
        overall_acc = correct / total
        print(f"  {'':>4}  {'GENEL':<20}  {correct:>6}  {total:>7}  {overall_acc:>7.1%}")
        print("═" * 60)
        print(f"\n  ✓ Doğru: {correct}  |  ✗ Yanlış: {total - correct}  |  Toplam: {total}")
        print(f"  Genel Doğruluk: {overall_acc:.2%}\n")


# ── Giriş noktası ─────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Araba Gövde Tipi Sınıflandırma — Toplu Tahmin"
    )
    parser.add_argument(
        "--test_dir",
        default="/content/test_images",
        help="Tahmin yapılacak görüntü dizini",
    )
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Model ağırlık dosyası (.pth)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  Araba Gövde Tipi Sınıflandırma — Toplu Tahmin")
    print("=" * 60 + "\n")

    model = load_model(pathlib.Path(args.model))
    predict_batch(model, pathlib.Path(args.test_dir))


if __name__ == "__main__":
    main()
