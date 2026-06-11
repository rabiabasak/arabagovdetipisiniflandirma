"""
dataset_prep.py
===============
Ham görüntü dizinini stratified %80/%20 train/val bölmesine ayırır.
"""

import shutil
import random
import pathlib
from collections import defaultdict

from PIL import Image, UnidentifiedImageError

from config import (
    DATASET_DIR, TRAIN_DIR, VAL_DIR,
    TRAIN_RATIO, RANDOM_SEED, IMAGE_EXTENSIONS,
    MIN_RECOMMENDED, MAX_SAMPLES_PER_CLASS,
)

TARGET_CLASSES: list[str] = [
    "SUV", "VAN", "STATION_WAGON", "MICRO",
    "ACIK_TEKERLEKLI", "SEDAN", "HATCHBACK", "PICK_UP",
]


# ── Yardımcı fonksiyonlar ─────────────────────────────────────────────────────

def get_image_files(directory: pathlib.Path) -> list[pathlib.Path]:
    """Verilen dizindeki görüntü dosyalarını döndürür (özyinelemesiz)."""
    if not directory.exists():
        return []
    return sorted(
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )


def copy_files(file_list: list[pathlib.Path], destination_dir: pathlib.Path) -> None:
    """Dosya listesini hedef dizine kopyalar; ad çakışmasında prefix ekler."""
    destination_dir.mkdir(parents=True, exist_ok=True)
    for src in file_list:
        dst = destination_dir / src.name
        if dst.exists():
            dst = destination_dir / f"dup_{src.parent.name}_{src.name}"
        shutil.copy2(src, dst)


# ── Mevcut bölme kontrolü ────────────────────────────────────────────────────

def check_existing_split() -> bool:
    """
    train/ ve val/ dizinlerinin zaten mevcut olup olmadığını kontrol eder.

    Returns:
        True  → devam et
        False → kullanıcı iptal etti
    """
    train_exists = TRAIN_DIR.exists() and any(TRAIN_DIR.iterdir())
    val_exists   = VAL_DIR.exists()   and any(VAL_DIR.iterdir())

    if not (train_exists or val_exists):
        return True

    print("Uyarı: train/ veya val/ zaten mevcut.")
    user_input = input("Üzerine yazmak istiyor musunuz? (e/h): ").strip().lower()
    if user_input not in ("e", "evet", "y", "yes"):
        print("İptal edildi.")
        return False

    print("Eski bölme siliniyor...")
    if TRAIN_DIR.exists():
        shutil.rmtree(TRAIN_DIR)
    if VAL_DIR.exists():
        shutil.rmtree(VAL_DIR)
    return True


# ── Bozuk görüntü temizleme ───────────────────────────────────────────────────

def clean_corrupt_images() -> int:
    """
    DATASET_DIR içindeki tüm görüntü dosyalarını PIL.verify() ile kontrol eder.
    Bozuk veya açılamayan dosyaları siler.

    Returns:
        Silinen dosya sayısı
    """
    removed = 0
    checked = 0

    print("Bozuk görüntü taranıyor...")
    for img_path in sorted(DATASET_DIR.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        checked += 1
        try:
            with Image.open(img_path) as img:
                img.verify()
        except (UnidentifiedImageError, Exception):
            rel = img_path.relative_to(DATASET_DIR)
            print(f"  [SIL] {rel}")
            img_path.unlink(missing_ok=True)
            removed += 1

    status = f"{removed} bozuk dosya silindi" if removed else "bozuk dosya bulunamadı"
    print(f"Tarama tamamlandı: {checked} dosya kontrol edildi, {status}.\n")
    return removed


# ── Stratified bölme ─────────────────────────────────────────────────────────

def stratified_split() -> tuple[dict, list[str]]:
    """
    Her sınıf için ayrı ayrı %80/%20 stratified split uygular.

    Her sınıfın hem train hem val setinde orantılı temsil edilmesi
    confusion matrix güvenilirliğini artırır.

    Returns:
        split_stats: {sınıf_adı: {total, train, val}}
        warnings:    Eksik/az örnekli sınıf uyarıları
    """
    random.seed(RANDOM_SEED)
    split_stats: dict = defaultdict(dict)
    warnings: list[str] = []

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Seed: {RANDOM_SEED}  |  Oran: %{int(TRAIN_RATIO*100)}/{int((1-TRAIN_RATIO)*100)}\n")
    print(f"  {'Sınıf':<22} {'Toplam':>8} {'Train':>8} {'Val':>8}")
    print("  " + "─" * 52)

    for cls in TARGET_CLASSES:
        src_dir    = DATASET_DIR / cls
        all_images = get_image_files(src_dir)
        total      = len(all_images)

        if total == 0:
            warnings.append(f"  [EKSIK] '{cls}': Görüntü bulunamadı.")
            split_stats[cls] = {"total": 0, "train": 0, "val": 0}
            continue

        if total > MAX_SAMPLES_PER_CLASS:
            all_images = random.sample(all_images, MAX_SAMPLES_PER_CLASS)
            warnings.append(
                f"  [LIMIT] '{cls}': {total} → {MAX_SAMPLES_PER_CLASS} görüntü "
                f"(undersampling uygulandı)"
            )
            total = MAX_SAMPLES_PER_CLASS

        if total < MIN_RECOMMENDED:
            warnings.append(f"  [AZ]    '{cls}': {total} görüntü (önerilen min: {MIN_RECOMMENDED})")

        shuffled    = all_images.copy()
        random.shuffle(shuffled)
        split_point = min(int(total * TRAIN_RATIO), total - 1)

        train_files = shuffled[:split_point]
        val_files   = shuffled[split_point:]

        copy_files(train_files, TRAIN_DIR / cls)
        copy_files(val_files,   VAL_DIR   / cls)

        split_stats[cls] = {
            "total": total,
            "train": len(train_files),
            "val":   len(val_files),
        }
        print(f"  {cls:<22} {total:>8} {len(train_files):>8} {len(val_files):>8}")

    return dict(split_stats), warnings


# ── Sonuç raporu ─────────────────────────────────────────────────────────────

def print_report(split_stats: dict, warnings: list[str]) -> None:
    """Bölme istatistiklerini ve sınıf dengesizliği analizini yazdırır."""
    print("\n" + "═" * 60)
    print("  Bölme Sonuçları")
    print("═" * 60)
    print(f"  {'Sınıf':<22} {'Toplam':>8} {'Train':>8} {'Val':>8}  Oran")
    print("  " + "─" * 56)

    total_train = total_val = 0
    for cls in TARGET_CLASSES:
        s  = split_stats.get(cls, {"total": 0, "train": 0, "val": 0})
        t, tr, v = s["total"], s["train"], s["val"]
        ratio = f"{tr/t*100:.0f}/{v/t*100:.0f}" if t > 0 else "—"
        print(f"  {cls:<22} {t:>8} {tr:>8} {v:>8}  {ratio}")
        total_train += tr
        total_val   += v

    print("  " + "─" * 56)
    print(f"  {'TOPLAM':<22} {total_train+total_val:>8} {total_train:>8} {total_val:>8}")
    print("═" * 60)

    if warnings:
        print("\nUyarılar:")
        for w in warnings:
            print(w)

    counts = [
        split_stats[c]["train"]
        for c in TARGET_CLASSES
        if split_stats.get(c, {}).get("train", 0) > 0
    ]
    if counts:
        ratio = max(counts) / min(counts)
        print(f"\nDengesizlik oranı (train): {ratio:.2f}x", end="  ")
        if ratio > 3.0:
            print("→ WeightedRandomSampler etkin (train.py)")
        elif ratio > 1.5:
            print("→ Augmentation yeterli")
        else:
            print("→ Dengeli")

    print(f"\nTrain dizini : {TRAIN_DIR}")
    print(f"Val dizini   : {VAL_DIR}\n")


# ── Giriş noktası ────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("  Araba Gövde Tipi — Train/Val Bölme (%80/%20 Stratified)")
    print("=" * 60 + "\n")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"{DATASET_DIR} bulunamadı. "
            "Önce download_data.py çalıştırın."
        )

    if not check_existing_split():
        return

    clean_corrupt_images()
    split_stats, warnings = stratified_split()
    print_report(split_stats, warnings)


if __name__ == "__main__":
    main()
