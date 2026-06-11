"""
download_data.py
================
Kaggle veri setlerinden görüntü indirir ve proje sınıf yapısına aktarır.
"""

import os
import shutil
import pathlib
import zipfile
from collections import defaultdict

from config import (
    BASE_DIR, DATASET_DIR, RAW_DIR,
    IMAGE_EXTENSIONS,
)

TARGET_CLASSES: list[str] = [
    "SUV", "VAN", "STATION_WAGON", "MICRO",
    "ACIK_TEKERLEKLI", "SEDAN", "HATCHBACK", "PICK_UP",
]

# ── Kaynak → hedef sınıf eşleştirme ──────────────────────────────────────────
# Anahtarlar küçük harfe normalize edilmiş kaynak klasör adlarıdır.
MAPPING: dict[str, str] = {
    # Dataset 1: ademboukhris/cars-body-type-cropped
    "suv":              "SUV",
    "van":              "VAN",
    "sedan":            "SEDAN",
    "hatchback":        "HATCHBACK",
    "pick-up":          "PICK_UP",
    "pickup":           "PICK_UP",
    # Dataset 2: mayurmahurkar/stanford-car-body-type-data
    "wagon":            "STATION_WAGON",
    "station wagon":    "STATION_WAGON",
    "stationwagon":     "STATION_WAGON",
    "minivan":          "VAN",
    "cab":              "PICK_UP",
    # Dataset 3: vesuvius13/formula-one-cars — takım adı bazlı klasörler
    "ferrari f1 car":          "ACIK_TEKERLEKLI",
    "mclaren f1 car":          "ACIK_TEKERLEKLI",
    "mercedes f1 car":         "ACIK_TEKERLEKLI",
    "racing point f1 car":     "ACIK_TEKERLEKLI",
    "red bull racing f1 car":  "ACIK_TEKERLEKLI",
    "renault f1 car":          "ACIK_TEKERLEKLI",
    "williams f1 car":         "ACIK_TEKERLEKLI",
    "alphatauri f1 car":       "ACIK_TEKERLEKLI",
}

SKIP_CLASSES: set[str] = {"convertible", "coupe", "other"}


# ── Kaggle API kurulumu ───────────────────────────────────────────────────────

def setup_kaggle_api() -> None:
    """kaggle.json kimlik dosyasını doğru konuma yerleştirir."""
    kaggle_dir      = pathlib.Path.home() / ".kaggle"
    kaggle_json_dst = kaggle_dir / "kaggle.json"

    # Zaten ~/.kaggle/kaggle.json varsa tekrar kopyalamaya gerek yok (lokal geliştirme)
    if kaggle_json_dst.exists():
        print(f"kaggle.json mevcut: {kaggle_json_dst}")
    else:
        kaggle_json_src = BASE_DIR / "kaggle.json"
        if not kaggle_json_src.exists():
            raise FileNotFoundError(
                f"{kaggle_json_src} bulunamadı.\n"
            )
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(kaggle_json_src, kaggle_json_dst)
        os.chmod(kaggle_json_dst, 0o600)
        print(f"kaggle.json konumlandırıldı: {kaggle_json_dst}")

    try:
        import kaggle  # noqa: F401
    except ImportError:
        os.system("pip install -q kaggle")


# ── Dizin hazırlığı ───────────────────────────────────────────────────────────

def create_target_directories() -> None:
    """Hedef sınıf dizinlerini oluşturur."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for cls in TARGET_CLASSES:
        (DATASET_DIR / cls).mkdir(parents=True, exist_ok=True)
    print(f"Hedef dizinler hazır: {DATASET_DIR}\n")


# ── İndirme ve çıkarma ────────────────────────────────────────────────────────

def download_and_extract(dataset_slug: str, extract_dir: pathlib.Path) -> pathlib.Path:
    """
    Kaggle veri setini indirir ve extract_dir'e açar.

    Args:
        dataset_slug: "kullanici/veri-seti" formatında Kaggle kimliği
        extract_dir:  Zip dosyasının açılacağı dizin

    Returns:
        extract_dir
    """
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"İndiriliyor: {dataset_slug}")

    ret = os.system(
        f"kaggle datasets download -d {dataset_slug} "
        f"--path {extract_dir} --unzip"
    )
    if ret != 0:
        raise RuntimeError(
            f"'{dataset_slug}' indirilemedi.\n"
            "Olası nedenler: erişim izni yok, yanlış slug, internet bağlantısı yok."
        )

    print(f"Tamamlandı: {dataset_slug}\n")
    return extract_dir


# ── Görüntü kopyalama ─────────────────────────────────────────────────────────

def copy_images_from_source(source_root: pathlib.Path, dataset_name: str) -> dict:
    """
    Kaynak dizin ağacını tarayarak MAPPING'e göre hedef sınıf dizinlerine
    görüntüleri kopyalar.

    Args:
        source_root:  İndirilmiş veri setinin kök dizini
        dataset_name: Dosya adı çakışmalarını önlemek için prefix

    Returns:
        stats: {hedef_sınıf: kopyalanan_adet}
    """
    stats: dict = defaultdict(int)
    skipped: set[str] = set()
    unknown: set[str] = set()

    for src_dir in sorted(source_root.rglob("*")):
        if not src_dir.is_dir():
            continue

        key = src_dir.name.lower().strip()

        if key in SKIP_CLASSES:
            skipped.add(src_dir.name)
            continue

        target_class = MAPPING.get(key)
        if target_class is None:
            imgs = [f for f in src_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS]
            if imgs:
                unknown.add(src_dir.name)
            continue

        target_dir = DATASET_DIR / target_class
        for img in src_dir.iterdir():
            if not img.is_file() or img.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            dst = target_dir / f"{dataset_name}_{src_dir.name}_{img.name}"
            if dst.exists():
                continue
            shutil.copy2(img, dst)
            stats[target_class] += 1

    print(f"  {dataset_name} kopyalama özeti:")
    for cls, count in sorted(stats.items()):
        print(f"    {cls:<22}: {count:>4} görüntü")

    if skipped:
        print(f"  Atlanan sınıflar: {sorted(skipped)}")
    if unknown:
        print(f"  Eşleştirilemeyen klasörler: {sorted(unknown)}")

    return dict(stats)


# ── Sonuç raporu ──────────────────────────────────────────────────────────────

def print_final_report() -> None:
    """Her sınıf için toplam görüntü sayısını ve dengesizlik oranını gösterir."""
    MIN_RECOMMENDED = 300

    print("\n" + "═" * 55)
    print("  Veri Seti Durumu")
    print("═" * 55)
    print(f"  {'Sınıf':<22} {'Görüntü':>10}  Durum")
    print("  " + "─" * 48)

    counts: dict[str, int] = {}
    missing: list[str] = []

    for cls in TARGET_CLASSES:
        cls_dir = DATASET_DIR / cls
        count = sum(
            1 for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ) if cls_dir.exists() else 0
        counts[cls] = count

        if count == 0:
            status = "EKSIK"
            missing.append(cls)
        elif count < MIN_RECOMMENDED:
            status = f"AZ ({MIN_RECOMMENDED} önerilir)"
        else:
            status = "Yeterli"

        print(f"  {cls:<22} {count:>10}  {status}")

    total = sum(counts.values())
    print("  " + "─" * 48)
    print(f"  {'TOPLAM':<22} {total:>10}")
    print("═" * 55)

    non_zero = [v for v in counts.values() if v > 0]
    if non_zero:
        ratio = max(non_zero) / min(non_zero)
        print(f"\nDengesizlik oranı: {ratio:.1f}x")
        if ratio > 3.0:
            print("→ Veri setini genişletmek için ek Kaggle veri setleri ekleyin.")

    if missing:
        print(f"\nEksik sınıflar: {missing}")
        print("→ İlgili Kaggle veri setlerini ekleyerek eksik sınıfları tamamlayın.")

    print(f"\nVeri seti dizini: {DATASET_DIR}")
    print("Sonraki adım: dataset_prep.py\n")


# ── Manuel zip çıkarma ────────────────────────────────────────────────────────

_MANUAL_ZIPS: list[tuple[str, str]] = [
    ("station_wagon_ek.zip", "STATION_WAGON"),
    ("micro_ek.zip",         "MICRO"),
]


def extract_manual_zips() -> None:
    """
    Proje kök dizinindeki ek zip dosyalarını ilgili sınıf klasörlerine çıkarır.

    Desteklenen zip'ler:
        - station_wagon_ek.zip → dataset/STATION_WAGON/
        - micro_ek.zip         → dataset/MICRO/

    Her görüntüye kaynak bazlı prefix eklenerek dosya adı çakışması önlenir.
    İşlem sonrası geçici dizin silinir.
    """
    print("\n── Manuel ek zip kontrolü ──────────────────────────────────────────")

    for zip_name, target_class in _MANUAL_ZIPS:
        zip_path = BASE_DIR / zip_name
        if not zip_path.exists():
            print(f"  {zip_name:<25} → bulunamadı, atlanıyor.")
            continue

        target_dir = DATASET_DIR / target_class
        target_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = BASE_DIR / f"_temp_{target_class.lower()}"
        temp_dir.mkdir(exist_ok=True)

        # Zip'i geçici dizine aç
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(temp_dir)

        # Geçerli görüntüleri hedef sınıf dizinine taşı
        moved = 0
        prefix = zip_name.replace(".zip", "")
        for img in temp_dir.rglob("*"):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS:
                dst = target_dir / f"{prefix}_{img.name}"
                if dst.exists():
                    dst = target_dir / f"{prefix}_{img.parent.name}_{img.name}"
                shutil.move(str(img), dst)
                moved += 1

        # Temizlik
        shutil.rmtree(temp_dir)
        zip_path.unlink()
        print(f"  {zip_name:<25} → {moved} görüntü → {target_class}/")

    print()


# ── Giriş noktası ─────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("  Araba Gövde Tipi Sınıflandırma — Veri İndirme")
    print("=" * 60 + "\n")

    setup_kaggle_api()
    create_target_directories()

    datasets = [
        ("ademboukhris/cars-body-type-cropped",       RAW_DIR / "ds1"),
        ("mayurmahurkar/stanford-car-body-type-data",  RAW_DIR / "ds2"),
        ("vesuvius13/formula-one-cars",                RAW_DIR / "ds3_f1_vesuvius"),
    ]

    for slug, extract_dir in datasets:
        try:
            download_and_extract(slug, extract_dir)
            copy_images_from_source(extract_dir, dataset_name=extract_dir.name)
        except RuntimeError as exc:
            print(f"Uyarı: {exc}")
            print("Bu veri seti atlanıyor, devam ediliyor...\n")

    extract_manual_zips()
    print_final_report()


if __name__ == "__main__":
    main()
