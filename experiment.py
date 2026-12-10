"""3. Aşama: 10 görüntü x 5 bulanıklık seviyesi için toplu Richardson–Lucy deneyi ve metrik hesabı."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.dataset import DEFAULT_BLUR_ANGLE, DEFAULT_BLUR_LENGTHS, create_motion_blur_psf
from src.metrics import psnr, ssim
from src.restoration import richardson_lucy

GRAY_DIR = Path("data/gray")
BLURRED_DIR = Path("data/blurred")
RESTORED_DIR = Path("results/restored")
RESULTS_CSV = Path("results/sonuclar.csv")

ITERATIONS = 30
BLUR_LENGTHS = DEFAULT_BLUR_LENGTHS
BLUR_ANGLE = DEFAULT_BLUR_ANGLE


def load_gray_float(image_path: Path) -> np.ndarray:
    """Gri tonlamalı PNG görüntüyü [0, 1] aralığında float64 dizi olarak okur.

    Args:
        image_path: Okunacak PNG dosyasının yolu.

    Returns:
        ``[0, 1]`` aralığında iki boyutlu ``float64`` görüntü dizisi.
    """
    with Image.open(image_path) as image:
        return np.asarray(image.convert("L"), dtype=np.float64) / 255.0


def save_gray_float(image_array: np.ndarray, output_path: Path) -> None:
    """[0, 1] aralığındaki float gri görüntüyü 8-bit PNG olarak kaydeder.

    Args:
        image_array: ``[0, 1]`` aralığında iki boyutlu ``float`` görüntü dizisi.
        output_path: Kaydedilecek PNG dosyasının yolu.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_uint8 = np.clip(np.rint(image_array * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(image_uint8, mode="L").save(output_path, format="PNG")


def run_experiments() -> pd.DataFrame:
    """Tüm gri görüntüler ve bulanıklık seviyeleri için RL deneyini yürütür.

    Her (görüntü, bulanıklık uzunluğu) çifti için:
    - Karşılık gelen PSF'i üretir,
    - Richardson–Lucy algoritmasını çalıştırıp yalnızca RL işlem süresini ölçer,
    - Bulanık ve restore edilmiş görüntülerin PSNR/SSIM değerlerini hesaplar,
    - Restore edilmiş görüntüyü ``results/restored/<goruntu>_L<uzunluk>_rl.png`` olarak kaydeder.

    Returns:
        Tüm deney satırlarını içeren ``pandas.DataFrame`` nesnesi.
    """
    RESTORED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)

    gray_files = sorted(
        file_path
        for file_path in GRAY_DIR.iterdir()
        if file_path.is_file() and file_path.suffix.lower() == ".png"
    )

    total_runs = len(gray_files) * len(BLUR_LENGTHS)
    completed = 0
    records: list[dict[str, object]] = []

    for gray_path in gray_files:
        image_name = gray_path.stem
        sharp_image = load_gray_float(gray_path)

        for length in BLUR_LENGTHS:
            blurred_path = BLURRED_DIR / f"{image_name}_L{length}.png"
            blurred_image = load_gray_float(blurred_path)

            psf = create_motion_blur_psf(length=length, angle=BLUR_ANGLE)

            start_time = time.perf_counter()
            restored_image = richardson_lucy(
                blurred=blurred_image,
                psf=psf,
                iterations=ITERATIONS,
            )
            elapsed_seconds = time.perf_counter() - start_time

            psnr_blurred = psnr(sharp_image, blurred_image)
            ssim_blurred = ssim(sharp_image, blurred_image)
            psnr_restored = psnr(sharp_image, restored_image)
            ssim_restored = ssim(sharp_image, restored_image)

            restored_path = RESTORED_DIR / f"{image_name}_L{length}_rl.png"
            save_gray_float(restored_image, restored_path)

            records.append(
                {
                    "goruntu": image_name,
                    "bulaniklik_uzunlugu": length,
                    "iterasyon": ITERATIONS,
                    "psnr_bulanik": psnr_blurred,
                    "ssim_bulanik": ssim_blurred,
                    "psnr_rl": psnr_restored,
                    "ssim_rl": ssim_restored,
                    "sure_sn": elapsed_seconds,
                }
            )

            completed += 1
            print(f"{completed}/{total_runs} islendi ({image_name}_L{length})")

    results_df = pd.DataFrame(
        records,
        columns=[
            "goruntu",
            "bulaniklik_uzunlugu",
            "iterasyon",
            "psnr_bulanik",
            "ssim_bulanik",
            "psnr_rl",
            "ssim_rl",
            "sure_sn",
        ],
    )
    results_df.to_csv(RESULTS_CSV, index=False)
    return results_df


def print_summary_table(results_df: pd.DataFrame) -> None:
    """Bulanıklık seviyesine göre ortalama metrik ve süre değerlerini tablo olarak yazdırır.

    Args:
        results_df: Deney sonuçlarını içeren ``DataFrame``.
    """
    summary = (
        results_df.groupby("bulaniklik_uzunlugu", as_index=False)[
            ["psnr_bulanik", "psnr_rl", "ssim_bulanik", "ssim_rl", "sure_sn"]
        ]
        .mean()
        .sort_values("bulaniklik_uzunlugu")
    )

    print("\nBulanıklık Seviyesine Göre Ortalama Sonuçlar:")
    header = (
        f"{'L (px)':>6} | {'PSNR Bulanık':>12} | {'PSNR RL':>10} | "
        f"{'SSIM Bulanık':>12} | {'SSIM RL':>10} | {'Süre (sn)':>10}"
    )
    separator = "-" * len(header)
    print(separator)
    print(header)
    print(separator)
    for _, row in summary.iterrows():
        print(
            f"{int(row['bulaniklik_uzunlugu']):>6} | "
            f"{row['psnr_bulanik']:>12.4f} | "
            f"{row['psnr_rl']:>10.4f} | "
            f"{row['ssim_bulanik']:>12.4f} | "
            f"{row['ssim_rl']:>10.4f} | "
            f"{row['sure_sn']:>10.4f}"
        )
    print(separator)


def main() -> None:
    """Toplu deneyi çalıştırır, CSV çıktısını kaydeder ve özet tabloyu yazdırır."""
    results_df = run_experiments()
    print(f"\nTüm sonuçlar kaydedildi: {RESULTS_CSV} ({len(results_df)} kayıt)")
    print_summary_table(results_df)


if __name__ == "__main__":
    main()
