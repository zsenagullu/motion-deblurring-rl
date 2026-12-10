"""1. Aşama: Gri tonlama dönüşümü ve kontrollü hareket bulanıklığı test seti oluşturma."""

from pathlib import Path

from src.dataset import (
    DEFAULT_BLUR_ANGLE,
    DEFAULT_BLUR_LENGTHS,
    apply_motion_blur_dataset,
    convert_to_grayscale,
)

ORIGINAL_DIR = Path("data/original")
GRAY_DIR = Path("data/gray")
BLURRED_DIR = Path("data/blurred")


def main() -> None:
    """Gri tonlama dönüşümü ve bulanıklaştırma adımlarını çalıştırıp özet bilgi yazdırır."""
    gray_outputs = convert_to_grayscale(
        input_dir=ORIGINAL_DIR,
        output_dir=GRAY_DIR,
    )
    blurred_outputs = apply_motion_blur_dataset(
        input_dir=GRAY_DIR,
        output_dir=BLURRED_DIR,
        lengths=DEFAULT_BLUR_LENGTHS,
        angle=DEFAULT_BLUR_ANGLE,
    )

    total_outputs = len(gray_outputs) + len(blurred_outputs)
    print(f"İşlenen orijinal görüntü sayısı: {len(gray_outputs)}")
    print(f"Üretilen gri tonlamalı görüntü sayısı ({GRAY_DIR}): {len(gray_outputs)}")
    print(
        f"Üretilen bulanık görüntü sayısı ({BLURRED_DIR}, "
        f"L={list(DEFAULT_BLUR_LENGTHS)}, açı={DEFAULT_BLUR_ANGLE}°): {len(blurred_outputs)}"
    )
    print(f"Toplam üretilen çıktı sayısı: {total_outputs}")


if __name__ == "__main__":
    main()
