"""Veri seti hazırlama, doğrusal hareket bulanıklığı PSF üretimi ve bulanıklaştırma modülü."""

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, rotate

DEFAULT_BLUR_LENGTHS: tuple[int, ...] = (5, 9, 15, 21, 31)
DEFAULT_BLUR_ANGLE: float = 0.0


def convert_to_grayscale(
    input_dir: Path | str = "data/original",
    output_dir: Path | str = "data/gray",
) -> list[Path]:
    """Orijinal PNG görüntülerini gri tonlamaya çevirir ve hedef klasöre kaydeder.

    Klasördeki tüm görüntülerin aynı boyutta olup olmadığını kontrol eder.
    İlk görüntüden farklı boyuta sahip bir görüntü bulunursa dosya adıyla birlikte
    uyarı yazdırır ancak işlemi durdurmaz.

    Args:
        input_dir: Orijinal PNG görüntülerinin bulunduğu klasör yolu.
        output_dir: Gri tonlamalı PNG görüntülerinin kaydedileceği klasör yolu.

    Returns:
        Kaydedilen gri tonlamalı görüntü dosyalarının yol listesi.
    """
    source_path = Path(input_dir)
    target_path = Path(output_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    png_files = sorted(
        file_path
        for file_path in source_path.iterdir()
        if file_path.is_file() and file_path.suffix.lower() == ".png"
    )

    saved_paths: list[Path] = []
    reference_size: tuple[int, int] | None = None

    for image_path in png_files:
        with Image.open(image_path) as image:
            current_size = image.size
            if reference_size is None:
                reference_size = current_size
            elif current_size != reference_size:
                print(
                    f"Uyarı: '{image_path.name}' farklı boyutta "
                    f"({current_size[0]}x{current_size[1]}), "
                    f"beklenen boyut: {reference_size[0]}x{reference_size[1]}."
                )

            gray_image = image.convert("L")
            output_file = target_path / image_path.name
            gray_image.save(output_file, format="PNG")
            saved_paths.append(output_file)

    return saved_paths


def create_motion_blur_psf(length: int, angle: float = 0.0) -> np.ndarray:
    """Doğrusal hareket bulanıklığı için normalize edilmiş PSF (nokta yayılım fonksiyonu) üretir.

    Args:
        length: Hareket bulanıklığı uzunluğu (piksel cinsinden, en az 1 olmalıdır).
        angle: Hareket açısı (derece cinsinden, saat yönünün tersine).

    Returns:
        Elemanlarının toplamı 1'e eşit olan iki boyutlu `float64` PSF matrisi.

    Raises:
        ValueError: `length` değeri 1'den küçükse fırlatılır.
    """
    if length < 1:
        raise ValueError("PSF uzunluğu en az 1 piksel olmalıdır.")

    # Simetrik merkezleme için tek boyutlu çekirdek genişliği kullanılır.
    kernel_size = length if length % 2 == 1 else length + 1
    psf = np.zeros((kernel_size, kernel_size), dtype=np.float64)
    center = kernel_size // 2

    if length % 2 == 1:
        psf[center, :] = 1.0
    else:
        psf[center, 1:-1] = 1.0
        psf[center, 0] = 0.5
        psf[center, -1] = 0.5

    normalized_angle = angle % 180.0
    if normalized_angle != 0.0:
        psf = rotate(
            psf,
            angle=normalized_angle,
            reshape=False,
            order=1,
            mode="constant",
            cval=0.0,
        )
        psf = np.clip(psf, 0.0, None)

    psf_sum = psf.sum()
    if psf_sum == 0.0:
        raise ValueError("Üretilen PSF toplamı sıfır olamaz.")

    return psf / psf_sum


def apply_motion_blur_dataset(
    input_dir: Path | str = "data/gray",
    output_dir: Path | str = "data/blurred",
    lengths: Sequence[int] = DEFAULT_BLUR_LENGTHS,
    angle: float = DEFAULT_BLUR_ANGLE,
) -> list[Path]:
    """Gri tonlamalı görüntülere belirtilen seviyelerde doğrusal hareket bulanıklığı uygular.

    Evrişim sırasında kenar etkilerini azaltmak için yansıtmalı (`reflect`) padding
    kullanır ve çıktıları `<görüntüadı>_L<uzunluk>.png` biçiminde kaydeder.

    Args:
        input_dir: Gri tonlamalı PNG görüntülerinin bulunduğu klasör yolu.
        output_dir: Bulanıklaştırılmış görüntülerin kaydedileceği klasör yolu.
        lengths: Uygulanacak PSF uzunlukları (varsayılan: 5, 9, 15, 21, 31).
        angle: Hareket bulanıklığı açısı (varsayılan: 0.0 derece).

    Returns:
        Kaydedilen bulanık görüntü dosyalarının yol listesi.
    """
    source_path = Path(input_dir)
    target_path = Path(output_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    gray_files = sorted(
        file_path
        for file_path in source_path.iterdir()
        if file_path.is_file() and file_path.suffix.lower() == ".png"
    )

    psf_by_length = {
        length: create_motion_blur_psf(length=length, angle=angle)
        for length in lengths
    }

    saved_paths: list[Path] = []

    for image_path in gray_files:
        with Image.open(image_path) as image:
            image_array = np.asarray(image.convert("L"), dtype=np.float64)

        for length, psf in psf_by_length.items():
            blurred_array = convolve(image_array, psf, mode="reflect")
            blurred_uint8 = np.clip(np.rint(blurred_array), 0, 255).astype(np.uint8)

            output_file = target_path / f"{image_path.stem}_L{length}.png"
            Image.fromarray(blurred_uint8, mode="L").save(output_file, format="PNG")
            saved_paths.append(output_file)

    return saved_paths
