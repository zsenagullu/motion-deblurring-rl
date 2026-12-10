"""Görüntü kalitesi değerlendirme metrikleri (PSNR ve SSIM) modülü."""

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _validate_image_pair(
    reference: np.ndarray,
    test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Referans ve test görüntülerini doğrular ve float64 dizilerine dönüştürür.

    Args:
        reference: ``[0, 1]`` aralığında referans (net) gri görüntü.
        test: ``[0, 1]`` aralığında karşılaştırılacak gri görüntü.

    Returns:
        Doğrulanmış ``(reference_array, test_array)`` çifti.

    Raises:
        ValueError: Görüntüler iki boyutlu değilse veya boyutları eşleşmiyorsa
            fırlatılır.
    """
    ref_array = np.asarray(reference, dtype=np.float64)
    test_array = np.asarray(test, dtype=np.float64)

    if ref_array.ndim != 2 or test_array.ndim != 2:
        raise ValueError("Referans ve test görüntüleri iki boyutlu gri diziler olmalıdır.")
    if ref_array.shape != test_array.shape:
        raise ValueError(
            f"Görüntü boyutları eşleşmiyor: referans={ref_array.shape}, test={test_array.shape}."
        )

    return ref_array, test_array


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Referans görüntüye göre Tepe Sinyal-Gürültü Oranını (PSNR, dB) hesaplar.

    Args:
        reference: ``[0, 1]`` aralığında iki boyutlu ``float`` referans görüntü.
        test: ``[0, 1]`` aralığında iki boyutlu ``float`` test görüntüsü.

    Returns:
        Desibel (dB) cinsinden PSNR değeri.
    """
    ref_array, test_array = _validate_image_pair(reference, test)
    return float(peak_signal_noise_ratio(ref_array, test_array, data_range=1.0))


def ssim(reference: np.ndarray, test: np.ndarray) -> float:
    """Referans görüntüye göre Yapısal Benzerlik İndeksini (SSIM) hesaplar.

    Args:
        reference: ``[0, 1]`` aralığında iki boyutlu ``float`` referans görüntü.
        test: ``[0, 1]`` aralığında iki boyutlu ``float`` test görüntüsü.

    Returns:
        ``[-1, 1]`` (tipik olarak ``[0, 1]``) aralığında SSIM değeri.
    """
    ref_array, test_array = _validate_image_pair(reference, test)
    return float(structural_similarity(ref_array, test_array, data_range=1.0))
