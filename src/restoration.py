"""Richardson–Lucy dekonvolüsyon algoritması modülü."""

import numpy as np
from scipy.signal import fftconvolve


def _convolve_reflect_fft(
    image: np.ndarray,
    kernel: np.ndarray,
    flipped: bool = False,
) -> np.ndarray:
    """Yansıtmalı kenar doldurma kullanarak FFT tabanlı iki boyutlu evrişim uygular.

    NumPy'ın ``mode="symmetric"`` kenar doldurma biçimi, 1. aşamada kullanılan
    ``scipy.ndimage.convolve(..., mode="reflect")`` ile matematiksel olarak
    birebir aynıdır. ``fftconvolve(..., mode="valid")`` çağrısı, doldurulmuş
    görüntü üzerinde evrişim yaptıktan sonra sonucu orijinal boyuta kırpar ve
    PSF merkezini kayma olmadan hizalar.

    Args:
        image: İki boyutlu ``float64`` giriş görüntüsü.
        kernel: İki boyutlu ``float64`` PSF çekirdeği.
        flipped: Çekirdeğin ters çevrilmiş (adjoint) PSF olup olmadığı.

    Returns:
        Giriş görüntüsüyle aynı boyutta evrişim sonucu.
    """
    kh, kw = kernel.shape
    if not flipped:
        pad_top = (kh - 1) // 2
        pad_bottom = kh // 2
        pad_left = (kw - 1) // 2
        pad_right = kw // 2
    else:
        pad_top = kh // 2
        pad_bottom = (kh - 1) // 2
        pad_left = kw // 2
        pad_right = (kw - 1) // 2

    padded = np.pad(
        image,
        ((pad_top, pad_bottom), (pad_left, pad_right)),
        mode="symmetric",
    )
    return fftconvolve(padded, kernel, mode="valid")


def richardson_lucy(
    blurred: np.ndarray,
    psf: np.ndarray,
    iterations: int = 30,
) -> np.ndarray:
    """Standart Richardson–Lucy algoritması ile hareket bulanıklığını giderir.

    Her iterasyonda şu çarpımsal güncelleme kuralını uygular:
    ``estimate = estimate * conv(blurred / conv(estimate, psf), psf_flipped)``

    Evrişimler FFT tabanlı olarak gerçekleştirilir ve 1. aşamadaki
    bulanıklaştırmayla tutarlı olması için kenarlarda yansıtmalı padding
    kullanılır.

    Args:
        blurred: ``[0, 1]`` aralığında iki boyutlu ``float`` gri tonlamalı
            bulanık görüntü.
        psf: Elemanları toplamı 1 olan iki boyutlu nokta yayılım fonksiyonu.
        iterations: İterasyon sayısı (varsayılan: 30).

    Returns:
        ``[0, 1]`` aralığına kırpılmış iki boyutlu ``float64`` netleştirilmiş görüntü.

    Raises:
        ValueError: Girdi boyutları, PSF toplamı veya iterasyon sayısı geçersizse
            fırlatılır.
    """
    blurred_array = np.asarray(blurred, dtype=np.float64)
    psf_array = np.asarray(psf, dtype=np.float64)

    if blurred_array.ndim != 2:
        raise ValueError("Bulanık görüntü iki boyutlu gri tonlamalı bir dizi olmalıdır.")
    if psf_array.ndim != 2:
        raise ValueError("PSF iki boyutlu bir dizi olmalıdır.")
    if iterations < 1:
        raise ValueError("İterasyon sayısı en az 1 olmalıdır.")

    psf_sum = psf_array.sum()
    if psf_sum <= 0.0:
        raise ValueError("PSF elemanlarının toplamı pozitif olmalıdır.")
    psf_array = psf_array / psf_sum

    psf_flipped = psf_array[::-1, ::-1]
    eps = 1e-12

    # Başlangıç tahmini olarak bulanık görüntünün kendisi kullanılır.
    estimate = np.maximum(blurred_array.copy(), 0.0)

    for _ in range(iterations):
        convolved_estimate = np.maximum(
            _convolve_reflect_fft(estimate, psf_array, flipped=False),
            0.0,
        )
        relative_blur = blurred_array / (convolved_estimate + eps)
        correction = _convolve_reflect_fft(relative_blur, psf_flipped, flipped=True)
        estimate = np.maximum(estimate * correction, 0.0)

    return np.clip(estimate, 0.0, 1.0)
