"""2. Aşama doğrulama betiği: Richardson–Lucy çıktılarının karşılaştırılması ve görselleştirilmesi."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.restoration import richardson_lucy as skimage_richardson_lucy

from src.dataset import create_motion_blur_psf
from src.restoration import richardson_lucy

IMAGE_NAME = "bogaz"
PSF_LENGTH = 15
PSF_ANGLE = 0.0
COMPARE_ITERATIONS = 30
PLOT_ITERATIONS = (10, 30, 50)

GRAY_PATH = Path(f"data/gray/{IMAGE_NAME}.png")
BLURRED_PATH = Path(f"data/blurred/{IMAGE_NAME}_L{PSF_LENGTH}.png")
OUTPUT_FIGURE_PATH = Path("results/test_rl.png")


def load_gray_float(image_path: Path) -> np.ndarray:
    """Gri tonlamalı PNG görüntüyü [0, 1] aralığında float64 dizi olarak okur.

    Args:
        image_path: Okunacak gri görüntünün dosya yolu.

    Returns:
        ``[0, 1]`` aralığında iki boyutlu ``float64`` görüntü dizisi.
    """
    with Image.open(image_path) as image:
        return np.asarray(image.convert("L"), dtype=np.float64) / 255.0


def save_comparison_figure(
    sharp: np.ndarray,
    blurred: np.ndarray,
    restored_by_iter: dict[int, np.ndarray],
    output_path: Path,
) -> None:
    """Net, bulanık ve farklı iterasyonlardaki RL sonuçlarını yan yana tek şekilde kaydeder.

    Args:
        sharp: Orijinal net gri görüntü.
        blurred: Hareket bulanıklığı uygulanmış gri görüntü.
        restored_by_iter: İterasyon sayısına göre kendi RL çıktıları sözlüğü.
        output_path: Kaydedilecek görsel dosyasının yolu.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    panels: list[tuple[str, np.ndarray]] = [
        ("Net", sharp),
        (f"Bulanık (L={PSF_LENGTH})", blurred),
    ]
    for num_iter in PLOT_ITERATIONS:
        panels.append((f"RL ({num_iter} iterasyon)", restored_by_iter[num_iter]))

    fig, axes = plt.subplots(1, len(panels), figsize=(20, 4.2))
    for axis, (title, img) in zip(axes, panels):
        axis.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        axis.set_title(title, fontsize=11)
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Örnek görüntü üzerinde RL doğrulamasını çalıştırır ve karşılaştırma görselini kaydeder."""
    sharp = load_gray_float(GRAY_PATH)
    blurred = load_gray_float(BLURRED_PATH)
    psf = create_motion_blur_psf(length=PSF_LENGTH, angle=PSF_ANGLE)

    # Doğrulama amaçlı kendi RL ve skimage RL karşılaştırması
    own_rl = richardson_lucy(blurred, psf, iterations=COMPARE_ITERATIONS)
    sk_rl = skimage_richardson_lucy(
        blurred,
        psf,
        num_iter=COMPARE_ITERATIONS,
        clip=True,
    )
    mean_abs_diff = float(np.mean(np.abs(own_rl - sk_rl)))
    margin = PSF_LENGTH * 2
    interior_mad = float(
        np.mean(np.abs(own_rl[margin:-margin, margin:-margin] - sk_rl[margin:-margin, margin:-margin]))
    )

    print(f"Test görüntüsü: {IMAGE_NAME} (PSF uzunluğu={PSF_LENGTH}, açı={PSF_ANGLE}°)")
    print(
        f"Kendi RL ile skimage RL ortalama mutlak farkı "
        f"({COMPARE_ITERATIONS} iterasyon, tüm görüntü): {mean_abs_diff:.6f}"
    )
    print(
        f"İç bölge ortalama mutlak farkı (kenardan {margin} px hariç, "
        f"skimage sıfır-padding farkı hariç): {interior_mad:.6f}"
    )

    restored_by_iter = {
        num_iter: (
            own_rl
            if num_iter == COMPARE_ITERATIONS
            else richardson_lucy(blurred, psf, iterations=num_iter)
        )
        for num_iter in PLOT_ITERATIONS
    }

    save_comparison_figure(sharp, blurred, restored_by_iter, OUTPUT_FIGURE_PATH)
    print(f"Karşılaştırma görseli kaydedildi: {OUTPUT_FIGURE_PATH}")


if __name__ == "__main__":
    main()
