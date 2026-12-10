"""4. Aşama (v2): Rapor formatına uygun, başlıksız (16 cm, 300 dpi, >=10 pt) grafiklerin üretilmesi."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import sobel

RESULTS_CSV = Path("results/sonuclar.csv")
FIGURES_DIR = Path("results/figures_v2")

GRAY_DIR = Path("data/gray")
BLURRED_DIR = Path("data/blurred")
RESTORED_DIR = Path("results/restored")

SAMPLE_IMAGES = ("heykel", "IMG_0153", "bogaz")
SAMPLE_LEVELS = (9, 31)
CROP_SIZE = 128

FIG_WIDTH_CM = 16.0
FIG_WIDTH_IN = FIG_WIDTH_CM / 2.54
DPI = 300
MIN_FONT_PT = 10

COLOR_BLURRED = "#d95f02"
COLOR_RL = "#1b9e77"
COLOR_TIME = "#7570b3"
COLOR_BAR_PSNR = "#2b8cbe"
COLOR_BAR_SSIM = "#1b9e77"


def configure_matplotlib() -> None:
    """Tüm grafikler için sade beyaz arka plan ve en az 10 pt yazı tipi ayarlarını uygular."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": MIN_FONT_PT,
            "axes.labelsize": 10.5,
            "axes.titlesize": 10.5,
            "xtick.labelsize": MIN_FONT_PT,
            "ytick.labelsize": MIN_FONT_PT,
            "legend.fontsize": MIN_FONT_PT,
        }
    )


def load_results(csv_path: Path) -> pd.DataFrame:
    """Deney sonuçları CSV dosyasını okur ve kazanç sütunlarını hesaplar.

    Args:
        csv_path: Okunacak ``sonuclar.csv`` dosyasının yolu.

    Returns:
        ``psnr_kazanc`` ve ``ssim_kazanc`` sütunları eklenmiş ``DataFrame``.
    """
    df = pd.read_csv(csv_path)
    df["psnr_kazanc"] = df["psnr_rl"] - df["psnr_bulanik"]
    df["ssim_kazanc"] = df["ssim_rl"] - df["ssim_bulanik"]
    return df


def load_gray_float(image_path: Path) -> np.ndarray:
    """Gri tonlamalı PNG görüntüyü [0, 1] aralığında float64 dizi olarak okur.

    Args:
        image_path: Okunacak PNG dosyasının yolu.

    Returns:
        ``[0, 1]`` aralığında iki boyutlu ``float64`` görüntü dizisi.
    """
    with Image.open(image_path) as image:
        return np.asarray(image.convert("L"), dtype=np.float64) / 255.0


def find_max_sobel_crop(image: np.ndarray, crop_size: int = CROP_SIZE) -> tuple[int, int]:
    """Görüntüde Sobel gradyan enerjisi en yüksek olan pencerenin (x, y) sol-üst koordinatını bulur.

    Args:
        image: ``[0, 1]`` aralığında iki boyutlu ``float`` gri görüntü.
        crop_size: Kare kesit penceresinin piksel cinsinden kenar uzunluğu.

    Returns:
        En yüksek Sobel gradyan enerjili pencerenin ``(x, y)`` sol-üst koordinatı
        (``x`` sütun, ``y`` satır indeksi).
    """
    gx = sobel(image, axis=1, mode="reflect")
    gy = sobel(image, axis=0, mode="reflect")
    grad_energy = gx * gx + gy * gy

    # 2B integral görüntü ile tüm olası pencerelerin enerji toplamı hızlıca hesaplanır.
    integral = np.pad(grad_energy, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    window_sums = (
        integral[crop_size:, crop_size:]
        - integral[:-crop_size, crop_size:]
        - integral[crop_size:, :-crop_size]
        + integral[:-crop_size, :-crop_size]
    )

    best_y, best_x = np.unravel_index(int(np.argmax(window_sums)), window_sums.shape)
    return int(best_x), int(best_y)


def plot_metric_spaghetti_by_level(
    df: pd.DataFrame,
    blurred_col: str,
    rl_col: str,
    ylabel: str,
    output_path: Path,
) -> Path:
    """Görüntü bazlı soluk eğriler ve kalın ortalama çizgileriyle seviye grafiği çizer.

    Args:
        df: Deney sonuçları tablosu.
        blurred_col: Bulanık görüntü metrik sütun adı.
        rl_col: RL sonucu metrik sütun adı.
        ylabel: Y ekseni etiketi.
        output_path: Kaydedilecek PNG dosyasının yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    levels = sorted(df["bulaniklik_uzunlugu"].unique())
    images = sorted(df["goruntu"].unique())

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 3.9), constrained_layout=True)

    for image_name in images:
        sub = df[df["goruntu"] == image_name].sort_values("bulaniklik_uzunlugu")
        ax.plot(
            sub["bulaniklik_uzunlugu"],
            sub[blurred_col],
            color=COLOR_BLURRED,
            alpha=0.3,
            linewidth=1.0,
        )
        ax.plot(
            sub["bulaniklik_uzunlugu"],
            sub[rl_col],
            color=COLOR_RL,
            alpha=0.3,
            linewidth=1.0,
        )

    grouped = df.groupby("bulaniklik_uzunlugu")
    blurred_mean = grouped[blurred_col].mean().loc[levels]
    rl_mean = grouped[rl_col].mean().loc[levels]

    ax.plot(
        levels,
        blurred_mean,
        color=COLOR_BLURRED,
        linewidth=2.6,
        marker="o",
        markersize=6.5,
        label="Bulanık",
        zorder=4,
    )
    ax.plot(
        levels,
        rl_mean,
        color=COLOR_RL,
        linewidth=2.6,
        marker="s",
        markersize=6.5,
        label="Richardson–Lucy",
        zorder=5,
    )

    ax.set_xticks(levels)
    ax.set_xlim(2.5, 33.5)
    ax.set_xlabel("PSF Uzunluğu (piksel)")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95)

    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_time_by_level(df: pd.DataFrame, output_path: Path) -> Path:
    """Bulanıklık seviyesine göre ortalama RL işlem süresini başlıksız olarak çizer.

    Args:
        df: Deney sonuçları tablosu.
        output_path: Kaydedilecek PNG dosyasının yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    levels = sorted(df["bulaniklik_uzunlugu"].unique())
    grouped = df.groupby("bulaniklik_uzunlugu")["sure_sn"]
    mean_time = grouped.mean().loc[levels]
    std_time = grouped.std().loc[levels]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 3.8), constrained_layout=True)
    ax.errorbar(
        levels,
        mean_time,
        yerr=std_time,
        marker="o",
        markersize=6,
        linewidth=2.2,
        capsize=4,
        color=COLOR_TIME,
        label="Ortalama RL Süresi (± Std)",
    )

    y_max = float((mean_time + std_time).max())
    ax.set_ylim(0.0, y_max * 1.28)

    for level, mean_val, std_val in zip(levels, mean_time, std_time):
        ax.text(
            level,
            mean_val + std_val + y_max * 0.035,
            f"{mean_val:.3f} sn",
            ha="center",
            va="bottom",
            fontsize=MIN_FONT_PT,
        )

    ax.set_xticks(levels)
    ax.set_xlim(2.5, 33.5)
    ax.set_xlabel("PSF Uzunluğu (piksel)")
    ax.set_ylabel("Ortalama İşlem Süresi (sn)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", loc="lower right")

    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_gain_by_level(df: pd.DataFrame, output_path: Path) -> Path:
    """PSNR ve SSIM kazançlarını bulanıklık seviyesine göre başlıksız iki panelli bar grafik çizer.

    Args:
        df: Kazanç sütunları eklenmiş deney sonuçları tablosu.
        output_path: Kaydedilecek PNG dosyasının yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    summary = (
        df.groupby("bulaniklik_uzunlugu", as_index=False)[["psnr_kazanc", "ssim_kazanc"]]
        .mean()
        .sort_values("bulaniklik_uzunlugu")
    )
    levels = summary["bulaniklik_uzunlugu"].astype(int).tolist()
    x_pos = np.arange(len(levels))
    x_labels = [str(level) for level in levels]

    psnr_gains = summary["psnr_kazanc"].to_numpy()
    ssim_gains = summary["ssim_kazanc"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH_IN, 3.6), constrained_layout=True)

    bars1 = ax1.bar(x_pos, psnr_gains, color=COLOR_BAR_PSNR, width=0.56)
    ax1.set_xticks(x_pos, x_labels)
    ax1.set_xlim(-0.65, len(levels) - 0.35)
    ax1.set_xlabel("PSF Uzunluğu (piksel)")
    ax1.set_ylabel("Ortalama PSNR Kazancı (dB)")
    ax1.set_ylim(0.0, float(psnr_gains.max()) * 1.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars1, psnr_gains):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + float(psnr_gains.max()) * 0.025,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=MIN_FONT_PT,
        )

    bars2 = ax2.bar(x_pos, ssim_gains, color=COLOR_BAR_SSIM, width=0.56)
    ax2.set_xticks(x_pos, x_labels)
    ax2.set_xlim(-0.65, len(levels) - 0.35)
    ax2.set_xlabel("PSF Uzunluğu (piksel)")
    ax2.set_ylabel("Ortalama SSIM Kazancı")
    ax2.set_ylim(0.0, float(ssim_gains.max()) * 1.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars2, ssim_gains):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + float(ssim_gains.max()) * 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=MIN_FONT_PT,
        )

    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_image_psnr_gain_heatmap(df: pd.DataFrame, output_path: Path) -> Path:
    """Görüntü ve bulanıklık seviyesine göre başlıksız PSNR kazancı ısı haritası çizer.

    Args:
        df: Kazanç sütunları eklenmiş deney sonuçları tablosu.
        output_path: Kaydedilecek PNG dosyasının yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    pivot = df.pivot(
        index="goruntu",
        columns="bulaniklik_uzunlugu",
        values="psnr_kazanc",
    ).sort_index()
    levels = sorted(pivot.columns)
    pivot = pivot[levels]

    data = pivot.to_numpy(dtype=np.float64)
    vmin = float(data.min())
    vmax = float(data.max())
    threshold = (vmin + vmax) / 2.0

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 5.1), constrained_layout=True)
    im = ax.imshow(data, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(levels)), [f"L={level}" for level in levels])
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index.tolist())
    ax.set_xlabel("PSF Uzunluğu (piksel)")
    ax.set_ylabel("Görüntü")

    for row_idx in range(data.shape[0]):
        for col_idx in range(data.shape[1]):
            val = data[row_idx, col_idx]
            text_color = "white" if val > threshold else "black"
            ax.text(
                col_idx,
                row_idx,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=MIN_FONT_PT,
                fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("PSNR Kazancı (dB)")

    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_crop_comparison(
    df: pd.DataFrame,
    level: int,
    sample_images: tuple[str, ...],
    crop_coords: dict[str, tuple[int, int]],
    output_path: Path,
) -> Path:
    """Örnek görüntüler için 128x128 kesitleri (Net | Bulanık | RL | Mutlak Fark) çizer.

    Kesitler en yakın komşu (``nearest``) enterpolasyonla gösterilir. Her kesitin
    altında tüm görüntüye ait PSNR ve SSIM değerleri yer alır ve bunun tüm görüntüye
    ait olduğu alt notta belirtilir.

    Args:
        df: Deney sonuçları tablosu.
        level: Bulanıklık PSF uzunluğu (örn. 9 veya 31).
        sample_images: Gösterilecek örnek görüntü adları.
        crop_coords: Her görüntü adı için ``(x, y)`` sol-üst kesit koordinatları.
        output_path: Kaydedilecek PNG dosyasının yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    level_df = df[df["bulaniklik_uzunlugu"] == level].set_index("goruntu")
    n_rows = len(sample_images)

    fig = plt.figure(figsize=(FIG_WIDTH_IN, 7.1))
    gs = fig.add_gridspec(
        nrows=n_rows + 1,
        ncols=4,
        height_ratios=[1.0] * n_rows + [0.11],
        left=0.065,
        right=0.965,
        top=0.955,
        bottom=0.095,
        wspace=0.08,
        hspace=0.34,
    )

    col_labels = ("Net", f"Bulanık (L={level})", "RL Sonucu", "Mutlak Fark")
    diff_mappable = None

    for row_idx, image_name in enumerate(sample_images):
        row_metrics = level_df.loc[image_name]
        x0, y0 = crop_coords[image_name]

        sharp = load_gray_float(GRAY_DIR / f"{image_name}.png")
        blurred = load_gray_float(BLURRED_DIR / f"{image_name}_L{level}.png")
        restored = load_gray_float(RESTORED_DIR / f"{image_name}_L{level}_rl.png")

        sharp_crop = sharp[y0 : y0 + CROP_SIZE, x0 : x0 + CROP_SIZE]
        blurred_crop = blurred[y0 : y0 + CROP_SIZE, x0 : x0 + CROP_SIZE]
        restored_crop = restored[y0 : y0 + CROP_SIZE, x0 : x0 + CROP_SIZE]
        diff_crop = np.abs(sharp_crop - restored_crop)

        panels = [
            (
                sharp_crop,
                "gray",
                0.0,
                1.0,
                "PSNR: ∞ dB\nSSIM: 1.0000",
            ),
            (
                blurred_crop,
                "gray",
                0.0,
                1.0,
                f"PSNR: {row_metrics['psnr_bulanik']:.2f} dB\n"
                f"SSIM: {row_metrics['ssim_bulanik']:.4f}",
            ),
            (
                restored_crop,
                "gray",
                0.0,
                1.0,
                f"PSNR: {row_metrics['psnr_rl']:.2f} dB\n"
                f"SSIM: {row_metrics['ssim_rl']:.4f}",
            ),
            (
                diff_crop,
                "inferno",
                0.0,
                0.3,
                "|Net − RL|\n[0, 0.3]",
            ),
        ]

        for col_idx, (img_data, cmap, vmin, vmax, caption) in enumerate(panels):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            mappable = ax.imshow(
                img_data,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            if col_idx == 3:
                diff_mappable = mappable

            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.set_xlabel(caption, fontsize=MIN_FONT_PT, labelpad=4)

            if row_idx == 0:
                ax.text(
                    0.5,
                    1.06,
                    col_labels[col_idx],
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold",
                )
            if col_idx == 0:
                ax.set_ylabel(image_name, fontsize=10.5, fontweight="bold", labelpad=6)

    # 4. sütunun altında Mutlak Fark renk çubuğu
    cax = fig.add_subplot(gs[n_rows, 3])
    cbar = fig.colorbar(diff_mappable, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.0, 0.15, 0.3])
    cbar.set_ticklabels(["0.0", "0.15", "0.3"])
    cbar.ax.tick_params(labelsize=MIN_FONT_PT)
    cbar.set_label("|Net − RL|", fontsize=MIN_FONT_PT, labelpad=2)

    # Sol tarafta tüm görüntüye ait metrik notu
    note_ax = fig.add_subplot(gs[n_rows, :3])
    note_ax.axis("off")
    note_ax.text(
        0.0,
        0.5,
        "Not: PSNR ve SSIM değerleri 128×128 kesite değil,\ntüm 512×512 görüntüye aittir.",
        ha="left",
        va="center",
        fontsize=MIN_FONT_PT,
    )

    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def plot_full_comparison(
    df: pd.DataFrame,
    level: int,
    sample_images: tuple[str, ...],
    output_path: Path,
) -> Path:
    """Örnek tüm görüntüleri (Net | Bulanık | RL) başlıksız ve 16 cm genişlikte çizer.

    Args:
        df: Deney sonuçları tablosu.
        level: Bulanıklık PSF uzunluğu (örn. 9 veya 31).
        sample_images: Gösterilecek örnek görüntü adları.
        output_path: Kaydedilecek PNG dosyasının yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    level_df = df[df["bulaniklik_uzunlugu"] == level].set_index("goruntu")
    n_rows = len(sample_images)

    fig, axes = plt.subplots(
        n_rows,
        3,
        figsize=(FIG_WIDTH_IN, 7.6),
    )
    fig.subplots_adjust(
        left=0.06,
        right=0.985,
        top=0.955,
        bottom=0.065,
        wspace=0.08,
        hspace=0.28,
    )

    col_labels = ("Net", f"Bulanık (L={level})", "RL Sonucu")

    for row_idx, image_name in enumerate(sample_images):
        row_metrics = level_df.loc[image_name]

        sharp = load_gray_float(GRAY_DIR / f"{image_name}.png")
        blurred = load_gray_float(BLURRED_DIR / f"{image_name}_L{level}.png")
        restored = load_gray_float(RESTORED_DIR / f"{image_name}_L{level}_rl.png")

        panels = [
            (
                sharp,
                "PSNR: ∞ dB\nSSIM: 1.0000",
            ),
            (
                blurred,
                f"PSNR: {row_metrics['psnr_bulanik']:.2f} dB\n"
                f"SSIM: {row_metrics['ssim_bulanik']:.4f}",
            ),
            (
                restored,
                f"PSNR: {row_metrics['psnr_rl']:.2f} dB\n"
                f"SSIM: {row_metrics['ssim_rl']:.4f}",
            ),
        ]

        for col_idx, (img_data, caption) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.imshow(img_data, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.set_xlabel(caption, fontsize=MIN_FONT_PT, labelpad=4)

            if row_idx == 0:
                ax.text(
                    0.5,
                    1.05,
                    col_labels[col_idx],
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold",
                )
            if col_idx == 0:
                ax.set_ylabel(image_name, fontsize=10.5, fontweight="bold", labelpad=6)

    fig.savefig(output_path, dpi=DPI)
    plt.close(fig)
    return output_path


def main() -> None:
    """Tüm v2 grafiklerini üretir, dosya listesini ve seçilen kesit koordinatlarını yazdırır."""
    configure_matplotlib()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_results(RESULTS_CSV)

    crop_coords: dict[str, tuple[int, int]] = {}
    for image_name in SAMPLE_IMAGES:
        sharp_image = load_gray_float(GRAY_DIR / f"{image_name}.png")
        crop_coords[image_name] = find_max_sobel_crop(sharp_image, crop_size=CROP_SIZE)

    generated_files: list[Path] = [
        plot_metric_spaghetti_by_level(
            df=df,
            blurred_col="psnr_bulanik",
            rl_col="psnr_rl",
            ylabel="PSNR (dB)",
            output_path=FIGURES_DIR / "psnr_seviye.png",
        ),
        plot_metric_spaghetti_by_level(
            df=df,
            blurred_col="ssim_bulanik",
            rl_col="ssim_rl",
            ylabel="SSIM",
            output_path=FIGURES_DIR / "ssim_seviye.png",
        ),
        plot_time_by_level(
            df=df,
            output_path=FIGURES_DIR / "sure_seviye.png",
        ),
        plot_gain_by_level(
            df=df,
            output_path=FIGURES_DIR / "kazanc_seviye.png",
        ),
        plot_image_psnr_gain_heatmap(
            df=df,
            output_path=FIGURES_DIR / "goruntu_psnr_kazanc.png",
        ),
    ]

    for level in SAMPLE_LEVELS:
        generated_files.append(
            plot_crop_comparison(
                df=df,
                level=level,
                sample_images=SAMPLE_IMAGES,
                crop_coords=crop_coords,
                output_path=FIGURES_DIR / f"kesit_L{level}.png",
            )
        )

    for level in SAMPLE_LEVELS:
        generated_files.append(
            plot_full_comparison(
                df=df,
                level=level,
                sample_images=SAMPLE_IMAGES,
                output_path=FIGURES_DIR / f"ornek_tum_L{level}.png",
            )
        )

    print("Seçilen 128x128 kesit koordinatları (x, y) — en yüksek Sobel gradyan enerjisi:")
    for image_name in SAMPLE_IMAGES:
        x0, y0 = crop_coords[image_name]
        print(
            f"- {image_name}: (x={x0}, y={y0}) "
            f"[sütun {x0}:{x0 + CROP_SIZE}, satır {y0}:{y0 + CROP_SIZE}]"
        )

    print("\nÜretilen dosyalar:")
    for file_path in generated_files:
        print(f"- {file_path}")


if __name__ == "__main__":
    main()
