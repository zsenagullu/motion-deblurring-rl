"""4. Aşama: Deney sonuçlarının görselleştirilmesi ve özet tabloların üretilmesi."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

RESULTS_CSV = Path("results/sonuclar.csv")
FIGURES_DIR = Path("results/figures")
SUMMARY_LEVEL_CSV = Path("results/ozet_seviye.csv")
SUMMARY_IMAGE_CSV = Path("results/ozet_goruntu.csv")

GRAY_DIR = Path("data/gray")
BLURRED_DIR = Path("data/blurred")
RESTORED_DIR = Path("results/restored")

SAMPLE_IMAGES = ("heykel", "IMG_0153", "bogaz")
SAMPLE_LEVELS = (9, 31)
DPI = 200


def load_results(csv_path: Path) -> pd.DataFrame:
    """Deney sonuçları CSV dosyasını okur ve kazanç sütunlarını ekler.

    Args:
        csv_path: Okunacak ``sonuclar.csv`` dosyasının yolu.

    Returns:
        ``psnr_kazanc`` ve ``ssim_kazanc`` sütunları eklenmiş ``DataFrame``.
    """
    df = pd.read_csv(csv_path)
    df["psnr_kazanc"] = df["psnr_rl"] - df["psnr_bulanik"]
    df["ssim_kazanc"] = df["ssim_rl"] - df["ssim_bulanik"]
    return df


def save_summary_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    """Bulanıklık seviyesine ve görüntüye göre özet CSV tablolarını oluşturur.

    Args:
        df: Kazanç sütunları eklenmiş deney sonuçları tablosu.

    Returns:
        ``(ozet_seviye_df, ozet_goruntu_df, kaydedilen_dosya_yollari)`` üçlüsü.
    """
    metric_cols = [
        "psnr_bulanik",
        "psnr_rl",
        "ssim_bulanik",
        "ssim_rl",
        "sure_sn",
        "psnr_kazanc",
        "ssim_kazanc",
    ]

    summary_level = (
        df.groupby("bulaniklik_uzunlugu", as_index=False)[metric_cols]
        .mean()
        .sort_values("bulaniklik_uzunlugu")
    )
    summary_image = (
        df.groupby("goruntu", as_index=False)[metric_cols]
        .mean()
        .sort_values("goruntu")
    )

    SUMMARY_LEVEL_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary_level.to_csv(SUMMARY_LEVEL_CSV, index=False)
    summary_image.to_csv(SUMMARY_IMAGE_CSV, index=False)

    return summary_level, summary_image, [SUMMARY_LEVEL_CSV, SUMMARY_IMAGE_CSV]


def plot_metric_by_level(
    df: pd.DataFrame,
    blurred_col: str,
    rl_col: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> Path:
    """Bulanıklık seviyesine göre Bulanık ve RL metrik ortalamalarını hata çubuğuyla çizer.

    Args:
        df: Deney sonuçları tablosu.
        blurred_col: Bulanık görüntü metrik sütun adı.
        rl_col: RL sonucu metrik sütun adı.
        ylabel: Y ekseni etiketi.
        title: Grafik başlığı.
        output_path: Kaydedilecek PNG dosya yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    grouped = df.groupby("bulaniklik_uzunlugu")
    levels = sorted(df["bulaniklik_uzunlugu"].unique())

    blurred_mean = grouped[blurred_col].mean().loc[levels]
    blurred_std = grouped[blurred_col].std().loc[levels]
    rl_mean = grouped[rl_col].mean().loc[levels]
    rl_std = grouped[rl_col].std().loc[levels]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        levels,
        blurred_mean,
        yerr=blurred_std,
        marker="o",
        linewidth=2,
        capsize=4,
        label="Bulanık",
        color="#d95f02",
    )
    ax.errorbar(
        levels,
        rl_mean,
        yerr=rl_std,
        marker="s",
        linewidth=2,
        capsize=4,
        label="Richardson–Lucy (RL)",
        color="#1b9e77",
    )

    ax.set_xticks(levels)
    ax.set_xlabel("PSF Uzunluğu (piksel)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_time_by_level(df: pd.DataFrame, output_path: Path) -> Path:
    """Bulanıklık seviyesine göre ortalama RL işlem süresini hata çubuğuyla çizer.

    Args:
        df: Deney sonuçları tablosu.
        output_path: Kaydedilecek PNG dosya yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    grouped = df.groupby("bulaniklik_uzunlugu")["sure_sn"]
    levels = sorted(df["bulaniklik_uzunlugu"].unique())
    mean_time = grouped.mean().loc[levels]
    std_time = grouped.std().loc[levels]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(
        levels,
        mean_time,
        yerr=std_time,
        marker="o",
        linewidth=2,
        capsize=4,
        color="#7570b3",
        label="Ortalama RL Süresi (± Std)",
    )

    y_max = float((mean_time + std_time).max())
    ax.set_ylim(0.0, y_max * 1.25)

    for level, mean_val, std_val in zip(levels, mean_time, std_time):
        ax.text(
            level,
            mean_val + std_val + y_max * 0.03,
            f"{mean_val:.3f} sn",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(levels)
    ax.set_xlabel("PSF Uzunluğu (piksel)", fontsize=11)
    ax.set_ylabel("Ortalama İşlem Süresi (sn)", fontsize=11)
    ax.set_title("Bulanıklık Seviyesine Göre Ortalama RL İşlem Süresi", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_gain_by_level(summary_level: pd.DataFrame, output_path: Path) -> Path:
    """PSNR ve SSIM kazançlarını bulanıklık seviyesine göre iki panelli bar grafik olarak çizer.

    Args:
        summary_level: Bulanıklık seviyesine göre ortalama özet tablosu.
        output_path: Kaydedilecek PNG dosya yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    levels = summary_level["bulaniklik_uzunlugu"].astype(int).tolist()
    labels = [f"L={level}" for level in levels]
    x_pos = np.arange(len(levels))

    psnr_gains = summary_level["psnr_kazanc"].to_numpy()
    ssim_gains = summary_level["ssim_kazanc"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    bars1 = ax1.bar(x_pos, psnr_gains, color="#2b8cbe", width=0.58)
    ax1.set_xticks(x_pos, labels)
    ax1.set_xlabel("Bulanıklık Seviyesi (PSF Uzunluğu)", fontsize=11)
    ax1.set_ylabel("Ortalama PSNR Kazancı (dB)", fontsize=11)
    ax1.set_title("PSNR Kazancı (RL - Bulanık)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, float(psnr_gains.max()) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars1, psnr_gains):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + float(psnr_gains.max()) * 0.02,
            f"+{val:.2f} dB",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    bars2 = ax2.bar(x_pos, ssim_gains, color="#1b9e77", width=0.58)
    ax2.set_xticks(x_pos, labels)
    ax2.set_xlabel("Bulanıklık Seviyesi (PSF Uzunluğu)", fontsize=11)
    ax2.set_ylabel("Ortalama SSIM Kazancı", fontsize=11)
    ax2.set_title("SSIM Kazancı (RL - Bulanık)", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, float(ssim_gains.max()) * 1.18)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars2, ssim_gains):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + float(ssim_gains.max()) * 0.02,
            f"+{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle(
        "Bulanıklık Seviyesine Göre Ortalama PSNR ve SSIM Kazançları",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_image_psnr_gain_heatmap(df: pd.DataFrame, output_path: Path) -> Path:
    """Satırları görüntüler, sütunları bulanıklık seviyeleri olan PSNR kazancı ısı haritası çizer.

    Args:
        df: Kazanç sütunları eklenmiş deney sonuçları tablosu.
        output_path: Kaydedilecek PNG dosya yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    pivot = df.pivot(
        index="goruntu",
        columns="bulaniklik_uzunlugu",
        values="psnr_kazanc",
    )
    pivot = pivot.sort_index()
    levels = sorted(pivot.columns)
    pivot = pivot[levels]

    data = pivot.to_numpy(dtype=np.float64)
    vmin = float(data.min())
    vmax = float(data.max())
    threshold = (vmin + vmax) / 2.0

    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    im = ax.imshow(data, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(len(levels)), [f"L={level}" for level in levels])
    ax.set_yticks(np.arange(len(pivot.index)), pivot.index.tolist())
    ax.set_xlabel("PSF Uzunluğu (piksel)", fontsize=11)
    ax.set_ylabel("Görüntü", fontsize=11)
    ax.set_title(
        "Görüntü ve Bulanıklık Seviyesine Göre PSNR Kazancı (dB)",
        fontsize=12,
        fontweight="bold",
    )

    for row_idx in range(data.shape[0]):
        for col_idx in range(data.shape[1]):
            value = data[row_idx, col_idx]
            text_color = "white" if value > threshold else "black"
            ax.text(
                col_idx,
                row_idx,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
                fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("PSNR Kazancı (dB)", fontsize=10)

    fig.tight_layout()
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def load_gray_image(image_path: Path) -> np.ndarray:
    """Gri tonlamalı PNG görüntüyü 0-255 aralığında uint8 dizi olarak okur.

    Args:
        image_path: Okunacak PNG dosyasının yolu.

    Returns:
        İki boyutlu ``uint8`` gri görüntü dizisi.
    """
    with Image.open(image_path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def plot_sample_comparison(
    df: pd.DataFrame,
    level: int,
    sample_images: tuple[str, ...],
    output_path: Path,
) -> Path:
    """Belirtilen bulanıklık seviyesi için örnek görüntüleri Net | Bulanık | RL olarak karşılaştırır.

    Her görselin altında PSNR ve SSIM değerlerini gösterir.

    Args:
        df: Deney sonuçları tablosu.
        level: Bulanıklık PSF uzunluğu (örn. 9 veya 31).
        sample_images: Gösterilecek örnek görüntü adları.
        output_path: Kaydedilecek PNG dosya yolu.

    Returns:
        Kaydedilen görsel dosyasının yolu.
    """
    level_df = df[df["bulaniklik_uzunlugu"] == level].set_index("goruntu")
    n_rows = len(sample_images)

    fig, axes = plt.subplots(n_rows, 3, figsize=(11.5, 4.0 * n_rows))
    col_titles = ("Net", f"Bulanık (L={level})", "RL Sonucu (30 İterasyon)")

    for row_idx, image_name in enumerate(sample_images):
        row_metrics = level_df.loc[image_name]

        sharp_img = load_gray_image(GRAY_DIR / f"{image_name}.png")
        blurred_img = load_gray_image(BLURRED_DIR / f"{image_name}_L{level}.png")
        restored_img = load_gray_image(RESTORED_DIR / f"{image_name}_L{level}_rl.png")

        row_entries = [
            (
                sharp_img,
                "Referans | PSNR: ∞ dB | SSIM: 1.0000",
            ),
            (
                blurred_img,
                f"PSNR: {row_metrics['psnr_bulanik']:.2f} dB | "
                f"SSIM: {row_metrics['ssim_bulanik']:.4f}",
            ),
            (
                restored_img,
                f"PSNR: {row_metrics['psnr_rl']:.2f} dB | "
                f"SSIM: {row_metrics['ssim_rl']:.4f}",
            ),
        ]

        for col_idx, (img_data, caption) in enumerate(row_entries):
            ax = axes[row_idx, col_idx]
            ax.imshow(img_data, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.set_xlabel(caption, fontsize=9.5, labelpad=6)

            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11.5, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(image_name, fontsize=11, fontweight="bold", labelpad=8)

    fig.suptitle(
        f"Örnek Görüntü Karşılaştırması (Bulanıklık Uzunluğu L = {level} piksel)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    """Sonuçları okur, tüm grafik ve özet CSV dosyalarını üretir ve özet bilgiyi yazdırır."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_results(RESULTS_CSV)

    summary_level, summary_image, generated_files = save_summary_tables(df)

    generated_files.append(
        plot_metric_by_level(
            df=df,
            blurred_col="psnr_bulanik",
            rl_col="psnr_rl",
            ylabel="Ortalama PSNR (dB)",
            title="Bulanıklık Seviyesine Göre Ortalama PSNR",
            output_path=FIGURES_DIR / "psnr_seviye.png",
        )
    )
    generated_files.append(
        plot_metric_by_level(
            df=df,
            blurred_col="ssim_bulanik",
            rl_col="ssim_rl",
            ylabel="Ortalama SSIM",
            title="Bulanıklık Seviyesine Göre Ortalama SSIM",
            output_path=FIGURES_DIR / "ssim_seviye.png",
        )
    )
    generated_files.append(
        plot_time_by_level(
            df=df,
            output_path=FIGURES_DIR / "sure_seviye.png",
        )
    )
    generated_files.append(
        plot_gain_by_level(
            summary_level=summary_level,
            output_path=FIGURES_DIR / "kazanc_seviye.png",
        )
    )
    generated_files.append(
        plot_image_psnr_gain_heatmap(
            df=df,
            output_path=FIGURES_DIR / "goruntu_psnr_kazanc.png",
        )
    )

    for level in SAMPLE_LEVELS:
        generated_files.append(
            plot_sample_comparison(
                df=df,
                level=level,
                sample_images=SAMPLE_IMAGES,
                output_path=FIGURES_DIR / f"ornek_karsilastirma_L{level}.png",
            )
        )

    best_row = summary_image.loc[summary_image["psnr_kazanc"].idxmax()]
    worst_row = summary_image.loc[summary_image["psnr_kazanc"].idxmin()]

    print(
        f"En çok PSNR kazancı sağlanan görüntü (seviyelere göre ortalama): "
        f"{best_row['goruntu']} (+{best_row['psnr_kazanc']:.4f} dB)"
    )
    print(
        f"En az PSNR kazancı sağlanan görüntü (seviyelere göre ortalama): "
        f"{worst_row['goruntu']} (+{worst_row['psnr_kazanc']:.4f} dB)"
    )
    print("\nÜretilen dosyalar:")
    for file_path in generated_files:
        print(f"- {file_path}")


if __name__ == "__main__":
    main()
