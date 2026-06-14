from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class PreprocessConfig:
    resize_max_side: int | None = 1600
    gaussian_kernel: int = 5
    clahe_clip_limit: float = 2.5
    clahe_grid_size: int = 8
    adaptive_block_size: int = 31
    adaptive_c: int = 5
    morph_kernel: int = 3


@dataclass
class PreprocessResult:
    original: np.ndarray
    resized: np.ndarray
    gray: np.ndarray
    enhanced: np.ndarray
    binary: np.ndarray
    scale: float


def _ensure_odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def load_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {path}")
    return image


def save_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower() if path.suffix else ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise RuntimeError(f"Не удалось закодировать изображение для сохранения: {path}")
    encoded.tofile(path)


def resize_keep_aspect(image: np.ndarray, max_side: int | None) -> tuple[np.ndarray, float]:
    if max_side is None:
        return image, 1.0

    height, width = image.shape[:2]
    current_max = max(height, width)
    if current_max <= max_side:
        return image, 1.0

    scale = max_side / float(current_max)
    new_size = (int(round(width * scale)), int(round(height * scale)))
    resized = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale


def preprocess_image(image: np.ndarray, config: PreprocessConfig | None = None) -> PreprocessResult:
    config = config or PreprocessConfig()
    resized, scale = resize_keep_aspect(image, config.resize_max_side)

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    gaussian_kernel = _ensure_odd(max(1, config.gaussian_kernel))
    blurred = cv2.GaussianBlur(gray, (gaussian_kernel, gaussian_kernel), 0)

    clahe = cv2.createCLAHE(
        clipLimit=config.clahe_clip_limit,
        tileGridSize=(config.clahe_grid_size, config.clahe_grid_size),
    )
    enhanced = clahe.apply(blurred)

    adaptive_block_size = _ensure_odd(max(3, config.adaptive_block_size))
    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        adaptive_block_size,
        config.adaptive_c,
    )

    morph_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (max(1, config.morph_kernel), max(1, config.morph_kernel)),
    )
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, morph_kernel)
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, morph_kernel)

    return PreprocessResult(
        original=image,
        resized=resized,
        gray=gray,
        enhanced=enhanced,
        binary=cleaned,
        scale=scale,
    )


def visualize_preprocess_stages(
    result: PreprocessResult,
    save_path: str | Path | None = None,
    show: bool = False,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].imshow(cv2.cvtColor(result.resized, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Resized (RGB)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(result.gray, cmap="gray")
    axes[0, 1].set_title("Gray")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(result.enhanced, cmap="gray")
    axes[1, 0].set_title("CLAHE Enhanced")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(result.binary, cmap="gray")
    axes[1, 1].set_title("Binary Mask")
    axes[1, 1].axis("off")

    fig.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Предобработка изображений печатных плат")
    parser.add_argument("--input", required=True, help="Путь к входному изображению")
    parser.add_argument(
        "--output-binary",
        default="outputs/preprocess/binary.png",
        help="Путь для бинарной маски",
    )
    parser.add_argument(
        "--output-figure",
        default="outputs/preprocess/stages.png",
        help="Путь для картинки со стадиями обработки",
    )
    parser.add_argument(
        "--resize-max-side",
        type=int,
        default=1600,
        help="Максимальная сторона для ресайза (px)",
    )
    parser.add_argument("--show", action="store_true", help="Показать стадии обработки")
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    image = load_image(args.input)
    config = PreprocessConfig(resize_max_side=args.resize_max_side)
    result = preprocess_image(image, config)

    save_image(args.output_binary, result.binary)
    visualize_preprocess_stages(result, save_path=args.output_figure, show=args.show)

    print(f"Бинарная маска сохранена в: {args.output_binary}")
    print(f"Стадии обработки сохранены в: {args.output_figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
