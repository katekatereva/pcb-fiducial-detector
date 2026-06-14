from __future__ import annotations

import argparse

from .annotations import save_annotation_template
from .batch import (
    create_contact_sheet,
    create_per_image_review_files,
    create_review_detail_sheet,
    process_images,
    save_summary_json,
)
from .coco import convert_coco_file
from .config import DetectorConfig
from .detector import FiducialDetector
from .evaluation import evaluate_detection_dir, save_evaluation_report
from .io import save_image, save_result_json
from .models import DetectionStatus, SearchArea
from .profiles import PROFILE_NAMES, make_profile
from .review import save_annotations_from_review, save_review_csv, save_review_json
from .review import create_reference_review_files
from .visualization import draw_detection_result, save_debug_figure, show_debug_figure


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Обнаружение реперных меток на изображении печатной платы")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image", help="Путь к изображению платы")
    input_group.add_argument("--images-dir", help="Путь к папке изображений для пакетной обработки")
    input_group.add_argument("--review-table", help="CSV/JSON review-таблица для конвертации в fiducial-разметку")
    input_group.add_argument("--coco", help="COCO JSON для конвертации в fiducial-разметку")
    parser.add_argument("--profile", choices=PROFILE_NAMES, default="default", help="Профиль параметров обработки")
    parser.add_argument(
        "--output",
        default="outputs/detections/board_detected.jpg",
        help="Путь для сохранения изображения с найденными метками",
    )
    parser.add_argument(
        "--json",
        default="outputs/detections/detections.json",
        help="Путь для сохранения JSON-результата",
    )
    parser.add_argument("--debug-figure", default=None, help="Путь для сохранения отладочной фигуры Matplotlib")
    parser.add_argument("--show", action="store_true", help="Показать отладочную визуализацию")
    parser.add_argument("--draw-candidates", action="store_true", help="Показать на результате все кандидаты")
    parser.add_argument("--output-dir", default="outputs/batch", help="Папка результатов для пакетного режима")
    parser.add_argument("--summary-json", default=None, help="Путь для JSON-сводки пакетного режима")
    parser.add_argument("--recursive", action="store_true", help="Искать изображения в подпапках пакетного режима")
    parser.add_argument("--limit", type=int, default=None, help="Ограничить число изображений пакетного режима")
    parser.add_argument("--no-visualizations", action="store_true", help="Не сохранять изображения в пакетном режиме")
    parser.add_argument("--contact-sheet", default=None, help="Путь для обзорной картинки batch-результатов")
    parser.add_argument("--contact-sheet-columns", type=int, default=3, help="Число колонок в обзорной картинке")
    parser.add_argument("--review-detail-sheet", default=None, help="Путь для листа проверки с увеличенными кропами точек")
    parser.add_argument("--review-crop-size", type=int, default=240, help="Размер кропа точки в review detail sheet")
    parser.add_argument(
        "--review-files-dir",
        default=None,
        help="Папка для отдельных review-файлов: 01_original, 02_detected, 03_F1...",
    )
    parser.add_argument(
        "--review-max-points",
        type=int,
        default=None,
        help="Ограничить число point-кропов на изображение; по умолчанию сохраняются все точки",
    )
    parser.add_argument("--review-csv", default=None, help="Путь для CSV-таблицы ручной проверки batch-результатов")
    parser.add_argument("--review-json", default=None, help="Путь для JSON-таблицы ручной проверки batch-результатов")
    parser.add_argument("--review-annotations", default=None, help="Куда сохранить fiducial JSON из review-таблицы")
    parser.add_argument("--require-verified", action="store_true", help="При конвертации review учитывать только verified=true")
    parser.add_argument("--reference-review-dir", default=None, help="Папка для review-файлов эталонной fiducial-разметки")
    parser.add_argument("--coco-output", default=None, help="Куда сохранить fiducial JSON из COCO")
    parser.add_argument("--coco-category", default="fiducial", help="Имя категории COCO для реперных меток")
    parser.add_argument("--annotations", default=None, help="JSON с эталонными координатами fiducial-точек")
    parser.add_argument(
        "--annotation-template",
        default=None,
        help="Создать черновой JSON fiducial-разметки из batch-результатов",
    )
    parser.add_argument("--metrics-json", default=None, help="Путь для JSON-отчета метрик")
    parser.add_argument("--max-distance", type=float, default=10.0, help="Порог matching для метрик в пикселях")

    parser.add_argument("--min-diameter", type=float, default=None, help="Минимальный диаметр метки в пикселях")
    parser.add_argument("--max-diameter", type=float, default=None, help="Максимальный диаметр метки в пикселях")
    parser.add_argument("--min-circularity", type=float, default=None, help="Минимальная округлость кандидата")
    parser.add_argument("--min-contrast", type=float, default=None, help="Минимальный локальный контраст")
    parser.add_argument(
        "--candidate-extractor",
        choices=["contours", "blobs", "color_pads", "contours_blobs", "blobs_color"],
        default=None,
        help="Способ формирования кандидатов",
    )
    parser.add_argument("--expected-count", type=int, default=None, help="Ожидаемое количество реперных меток")
    parser.add_argument("--max-candidates", type=int, default=None, help="Порог статуса too_many_candidates")
    parser.add_argument("--max-stored-candidates", type=int, default=None, help="Сколько сырых кандидатов сохранять в JSON")
    parser.add_argument("--nms-distance", type=float, default=None, help="Минимальная дистанция между центрами")
    parser.add_argument("--roi", default=None, help="Область поиска в формате x,y,width,height")
    parser.add_argument(
        "--no-auto-search-area",
        action="store_true",
        help="Отключить автоматическую грубую область поиска платы",
    )
    parser.add_argument("--search-area-margin", type=int, default=None, help="Отступ для автоматической области поиска")
    parser.add_argument("--corner-weight", type=float, default=None, help="Вес приоритета кандидатов возле углов области поиска")
    parser.add_argument("--edge-weight", type=float, default=None, help="Вес приоритета кандидатов возле края области поиска")
    parser.add_argument("--target-diameter", type=float, default=None, help="Ожидаемый диаметр для ранжирования кандидатов")
    parser.add_argument("--target-diameter-weight", type=float, default=None, help="Вес близости к ожидаемому диаметру")
    parser.add_argument(
        "--max-ring-foreground-ratio",
        type=float,
        default=None,
        help="Максимальная доля бинарных пикселей в окружающей зоне кандидата",
    )

    parser.add_argument("--resize-max-side", type=int, default=None, help="Максимальная сторона рабочего изображения")
    parser.add_argument(
        "--threshold-method",
        choices=["adaptive", "otsu", "fixed", "canny"],
        default=None,
        help="Метод бинаризации или выделения границ",
    )
    parser.add_argument(
        "--target-polarity",
        choices=["bright", "dark"],
        default=None,
        help="Искать светлые или темные объекты после пороговой обработки",
    )
    parser.add_argument("--adaptive-block-size", type=int, default=None, help="Размер блока adaptive threshold")
    parser.add_argument("--adaptive-c", type=int, default=None, help="Параметр C adaptive threshold")
    parser.add_argument("--fixed-threshold", type=int, default=None, help="Порог для fixed threshold")
    parser.add_argument("--blur-kernel-size", type=int, default=None, help="Размер ядра Gaussian Blur")
    parser.add_argument("--morph-kernel-size", type=int, default=None, help="Размер морфологического ядра")
    parser.add_argument("--canny-threshold1", type=int, default=None, help="Нижний порог Canny")
    parser.add_argument("--canny-threshold2", type=int, default=None, help="Верхний порог Canny")
    return parser


def _config_from_args(args: argparse.Namespace) -> DetectorConfig:
    config = make_profile(args.profile)
    preprocess = config.preprocessing

    if args.resize_max_side is not None:
        preprocess.resize_max_side = None if args.resize_max_side <= 0 else args.resize_max_side
    if args.blur_kernel_size is not None:
        preprocess.blur_kernel_size = args.blur_kernel_size
    if args.threshold_method is not None:
        preprocess.threshold_method = args.threshold_method
    if args.target_polarity is not None:
        preprocess.target_polarity = args.target_polarity
    if args.adaptive_block_size is not None:
        preprocess.adaptive_block_size = args.adaptive_block_size
    if args.adaptive_c is not None:
        preprocess.adaptive_c = args.adaptive_c
    if args.fixed_threshold is not None:
        preprocess.fixed_threshold = args.fixed_threshold
    if args.morph_kernel_size is not None:
        preprocess.morph_kernel_size = args.morph_kernel_size
    if args.canny_threshold1 is not None:
        preprocess.canny_threshold1 = args.canny_threshold1
    if args.canny_threshold2 is not None:
        preprocess.canny_threshold2 = args.canny_threshold2

    search_area = SearchArea.parse(args.roi) if args.roi else None
    if search_area is not None:
        config.search_area = search_area
    if args.no_auto_search_area:
        config.auto_search_area = False
    if args.search_area_margin is not None:
        config.search_area_margin = args.search_area_margin
    if args.min_diameter is not None:
        config.min_diameter = args.min_diameter
    if args.max_diameter is not None:
        config.max_diameter = args.max_diameter
    if args.min_circularity is not None:
        config.min_circularity = args.min_circularity
    if args.min_contrast is not None:
        config.min_contrast = args.min_contrast
    if args.candidate_extractor is not None:
        config.candidate_extractor = args.candidate_extractor
    if args.expected_count is not None:
        config.expected_count = args.expected_count
    if args.max_candidates is not None:
        config.max_candidates = args.max_candidates
    if args.max_stored_candidates is not None:
        config.max_stored_candidates = args.max_stored_candidates
    if args.nms_distance is not None:
        config.nms_distance = args.nms_distance
    if args.corner_weight is not None:
        config.corner_weight = args.corner_weight
    if args.edge_weight is not None:
        config.edge_weight = args.edge_weight
    if args.target_diameter is not None:
        config.target_diameter = args.target_diameter
    if args.target_diameter_weight is not None:
        config.target_diameter_weight = args.target_diameter_weight
    if args.max_ring_foreground_ratio is not None:
        config.max_ring_foreground_ratio = args.max_ring_foreground_ratio
    return config


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    config = _config_from_args(args)

    if args.coco:
        output_path = args.coco_output or args.review_annotations or "data/annotations/fiducials_from_coco.json"
        convert_coco_file(args.coco, output_path, categories={args.coco_category})
        print(f"Fiducial-разметка из COCO: {output_path}")
        return 0

    if args.review_table:
        output_path = args.review_annotations or args.annotation_template or "data/annotations/fiducials_reviewed.json"
        save_annotations_from_review(
            review_path=args.review_table,
            output_path=output_path,
            require_verified=args.require_verified,
        )
        print(f"Fiducial-разметка из review-таблицы: {output_path}")
        return 0

    if args.images_dir:
        summary = process_images(
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            config=config,
            recursive=args.recursive,
            limit=args.limit,
            save_visualizations=not args.no_visualizations,
            draw_candidates=args.draw_candidates,
        )
        summary_path = args.summary_json or f"{args.output_dir}/summary.json"
        save_summary_json(summary_path, summary)

        print(f"Обработано изображений: {summary.processed_images}")
        for status, count in summary.status_counts.items():
            if count:
                print(f"  {status}: {count}")
        print(f"Сводка: {summary_path}")

        if args.annotation_template:
            save_annotation_template(args.annotation_template, summary)
            print(f"Черновик fiducial-разметки: {args.annotation_template}")

        if args.contact_sheet:
            if args.no_visualizations:
                print("Contact sheet не создан: включен --no-visualizations.")
            else:
                create_contact_sheet(
                    summary,
                    output_path=args.contact_sheet,
                    columns=args.contact_sheet_columns,
                )
                print(f"Обзорная картинка: {args.contact_sheet}")

        if args.review_detail_sheet:
            create_review_detail_sheet(
                summary,
                output_path=args.review_detail_sheet,
                crop_size=args.review_crop_size,
            )
            print(f"Детальный лист проверки: {args.review_detail_sheet}")

        if args.review_files_dir:
            created_files = create_per_image_review_files(
                summary,
                output_dir=args.review_files_dir,
                crop_size=args.review_crop_size,
                max_points_per_image=args.review_max_points,
            )
            print(f"Отдельные review-файлы: {args.review_files_dir} ({len(created_files)} файлов)")

        if args.review_csv:
            save_review_csv(args.review_csv, summary)
            print(f"Review CSV: {args.review_csv}")
        if args.review_json:
            save_review_json(args.review_json, summary)
            print(f"Review JSON: {args.review_json}")

        if args.annotations:
            if args.reference_review_dir:
                created_reference = create_reference_review_files(
                    annotations_path=args.annotations,
                    images_dir=args.images_dir,
                    output_dir=args.reference_review_dir,
                    crop_size=args.review_crop_size,
                )
                print(f"Review-файлы эталона: {args.reference_review_dir} ({len(created_reference)} файлов)")

            metrics_path = args.metrics_json or f"{args.output_dir}/metrics.json"
            report = evaluate_detection_dir(
                reference_path=args.annotations,
                detections_dir=f"{args.output_dir}/json",
                max_distance=args.max_distance,
            )
            save_evaluation_report(metrics_path, report)
            print(
                "Метрики: "
                f"precision={report.precision:.3f}, recall={report.recall:.3f}, "
                f"f1={report.f1:.3f}, mean_error={report.mean_error}"
            )
            print(f"Отчет метрик: {metrics_path}")
        return 0

    detector = FiducialDetector(config)
    run = detector.detect_path(args.image)
    result = run.result

    save_result_json(args.json, result)

    if run.preprocess is not None:
        annotated = draw_detection_result(run.preprocess.original, result, draw_candidates=args.draw_candidates)
        save_image(args.output, annotated)
        if args.debug_figure:
            save_debug_figure(args.debug_figure, run.preprocess, annotated, result)
        if args.show:
            show_debug_figure(run.preprocess, annotated, result)
    else:
        annotated = None

    print(f"Статус: {result.status.value}")
    print(f"Сообщение: {result.message}")
    print(f"Найдено меток: {result.count}")
    for index, mark in enumerate(result.marks, start=1):
        print(
            f"  F{index}: x={mark.x:.2f}, y={mark.y:.2f}, "
            f"diameter={mark.diameter:.2f}, circularity={mark.circularity:.3f}, "
            f"contrast={mark.contrast:.2f}"
        )
    print(f"JSON: {args.json}")
    if annotated is not None:
        print(f"Визуализация: {args.output}")
    if args.debug_figure:
        print(f"Отладочная фигура: {args.debug_figure}")

    return 2 if result.status == DetectionStatus.PROCESSING_ERROR else 0
