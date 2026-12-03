import csv
import json
import os
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data/02_selected/target_manifest_final.jsonl"
)

SPLIT_CSV_PATH = (
    PROJECT_ROOT
    / "data/02_selected/video_split_final.csv"
)

SOURCE_IMAGE_DIR = Path(
    PROJECT_ROOT / "data/02_selected_images"
)

YOLO_ROOT = PROJECT_ROOT / "data/03_yolo"

VALID_SPLITS = {"train", "val", "test"}


def load_video_splits():
    video_to_split = {}

    with SPLIT_CSV_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required_columns = {"video_id", "split"}

        if not required_columns.issubset(reader.fieldnames or []):
            raise RuntimeError(
                f"분할 CSV 열 이상: {reader.fieldnames}"
            )

        for row in reader:
            video_id = str(row["video_id"])
            split = str(row["split"]).strip()

            if split not in VALID_SPLITS:
                raise RuntimeError(
                    f"알 수 없는 split: {split}"
                )

            if video_id in video_to_split:
                raise RuntimeError(
                    f"video_id 중복: {video_id}"
                )

            video_to_split[video_id] = split

    return video_to_split


def ensure_empty_output_dirs():
    for split in sorted(VALID_SPLITS):
        image_dir = YOLO_ROOT / "images" / split
        label_dir = YOLO_ROOT / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        if any(image_dir.iterdir()):
            raise RuntimeError(
                f"이미지 폴더가 비어 있지 않음: {image_dir}"
            )

        if any(label_dir.iterdir()):
            raise RuntimeError(
                f"라벨 폴더가 비어 있지 않음: {label_dir}"
            )


def to_yolo_line(obj, image_width, image_height):
    x, y, width, height = obj["bbox_xywh"]

    x_center = (x + width / 2.0) / image_width
    y_center = (y + height / 2.0) / image_height
    norm_width = width / image_width
    norm_height = height / image_height

    values = [
        x_center,
        y_center,
        norm_width,
        norm_height,
    ]

    if not all(0.0 < value <= 1.0 for value in values):
        raise RuntimeError(
            f"YOLO 정규화 범위 이상: {values}"
        )

    return (
        f'{obj["class_id"]} '
        f"{x_center:.8f} "
        f"{y_center:.8f} "
        f"{norm_width:.8f} "
        f"{norm_height:.8f}"
    )


def main():
    video_to_split = load_video_splits()
    ensure_empty_output_dirs()

    image_counts = Counter()
    object_counts = Counter()
    class_counts = Counter()

    seen_basenames = set()

    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            row = json.loads(line)

            video_id = str(row["video_id"])
            split = video_to_split.get(video_id)

            if split is None:
                raise RuntimeError(
                    f"분할표에 없는 video_id: {video_id}"
                )

            basename = Path(row["image_path"]).name

            if basename in seen_basenames:
                raise RuntimeError(
                    f"이미지 파일명 중복: {basename}"
                )

            seen_basenames.add(basename)

            source_image = SOURCE_IMAGE_DIR / basename

            if not source_image.is_file():
                raise FileNotFoundError(
                    f"원본 이미지 없음: {source_image}"
                )

            image_link = (
                YOLO_ROOT
                / "images"
                / split
                / basename
            )

            relative_target = os.path.relpath(
                source_image,
                start=image_link.parent,
            )

            image_link.symlink_to(relative_target)

            label_path = (
                YOLO_ROOT
                / "labels"
                / split
                / f"{Path(basename).stem}.txt"
            )

            label_lines = [
                to_yolo_line(
                    obj,
                    row["image_width"],
                    row["image_height"],
                )
                for obj in row["objects"]
            ]

            if not label_lines:
                raise RuntimeError(
                    f"객체가 없는 매니페스트 행: {line_number}"
                )

            label_path.write_text(
                "\n".join(label_lines) + "\n",
                encoding="utf-8",
            )

            image_counts[split] += 1
            object_counts[split] += len(row["objects"])

            for obj in row["objects"]:
                class_counts[
                    (split, obj["class_id"])
                ] += 1

            total_images = sum(image_counts.values())

            if total_images % 10000 == 0:
                print(
                    f"진행: {total_images:,}장"
                )

    print()

    for split in ["train", "val", "test"]:
        print(f"[{split}]")
        print(f"이미지: {image_counts[split]:,}")
        print(f"객체: {object_counts[split]:,}")

        for class_id in range(3):
            print(
                f"class {class_id}: "
                f"{class_counts[(split, class_id)]:,}"
            )

        print()

    print(
        f"전체 이미지: "
        f"{sum(image_counts.values()):,}"
    )
    print(
        f"전체 객체: "
        f"{sum(object_counts.values()):,}"
    )


if __name__ == "__main__":
    main()
