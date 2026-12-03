"""Поділ даних, перетворення зображень і калібрувальна вибірка."""

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image
from torchvision import transforms


# Поділ і контрольні суми.

CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")


@dataclass(frozen=True)
class Sample:
    file: str
    label: str
    part: str

    def image_path(self, root: Path) -> Path:
        folder = f"seg_{self.part}"
        return root / folder / folder / self.label / self.file


def require_equal(name, actual, expected):
    if actual != expected:
        raise AssertionError(f"{name}: отримано {actual!r}, очікувалося {expected!r}.")
    return {"actual": actual, "expected": expected, "passed": True}


def filename_sum(rows):
    return sum(int(Path(row.file).stem) for row in rows)


def read_split(path: Path):
    subsets = {"train": [], "test": []}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != {"file", "label", "part"}:
            raise ValueError(f"Неочікувані колонки split.csv: {reader.fieldnames}")
        for row in reader:
            part = row["part"]
            if part in {"val", "validation"}:
                continue
            name, label = row["file"], row["label"]
            if part not in subsets or label not in CLASSES or not name:
                raise ValueError(f"Некоректний рядок split.csv {reader.line_num}: {row}")
            file = Path(name)
            if file.name != name or file.suffix != ".jpg" or not file.stem.isascii() or not file.stem.isdigit():
                raise ValueError(f"Некоректне ім’я зображення: {name}")
            subsets[part].append(Sample(name, label, part))
    return subsets


def check_split(subsets):
    expected = {"train": (1200, 11993084), "test": (1502, 33351444)}
    controls = {}
    for part, (count, total) in expected.items():
        rows = subsets[part]
        controls[part] = {
            "count": require_equal(f"Кількість зображень {part}", len(rows), count),
            "filename_sum": require_equal(f"Сума імен {part}", filename_sum(rows), total),
        }
    return controls


def check_image_paths(root, subsets):
    for part, rows in subsets.items():
        folder = f"seg_{part}"
        for label in CLASSES:
            directory = root / folder / folder / label
            if not directory.is_dir():
                raise FileNotFoundError(f"Відсутня тека класу: {directory}")
        for row in rows:
            path = row.image_path(root)
            if not path.is_file():
                raise FileNotFoundError(f"Відсутнє зображення з поділу: {path}")


def class_counts(rows):
    counts = Counter(row.label for row in rows)
    return {label: counts[label] for label in CLASSES}


# Однакові перетворення для калібрування і test.

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
QUALITY_BATCH = 64


class Images:
    def __init__(self, root, img_size):
        self.root = root
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def load(self, sample):
        with Image.open(sample.image_path(self.root)) as image:
            return self.transform(image.convert("RGB"))

    def single(self, sample):
        return np.ascontiguousarray(self.load(sample).unsqueeze(0).numpy(), dtype=np.float32)

    def batches(self, samples):
        # Черговість рядків test зберігається, включно з неповним останнім пакетом.
        for start in range(0, len(samples), QUALITY_BATCH):
            rows = samples[start:start + QUALITY_BATCH]
            yield torch.stack([self.load(row) for row in rows])


def labels_for(samples):
    return np.array([CLASSES.index(sample.label) for sample in samples])


# Вибірка train і подача зображень калібратору.

CALIBRATION_SEED = 0
CALIBRATION_COUNT = 200


def select_calibration_rows(train_rows):
    sorted_rows = sorted(train_rows, key=lambda row: row.file)
    indices = np.random.default_rng(CALIBRATION_SEED).permutation(len(sorted_rows))[:CALIBRATION_COUNT]
    selected = [sorted_rows[index] for index in indices]
    controls = {
        "count": require_equal("Кількість калібрувальних зображень", len(selected), CALIBRATION_COUNT),
        "filename_sum": require_equal("Сума імен калібрувальних зображень", filename_sum(selected), 1921470),
        "class_counts": require_equal(
            "Розподіл калібрувальних зображень",
            class_counts(selected),
            {"buildings": 40, "forest": 35, "glacier": 36, "mountain": 33, "sea": 29, "street": 27},
        ),
    }
    return selected, controls


class ImageReader(CalibrationDataReader):
    def __init__(self, images, rows):
        self.images = images
        self.rows = rows
        self.rewind()

    def get_next(self):
        row = next(self.remaining, None)
        if row is None:
            return None
        return {"input": self.images.single(row)}

    def rewind(self):
        self.remaining = iter(self.rows)
