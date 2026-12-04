from __future__ import annotations

import hashlib
import io
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps, UnidentifiedImageError

CLASSES = ('apple', 'banana', 'pear', 'orange')
EXTENSIONS = {'.jpg', '.jpeg', '.png'}
MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 36_000_000
ROOT = Path(__file__).resolve().parent
RUNTIME_DIR = Path(os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.runtime')))
os.environ.setdefault('MPLCONFIGDIR', str(RUNTIME_DIR / 'matplotlib'))
os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')


@dataclass(frozen=True)
class Settings:
    confidence: float = 0.25
    score_floor: float = 0.001
    nms_iou: float = 0.6
    image_size: int = 640
    max_det: int = 100
    augment: bool = False

    def __post_init__(self):
        if not 0 < self.score_floor <= self.confidence <= 1:
            raise ValueError('Некорректный порог уверенности.')
        if not 0 < self.nms_iou <= 1 or self.max_det != 100:
            raise ValueError('Некорректные параметры NMS или max_det.')
        if self.image_size < 320 or self.image_size % 32:
            raise ValueError('image_size должен быть не меньше 320 и кратен 32.')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def config(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    return Settings(**data['settings']), data.get('weights_sha256'), data.get('vocabulary', 'four')


def decode_photo(raw):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError('Размер фото должен быть от 1 байта до 16 МБ.')
    try:
        with Image.open(io.BytesIO(raw)) as original:
            if original.format not in {'JPEG', 'PNG'} or getattr(original, 'is_animated', False):
                raise ValueError('Нужна фотография JPEG или PNG.')
            if original.width * original.height > MAX_PIXELS:
                raise ValueError('Фото должно быть до 36 мегапикселей.')
            photo = ImageOps.exif_transpose(original)
            if 'A' in photo.getbands() or 'transparency' in photo.info:
                rgba = photo.convert('RGBA')
                white = Image.new('RGB', photo.size, 'white')
                white.paste(rgba, mask=rgba.getchannel('A'))
                return white
            return photo.convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Не удалось прочитать фотографию JPEG или PNG.') from exc


def photo_bytes(photo):
    image = io.BytesIO()
    photo.save(image, 'JPEG', quality=91)
    return image.getvalue()


def counts(boxes):
    totals = dict.fromkeys(CLASSES, 0)
    for box in boxes:
        totals[box['class']] += 1
    return totals


class Detector:
    def __init__(self, path, settings, expected_hash=None, device='cpu', vocabulary='four'):
        path = Path(path)
        if not path.is_file():
            raise ValueError(f'Веса не найдены: {path}. См. README.md.')
        self.weights_hash = sha256(path)
        if expected_hash and self.weights_hash != expected_hash:
            raise ValueError('Хеш весов расходится со значением в конфигурации.')
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        from ultralytics import YOLO

        self.model = YOLO(str(path), task='detect')
        names = {index: name.casefold().removesuffix(' (fruit)') for index, name in self.model.names.items()}
        if vocabulary == 'open-images':
            self.classes = {index: name for index, name in names.items() if name in CLASSES}
            if set(self.classes.values()) != set(CLASSES):
                raise ValueError('В стартовых весах Open Images должны быть все четыре класса.')
        elif tuple(names.values()) != CLASSES:
            raise ValueError(f'Ожидаются четыре класса весов в порядке {CLASSES}.')
        else:
            self.classes = names
        self.name = path.name
        self.settings = settings
        self.device = device
        self.lock = threading.Lock()

    def predict(self, photo, *, full_scores=False):
        options = self.settings
        with self.lock:
            start = perf_counter()
            result = self.model.predict(
                source=photo, conf=options.score_floor, iou=options.nms_iou,
                imgsz=options.image_size, max_det=options.max_det, device=self.device,
                verbose=False, agnostic_nms=False, augment=options.augment,
            )[0]
            rows = result.boxes.data.cpu().tolist()
            elapsed = round((perf_counter() - start) * 1000, 1)
        threshold = options.score_floor if full_scores else options.confidence
        boxes = [
            {'class': self.classes[int(class_id)], 'confidence': score, 'xyxy': [x1, y1, x2, y2]}
            for x1, y1, x2, y2, score, class_id in rows
            if int(class_id) in self.classes and score >= threshold and x2 > x1 and y2 > y1
        ]
        return boxes, elapsed
