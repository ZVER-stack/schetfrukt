from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

from core import CLASSES, EXTENSIONS, decode_photo, sha256


def images_in(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f'Нет папки с изображениями: {folder}')
    files = sorted(path for path in folder.rglob('*') if path.is_file() and path.suffix.lower() in EXTENSIONS)
    if not files:
        raise ValueError(f'В папке нет JPEG или PNG: {folder}')
    if len({path.relative_to(folder).with_suffix('').as_posix().casefold() for path in files}) != len(files):
        raise ValueError(f'В папке есть разные файлы с одним именем для разметки: {folder}')
    return files


def read_labels(label, width=1, height=1):
    if not label.is_file():
        raise ValueError(f'Нет разметки: {label}. Для отрицательного кадра нужен пустой TXT.')
    boxes = []
    for number, line in enumerate(label.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            index, x, y, w, h = line.split()
            index = int(index)
            x, y, w, h = map(float, (x, y, w, h))
            x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
            if not (0 <= index < len(CLASSES) and w > 0 and h > 0
                    and all(math.isfinite(value) and -1e-5 <= value <= 1 + 1e-5 for value in (x1, y1, x2, y2))):
                raise ValueError
        except ValueError as exc:
            raise ValueError(f'{label}, строка {number}: неверная рамка YOLO.') from exc
        boxes.append({'class': CLASSES[index], 'xyxy': [max(x1, 0) * width, max(y1, 0) * height,
                                                        min(x2, 1) * width, min(y2, 1) * height]})
    return boxes


def audit(root):
    root = Path(root)
    manifest = root / 'manifest.csv'
    if not manifest.is_file():
        raise ValueError(f'Нет {manifest}. Образец находится в docs/manifest-example.csv.')
    groups = {}
    group_splits = {}
    with manifest.open(newline='', encoding='utf-8-sig') as source:
        reader = csv.DictReader(source)
        if not {'image', 'series'}.issubset(reader.fieldnames or []):
            raise ValueError('В manifest.csv нужны колонки image и series.')
        for row in reader:
            image = (row['image'] or '').strip().replace('\\', '/')
            series = (row['series'] or '').strip().casefold()
            if not image or not series or image in groups:
                raise ValueError(f'Пустая или повторная строка манифеста: {image!r}.')
            groups[image] = series
    present, checksums, stats = set(), set(), {}
    for split in ('train', 'val'):
        folder = root / 'images' / split
        images = images_in(folder)
        classes = Counter(dict.fromkeys(CLASSES, 0))
        negatives = 0
        for photo in images:
            name = photo.relative_to(root).as_posix()
            present.add(name)
            if name not in groups:
                raise ValueError(f'Нет серии съёмки для {name}.')
            series = groups[name]
            if group_splits.setdefault(series, split) != split:
                raise ValueError(f'Серия {series} попала в обе части.')
            checksum = sha256(photo)
            if checksum in checksums:
                raise ValueError(f'Обнаружен побайтовый дубликат: {name}.')
            checksums.add(checksum)
            decode_photo(photo.read_bytes())
            relative = photo.relative_to(folder).with_suffix('.txt')
            boxes = read_labels(root / 'labels' / split / relative)
            negatives += not boxes
            classes.update(box['class'] for box in boxes)
        stats[split] = {'images': len(images), 'positive': len(images) - negatives, 'negative': negatives,
                        'objects': dict(classes), 'series': sum(value == split for value in group_splits.values())}
    surplus = groups.keys() - present
    if surplus:
        raise ValueError(f'В манифесте есть отсутствующее фото: {min(surplus)}.')
    total = {'images': 0, 'positive': 0, 'negative': 0, 'objects': dict.fromkeys(CLASSES, 0)}
    for part in stats.values():
        for name in ('images', 'positive', 'negative'):
            total[name] += part[name]
        for name in CLASSES:
            total['objects'][name] += part['objects'][name]
    stats['total'] = total
    return stats


def minimum_errors(stats):
    problems = []
    for split, images, negative, count in (('train', 150, 30, 40), ('val', 50, 10, 15), ('total', 200, 40, 60)):
        part = stats[split]
        for actual, needed, name in [(part['images'], images, 'кадров'), (part['negative'], negative, 'без фруктов'),
                                     *((part['objects'][key], count, key) for key in CLASSES)]:
            if actual < needed:
                problems.append(f'{split}: {name} {actual}/{needed}')
    if stats['total']['positive'] < 160:
        problems.append(f"total: с фруктами {stats['total']['positive']}/160")
    return problems
