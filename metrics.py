from __future__ import annotations

import io
from collections import Counter
from contextlib import redirect_stdout
from statistics import mean

from core import CLASSES


def iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    areas = (first[2] - first[0]) * (first[3] - first[1]) + (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (areas - intersection) if areas > intersection else 0.0


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def working_metrics(records, threshold):
    tp, fp, actual, absolute = (Counter() for _ in range(4))
    totals = []
    for record in records:
        expected = record['truth']
        selected = sorted((box for box in record['boxes'] if box['confidence'] >= threshold),
                          key=lambda box: -box['confidence'])
        real_count = Counter(box['class'] for box in expected)
        pred_count = Counter(box['class'] for box in selected)
        actual.update(real_count)
        totals.append(abs(len(selected) - len(expected)))
        for name in CLASSES:
            absolute[name] += abs(real_count[name] - pred_count[name])
        matched = set()
        for box in selected:
            name = box['class']
            candidates = [(iou(box['xyxy'], truth['xyxy']), index) for index, truth in enumerate(expected)
                          if truth['class'] == name and index not in matched]
            overlap, index = max(candidates, default=(0, -1))
            if overlap >= 0.50:
                tp[name] += 1
                matched.add(index)
            else:
                fp[name] += 1
    by_class = {}
    for name in CLASSES:
        precision = tp[name] / (tp[name] + fp[name]) if tp[name] + fp[name] else 0.0
        recall = tp[name] / actual[name] if actual[name] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        by_class[name] = {'precision': precision, 'recall': recall, 'f1': f1, 'gt': actual[name],
                          'tp': tp[name], 'fp': fp[name], 'fn': actual[name] - tp[name],
                          'mae': absolute[name] / len(records)}
    return {'classes': by_class, 'macro_f1': mean(row['f1'] for row in by_class.values()),
            'count_mae': mean(totals), 'iou': 0.50, 'confidence': threshold}


def coco_inputs(records):
    ids = {name: index for index, name in enumerate(CLASSES, 1)}
    reference = {'info': {}, 'categories': [{'id': ids[name], 'name': name} for name in CLASSES],
                 'images': [], 'annotations': []}
    predictions = []
    for image_id, row in enumerate(records, 1):
        reference['images'].append({'id': image_id, 'file_name': row['image'],
                                    'width': row['width'], 'height': row['height']})
        for truth in row.get('truth', []):
            bbox = xywh(truth['xyxy'])
            reference['annotations'].append({'id': len(reference['annotations']) + 1, 'image_id': image_id,
                                             'category_id': ids[truth['class']], 'bbox': bbox,
                                             'area': bbox[2] * bbox[3], 'iscrowd': 0})
        for box in row['boxes']:
            predictions.append({'image_id': image_id, 'category_id': ids[box['class']],
                                'bbox': xywh(box['xyxy']), 'score': box['confidence']})
    return reference, predictions


def coco_metrics(records):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    reference, predictions = coco_inputs(records)
    if not reference['annotations']:
        raise ValueError('Для вычисления mAP нужна эталонная разметка с объектами.')
    if not predictions:
        return {'map50': 0.0, 'map50_95': 0.0}
    with redirect_stdout(io.StringIO()):
        dataset = COCO()
        dataset.dataset = reference
        dataset.createIndex()
        evaluator = COCOeval(dataset, dataset.loadRes(predictions), 'bbox')
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {'map50': float(evaluator.stats[1]), 'map50_95': float(evaluator.stats[0])}
