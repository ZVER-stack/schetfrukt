"""Evaluate frozen Fruit Vision with exactly the service's prediction path."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core import Detector, config, counts, decode_photo
from dataset import images_in, read_labels
from metrics import coco_inputs, coco_metrics, working_metrics
from serve import model_signature


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images', type=Path, help='Input photos; not used with --predictions.')
    p.add_argument('--labels', type=Path, help='Optional matching YOLO TXT directory.')
    p.add_argument('--predictions', type=Path, help='Recalculate metrics from saved outputs with truth.')
    p.add_argument('--output', type=Path, required=True, help='New directory; existing results are preserved.')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    if bool(a.images) == bool(a.predictions):
        p.error('Choose exactly one of --images or --predictions.')
    if a.output.exists():
        p.error('Output already exists; choose a new directory.')
    manifest_path = ROOT / 'FINAL_MODEL.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for name, expected in manifest['files_sha256'].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen component differs: {name}')
    confidence = manifest['confidence']
    signature = manifest['model_signature']
    if a.predictions:
        rows = json.loads(a.predictions.read_text(encoding='utf-8'))
    else:
        settings, expected, vocabulary = config(ROOT / 'public.json')
        detector = Detector(ROOT / 'weights/public-fruit.pt', settings, expected, a.device, vocabulary)
        if model_signature(detector) != signature:
            raise ValueError('Frozen model signature differs.')
        paths = images_in(a.images)
        rows = []
        for path in paths:
            relative = path.relative_to(a.images)
            photo = decode_photo(path.read_bytes())
            boxes, elapsed = detector.predict(photo)  # Same path as HTTP service, no full_scores bypass.
            row = {'image': relative.as_posix(), 'width': photo.width, 'height': photo.height,
                   'boxes': boxes, 'counts': counts(boxes), 'ms': elapsed}
            if a.labels:
                row['truth'] = read_labels(a.labels / relative.with_suffix('.txt'), photo.width, photo.height)
            rows.append(row)
            print(f'{len(rows):03} {relative}', flush=True)
    if not rows:
        raise ValueError('No images/records.')
    report = {'images': len(rows), 'confidence': confidence, 'matching_iou': .5,
              'model_signature': signature, 'python': platform.python_version(),
              'processor': platform.processor(), 'device': a.device,
              'ap_protocol': 'COCOeval of complete service outputs truncated at confidence 0.35; not low-score detector AP.'}
    if all('truth' in row for row in rows):
        report.update(working_metrics(rows, confidence))
        report.update(coco_metrics(rows))
        report['negative_images'] = sum(not row['truth'] for row in rows)
    times = [row['ms'] for row in rows if 'ms' in row]
    if times:
        report['median_inference_ms'] = median(times)
    a.output.mkdir(parents=True)
    write(a.output / 'predictions.json', rows)
    reference, predictions = coco_inputs(rows)
    write(a.output / 'coco-predictions.json', predictions)
    write(a.output / 'image-index.json', reference['images'])
    write(a.output / 'report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
