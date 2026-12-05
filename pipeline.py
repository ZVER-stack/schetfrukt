from __future__ import annotations

import argparse
import json
import platform
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

from core import CLASSES, ROOT, RUNTIME_DIR, Detector, config, counts, decode_photo, sha256
from dataset import audit, images_in, minimum_errors, read_labels
from metrics import coco_inputs, coco_metrics, working_metrics


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def check_own(root, report=None):
    stats = audit(root)
    if report:
        write_json(report, stats)
    errors = minimum_errors(stats)
    if errors:
        raise ValueError('Минимальные требования к данным не выполнены:\n' + '\n'.join(errors))
    return stats


def train(args):
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    import yaml
    from ultralytics import YOLO

    check_own(args.root, ROOT / 'reports/data-audit.json')
    if not args.seed_weights.is_file():
        raise ValueError('Стартовые веса отсутствуют. См. README.md.')
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    training_config = run / 'data.yaml'
    # Ultralytics requires a validation path and uses it after the last epoch.
    # The diagnostic pass sees training frames only; external evaluation uses own/val.
    training_config.write_text(yaml.safe_dump({'path': args.root.resolve().as_posix(),
                                               'train': 'images/train', 'val': 'images/train',
                                               'names': list(CLASSES)}), encoding='utf-8')
    model = YOLO(str(args.seed_weights.resolve()), task='detect')
    options = dict(epochs=args.epochs, imgsz=args.image_size, batch=args.batch, device=args.device,
                   workers=0, seed=42, deterministic=True, val=False, plots=False,
                   amp=False, project=str(run), name='fit', exist_ok=False)
    metadata = {'seed_weights': args.seed_weights.name, 'seed_sha256': sha256(args.seed_weights),
                'trainer': options, 'own_manifest_sha256': sha256(args.root / 'manifest.csv')}
    write_json(run / 'run.json', metadata)
    model.train(data=str(training_config), **options)
    last = run / 'fit/weights/last.pt'
    temporary = args.output.with_suffix('.tmp')
    shutil.copyfile(last, temporary)
    temporary.replace(args.output)
    metadata['final_weights'] = args.output.name
    metadata['final_weights_sha256'] = sha256(args.output)
    write_json(run / 'run.json', metadata)
    print(f'Веса сохранены: {args.output}. Журнал: {run / "fit/results.csv"}')


def predict_dir(detector, folder, labels=None):
    records = []
    for path in images_in(folder):
        relative = path.relative_to(folder)
        photo = decode_photo(path.read_bytes())
        boxes, elapsed = detector.predict(photo, full_scores=True)
        row = {'image': relative.as_posix(), 'width': photo.width, 'height': photo.height,
               'inference_ms': elapsed, 'boxes': boxes}
        if labels:
            row['truth'] = read_labels(labels / relative.with_suffix('.txt'), photo.width, photo.height)
        records.append(row)
        print(f'{len(records):03} {relative}', flush=True)
    return records


def system_info(device):
    import importlib.metadata

    cpu = platform.processor() or platform.machine()
    detail = {'platform': platform.platform(), 'processor': cpu, 'device': device,
              'python': platform.python_version(), 'ultralytics': importlib.metadata.version('ultralytics'),
              'torch': importlib.metadata.version('torch')}
    if device != 'cpu':
        import torch

        if torch.cuda.is_available() and device.isdigit():
            detail['gpu'] = torch.cuda.get_device_name(int(device))
    return detail


def results(records, detector, settings, output, label, device):
    full = []
    for row in records:
        boxes = [box for box in row['boxes'] if box['confidence'] >= settings.confidence]
        full.append({**{key: value for key, value in row.items() if key != 'truth'},
                     'boxes': boxes, 'counts': counts(boxes)})
    index, predictions = coco_inputs(full)
    write_json(output / 'predictions.json', full)
    write_json(output / 'coco-predictions.json', predictions)
    write_json(output / 'image-index.json', index['images'])
    report = {'dataset': label, 'images': len(records), 'settings': asdict(settings),
              'model': detector.name, 'weights_sha256': detector.weights_hash, 'computer': system_info(device),
              'inference_ms_median': median(row['inference_ms'] for row in records),
              'inference_ms_median_after_first': median(row['inference_ms'] for row in records[1:]) if len(records) > 1 else None}
    if 'truth' in records[0]:
        report['images_without_targets'] = sum(not row['truth'] for row in records)
        report.update(coco_metrics(records))
        report.update(working_metrics(records, settings.confidence))
        mistakes = []
        for row, selected in zip(records, full):
            by_class = working_metrics([row], settings.confidence)['classes']
            errors = {name: {'fp': value['fp'], 'fn': value['fn']} for name, value in by_class.items()
                      if value['fp'] or value['fn']}
            if errors:
                mistakes.append({'image': row['image'], 'counts_expected': counts(row['truth']),
                                 'counts_predicted': selected['counts'], 'errors': errors})
        mistakes.sort(key=lambda row: -sum(value['fp'] + value['fn'] for value in row['errors'].values()))
        write_json(output / 'error-examples.json', mistakes)
    write_json(output / 'report.json', report)
    return report


def validate(args):
    check_own(args.root, ROOT / 'reports/data-audit.json')
    settings, _, _ = config(args.config)
    detector = Detector(args.weights, settings, device=args.device)
    records = predict_dir(detector, args.root / 'images/val', args.root / 'labels/val')
    scores = [working_metrics(records, score / 100) for score in range(5, 96, 5)]
    best = max(scores, key=lambda row: (row['macro_f1'], -row['count_mae'], row['confidence']))
    settings = replace(settings, confidence=best['confidence'])
    report = results(records, detector, settings, args.output, 'own-held-out', args.device)
    write_json(args.output / 'threshold-sweep.json', scores)
    write_json(args.freeze, {'status': 'frozen-after-own-validation', 'settings': asdict(settings),
                            'weights_sha256': detector.weights_hash, 'own_report_sha256': sha256(args.output / 'report.json')})
    print(f"Macro F1 = {report['macro_f1']:.4f}. Порог {settings.confidence:.2f} записан в {args.freeze}.")


def organizers(args):
    settings, expected_hash, _ = config(args.config)
    lock = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if not expected_hash or lock.get('status') != 'frozen-after-own-validation':
        raise ValueError('Укажите зафиксированный release.json, полученный после собственной проверки.')
    detector = Detector(args.weights, settings, expected_hash, args.device)
    records = predict_dir(detector, args.images, args.labels)
    report = results(records, detector, settings, args.output, 'organizers', args.device)
    if report['images'] != 100:
        print(f"Обработано {report['images']} кадров. По условиям организаторский набор содержит 100.")
    print(f'Автоматические результаты записаны в {args.output}.')


def main():
    parser = argparse.ArgumentParser(description='Данные, обучение и проверка Fruit Vision.')
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('audit')
    check.add_argument('--root', type=Path, default=ROOT / 'data/own')
    check.add_argument('--output', type=Path, default=ROOT / 'reports/data-audit.json')
    fit = commands.add_parser('train')
    fit.add_argument('--root', type=Path, default=ROOT / 'data/own')
    fit.add_argument('--seed-weights', type=Path, default=ROOT / 'weights/public-fruit.pt')
    fit.add_argument('--output', type=Path, default=ROOT / 'weights/final.pt')
    fit.add_argument('--run', type=Path, default=ROOT / 'runs/own-01')
    fit.add_argument('--epochs', type=int, default=20)
    fit.add_argument('--image-size', type=int, default=640)
    fit.add_argument('--batch', type=int, default=4)
    heldout = commands.add_parser('validate')
    heldout.add_argument('--root', type=Path, default=ROOT / 'data/own')
    heldout.add_argument('--output', type=Path, default=ROOT / 'reports/own')
    heldout.add_argument('--freeze', type=Path, default=ROOT / 'release.json')
    official = commands.add_parser('organizers')
    official.add_argument('--images', type=Path, required=True)
    official.add_argument('--labels', type=Path, help='Эталонные YOLO TXT, только если получены от организаторов.')
    official.add_argument('--output', type=Path, default=ROOT / 'reports/organizers')
    for command in (fit, heldout, official):
        command.add_argument('--device', default='cpu')
    for command in (heldout, official):
        command.add_argument('--weights', type=Path, default=ROOT / 'weights/final.pt')
    heldout.add_argument('--config', type=Path, default=ROOT / 'config.json')
    official.add_argument('--config', type=Path, default=ROOT / 'release.json')
    args = parser.parse_args()
    try:
        if args.command == 'audit':
            stats = check_own(args.root, args.output)
            print(json.dumps(stats, ensure_ascii=False, indent=2))
        else:
            {'train': train, 'validate': validate, 'organizers': organizers}[args.command](args)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
