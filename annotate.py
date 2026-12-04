from __future__ import annotations

import argparse
import csv
import json
import re
import uuid
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from core import CLASSES, ROOT, decode_photo, photo_bytes
from dataset import images_in, read_labels
from serve import Handler

FILES = {
    '/': ('label.html', 'text/html'),
    '/style.css': ('style.css', 'text/css'),
    '/label.js': ('label.js', 'text/javascript'),
}
ITEM = re.compile(r'/api/item/(\d+)(/photo)?')


def index_files(root, split):
    folder = root / 'images' / split
    all_files = images_in(folder)
    return [(path, root / 'labels' / split / path.relative_to(folder).with_suffix('.txt')) for path in all_files]


def make_manifest(root):
    rows = []
    for split in ('train', 'val'):
        for path, _ in index_files(root, split):
            parts = path.relative_to(root).parts
            if len(parts) < 4:
                raise ValueError(f'Положите снимок в папку серии: {path.name}.')
            rows.append(['/'.join(parts), parts[2]])
    with (root / 'manifest.csv').open('x', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(['image', 'series'])
        writer.writerows(rows)


class LabelHandler(Handler):
    def item(self, match):
        if match:
            index = int(match[1])
            if 0 <= index < len(self.server.files):
                return self.server.files[index]
        return None

    def do_GET(self):
        if not self.local_request():
            return self.bad_address()
        path = urlsplit(self.path).path
        if path in FILES:
            name, mime = FILES[path]
            return self.send(200, (ROOT / 'ui' / name).read_bytes(), f'{mime}; charset=utf-8')
        if path == '/api/list':
            return self.json([{'name': image.relative_to(self.server.root).as_posix(), 'done': label.exists()}
                              for image, label in self.server.files])
        match = ITEM.fullmatch(path)
        item = self.item(match)
        if not item:
            return self.missing()
        image, label = item
        try:
            if match[2]:
                return self.send(200, photo_bytes(decode_photo(image.read_bytes())), 'image/jpeg')
            return self.json({'boxes': read_labels(label) if label.exists() else []})
        except ValueError as exc:
            return self.json({'error': str(exc)}, 400)

    def do_POST(self):
        if not self.local_request():
            return self.bad_address()
        match = ITEM.fullmatch(urlsplit(self.path).path)
        item = self.item(match)
        if not item or match[2]:
            return self.missing()
        _, label = item
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length < 64_000:
                raise ValueError
            boxes = json.loads(self.rfile.read(length))
            if not isinstance(boxes, list) or len(boxes) > 400:
                raise ValueError
            lines = []
            for box in boxes:
                category = CLASSES.index(box['class'])
                x1, y1, x2, y2 = map(float, box['xyxy'])
                if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                    raise ValueError
                lines.append(f'{category} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}\n')
        except (ValueError, KeyError, TypeError):
            return self.json({'error': 'Некорректная рамка.'}, 400)
        label.parent.mkdir(parents=True, exist_ok=True)
        temporary = label.with_suffix(f'.{uuid.uuid4().hex}.tmp')
        try:
            temporary.write_text(''.join(lines), encoding='utf-8')
            temporary.replace(label)
        except OSError:
            temporary.unlink(missing_ok=True)
            return self.json({'error': 'Не удалось сохранить разметку. Проверьте доступ к папке.'}, 500)
        return self.json({'saved': True})


def main():
    parser = argparse.ArgumentParser(description='Локальный редактор рамок YOLO.')
    parser.add_argument('--root', type=Path, default=ROOT / 'data/own')
    parser.add_argument('--split', choices=['train', 'val'], default='train')
    parser.add_argument('--manifest', action='store_true', help='Создать manifest.csv и выйти.')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    try:
        if args.manifest:
            make_manifest(args.root)
            print(f'Создан {args.root / "manifest.csv"}')
            return
        files = index_files(args.root, args.split)
    except (ValueError, FileExistsError) as exc:
        parser.exit(1, f'{exc}\n')
    with ThreadingHTTPServer(('127.0.0.1', args.port), LabelHandler) as instance:
        instance.files, instance.root = files, args.root
        address = f'http://127.0.0.1:{instance.server_port}'
        print(f'Разметка {args.split} — {address}', flush=True)
        if args.open:
            webbrowser.open(address)
        try:
            instance.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
