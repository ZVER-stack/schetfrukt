from __future__ import annotations

import argparse
import csv
import io
import hashlib
import json
import re
import sqlite3
import threading
import uuid
import webbrowser
from collections import OrderedDict
from dataclasses import asdict
from contextlib import closing
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from core import CLASSES, MAX_BYTES, ROOT, Detector, config, counts, decode_photo, photo_bytes
from nutrition import calculate, catalog

STATIC = {
    '/': (ROOT / 'ui/index.html', 'text/html; charset=utf-8'),
    '/style.css': (ROOT / 'ui/style.css', 'text/css; charset=utf-8'),
    '/app.js': (ROOT / 'ui/app.js', 'text/javascript; charset=utf-8'),
    '/nutrition.js': (ROOT / 'ui/nutrition.js', 'text/javascript; charset=utf-8'),
}
RECORD_ROUTE = re.compile(r'/api/scenes/([0-9a-f]{32})(/photo)?')
NUTRITION_ROUTE = re.compile(r'/api/scenes/([0-9a-f]{32})/nutrition')


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


class SceneStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS scenes ('
                       'id TEXT PRIMARY KEY, saved_at TEXT NOT NULL, payload TEXT NOT NULL, photo BLOB NOT NULL)')
        self.drafts = OrderedDict()
        self.lock = threading.Lock()

    def stage(self, record, photo):
        with self.lock:
            self.drafts[record['id']] = (record, photo)
            if len(self.drafts) > 8:
                self.drafts.popitem(last=False)

    def save(self, scene_id):
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            existing = db.execute('SELECT payload FROM scenes WHERE id=?', (scene_id,)).fetchone()
            if existing:
                return json.loads(existing[0])
            if scene_id not in self.drafts:
                return None
            previous, photo = self.drafts[scene_id]
            record = {**previous, 'saved_at': now()}
            db.execute('INSERT INTO scenes VALUES (?, ?, ?, ?)',
                       (scene_id, record['saved_at'], json.dumps(record, ensure_ascii=False), photo))
            return record

    def get(self, scene_id, *, photo=False):
        column = 'photo' if photo else 'payload'
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(f'SELECT {column} FROM scenes WHERE id=?', (scene_id,)).fetchone()
        if row:
            return row[0] if photo else json.loads(row[0])
        with self.lock:
            draft = self.drafts.get(scene_id)
        return draft[1 if photo else 0] if draft else None

    def history(self, scene_id=None):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute('SELECT payload FROM scenes WHERE id=?', (scene_id,)) if scene_id else db.execute(
                'SELECT payload FROM scenes ORDER BY rowid DESC')
            return [json.loads(row[0]) for row in rows]

    def set_nutrition(self, scene_id, masses):
        with self.lock, closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute('SELECT payload FROM scenes WHERE id=?', (scene_id,)).fetchone()
            draft = self.drafts.get(scene_id)
            if not row and not draft:
                return None
            previous = json.loads(row[0]) if row else draft[0]
            record = {**previous, 'nutrition': {**calculate(masses, previous['counts']), 'updated_at': now()}}
            if row:
                db.execute('UPDATE scenes SET payload=? WHERE id=?',
                           (json.dumps(record, ensure_ascii=False), scene_id))
            else:
                self.drafts[scene_id] = (record, draft[1])
            return record


def model_signature(detector):
    settings = asdict(detector.settings)
    for name in ('tight_boxes', 'banana_recheck', 'focus_recheck'):
        if not settings.get(name):
            settings.pop(name, None)
    if not settings.get('recovery_weights_sha256'):
        for key in ('recovery_weights_sha256', 'recovery_refiner_sha256', 'recovery_image_size', 'recovery_raw_minimum', 'recovery_crop_minimum', 'recovery_margin', 'recovery_dark_pass'):
            settings.pop(key, None)
    payload = {'weights_sha256': detector.weights_hash, 'settings': settings}
    if settings.get('recovery_weights_sha256'):
        payload['recovery_code_sha256'] = hashlib.sha256((ROOT / 'fruit_recovery.py').read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def csv_data(records):
    output = io.StringIO(newline='')
    writer = csv.writer(output)
    writer.writerow(['id', 'filename', 'saved_at', 'photo_url', 'width', 'height', *CLASSES,
                     'model', 'weights_sha256', 'model_signature', 'confidence_threshold', 'boxes_xyxy_json',
                     'nutrition_mass_g', 'nutrition_kcal', 'nutrition_protein_g', 'nutrition_fat_g',
                     'nutrition_carbs_g', 'nutrition_json'])
    for row in records:
        name = row['filename']
        if name.lstrip().startswith(('=', '+', '-', '@')):
            name = "'" + name
        nutrition = row.get('nutrition')
        totals = nutrition['totals'] if nutrition and nutrition['portions'] else {}
        writer.writerow([row['id'], name, row['saved_at'], row['photo_url'], row['width'], row['height'],
                         *(row['counts'][key] for key in CLASSES), row['model'], row['weights_sha256'],
                         row.get('model_signature',''), row['confidence_threshold'], json.dumps(row['boxes'], ensure_ascii=False),
                         *(totals.get(key, '') for key in ('mass_g', 'kcal', 'protein_g', 'fat_g', 'carbs_g')),
                         json.dumps(nutrition, ensure_ascii=False) if nutrition else ''])
    return output.getvalue().encode('utf-8-sig')


class Handler(BaseHTTPRequestHandler):
    def local_request(self):
        host = self.headers.get('Host', '')
        origin = self.headers.get('Origin')
        return bool(re.fullmatch(r'(?:127\.0\.0\.1|localhost)(?::\d+)?', host)) and (
            not origin or origin == f'http://{host}')

    def send(self, code, body, mime, filename=None):
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        if filename:
            self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, code=200, filename=None):
        self.send(code, json.dumps(data, ensure_ascii=False).encode(), 'application/json; charset=utf-8', filename)

    def missing(self):
        self.json({'error': 'Запись не найдена. Если результат ещё не был сохранён, обработайте фото снова.'}, 404)

    def bad_address(self):
        self.json({'error': 'Откройте приложение через адрес локального сервера.'}, 403)

    def do_GET(self):
        if not self.local_request():
            return self.bad_address()
        url = urlsplit(self.path)
        store = self.server.store
        if url.path in STATIC:
            path, mime = STATIC[url.path]
            if path.is_file():
                return self.send(200, path.read_bytes(), mime)
        if url.path == '/api/history':
            return self.json(store.history())
        if url.path == '/api/nutrition':
            return self.json(catalog())
        if url.path == '/api/status':
            return self.json({'model': self.server.detector.name, 'weights_sha256': self.server.detector.weights_hash,
                'model_signature':model_signature(self.server.detector),'frozen': self.server.frozen, 'public_weights': self.server.public_weights, 'model_label': self.server.model_label})
        if url.path == '/api/export':
            arguments = parse_qs(url.query)
            scene_id = arguments.get('id', [None])[0]
            records = store.history(scene_id)
            if scene_id and not records:
                return self.missing()
            name = 'fruit-scene' if scene_id else 'fruit-history'
            file_type = arguments.get('format', ['json'])[0]
            if file_type == 'csv':
                return self.send(200, csv_data(records), 'text/csv; charset=utf-8', f'{name}.csv')
            if file_type == 'json':
                return self.json(records[0] if scene_id else records, filename=f'{name}.json')
            return self.json({'error': 'Поддерживаются JSON и CSV.'}, 400)
        match = RECORD_ROUTE.fullmatch(url.path)
        if match:
            scene_id, photo = match.groups()
            value = store.get(scene_id, photo=bool(photo))
            if value is not None:
                return self.send(200, value, 'image/jpeg') if photo else self.json(value)
        return self.missing()

    def do_POST(self):
        if not self.local_request():
            return self.bad_address()
        path = urlsplit(self.path).path
        match = NUTRITION_ROUTE.fullmatch(path)
        if match:
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 4096:
                    raise ValueError('Некорректный размер запроса КБЖУ.')
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict) or set(payload) != {'masses_g'}:
                    raise ValueError('Передайте массы в поле masses_g.')
                record = self.server.store.set_nutrition(match[1], payload['masses_g'])
            except (ValueError, UnicodeError) as exc:
                return self.json({'error': str(exc)}, 400)
            return self.json(record) if record else self.missing()
        if path == '/api/detect':
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if size <= 0 or size > MAX_BYTES:
                    raise ValueError('Размер фото должен быть от 1 байта до 16 МБ.')
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError('Получена только часть фотографии.')
                photo = decode_photo(raw)
            except ValueError as exc:
                return self.json({'error': str(exc)}, 400)
            filename = unquote(self.headers.get('X-Filename', 'photo.jpg')).replace('\\', '/').rsplit('/', 1)[-1]
            filename = ''.join(c for c in filename if c.isprintable())[:240] or 'photo.jpg'
            detector = self.server.detector
            try:
                boxes, elapsed = detector.predict(photo)
            except Exception as exc:
                self.log_error('Ошибка модели: %s', exc)
                return self.json({'error': 'Детекция завершилась ошибкой. Подробности в терминале.'}, 500)
            scene_id = uuid.uuid4().hex
            record = {'id': scene_id, 'filename': filename, 'width': photo.width, 'height': photo.height,
                      'photo_url': f'/api/scenes/{scene_id}/photo', 'saved_at': None, 'detected_at': now(),
                      'counts': counts(boxes), 'boxes': boxes, 'inference_ms': elapsed, 'model': detector.name,
                      'confidence_threshold': detector.settings.confidence, 'weights_sha256': detector.weights_hash,
                      'model_signature':model_signature(detector),'model_settings':asdict(detector.settings)}
            self.server.store.stage(record, photo_bytes(photo))
            return self.json(record, 201)
        match = RECORD_ROUTE.fullmatch(path)
        if match and not match[2]:
            record = self.server.store.save(match[1])
            if record:
                return self.json(record, 201)
        return self.missing()


def server(detector, db, port=8000, frozen=False, public_weights=False, model_label=None):
    instance = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    instance.store = SceneStore(db)
    instance.detector = detector
    instance.frozen = frozen
    instance.public_weights = public_weights
    instance.model_label = model_label
    return instance


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Локальное приложение Fruit Vision.')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--db', type=Path, default=ROOT / 'state/scenes.sqlite3')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--open', action='store_true', help='Открыть приложение в браузере.')
    args = parser.parse_args()
    release_weights = ROOT / 'weights/final.pt'
    release_config = ROOT / 'release.json'
    if args.weights is None and args.config is None and release_weights.is_file() and release_config.is_file():
        args.weights, args.config = release_weights, release_config
    args.weights = args.weights or ROOT / 'weights/public-fruit.pt'
    args.config = args.config or ROOT / 'public.json'
    try:
        settings, weights_hash, vocabulary = config(args.config)
        detector = Detector(args.weights, settings, weights_hash, args.device, vocabulary)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f'{exc}\n')
    release = json.loads(args.config.read_text(encoding='utf-8-sig'))
    stage = release.get('status')
    with server(detector, args.db, args.port, frozen=stage == 'frozen-after-own-validation',
                public_weights=stage == 'public-finetuned', model_label=release.get('display_name')) as instance:
        address = f'http://127.0.0.1:{instance.server_port}'
        print(f'Fruit Vision — {address}', flush=True)
        if args.open:
            webbrowser.open(address)
        try:
            instance.serve_forever()
        except KeyboardInterrupt:
            pass
