import csv
import io
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from annotate import LabelHandler, index_files, make_manifest
from core import CLASSES, Settings, decode_photo
from dataset import audit, minimum_errors, read_labels
from metrics import coco_metrics, working_metrics
from serve import server


def image_bytes(fmt='PNG'):
    stream = io.BytesIO()
    Image.new('RGB', (32, 24), '#e37039').save(stream, fmt)
    return stream.getvalue()


class TestDetector:
    name = 'test-fixture.pt'
    weights_hash = 'synthetic-for-testing'
    settings = Settings()

    def predict(self, photo):
        return [{'class': 'apple', 'confidence': .85, 'xyxy': [1, 2, 22, 23]}], 7


@contextmanager
def live_instance(instance):
    with instance:
        thread = threading.Thread(target=instance.serve_forever, daemon=True)
        thread.start()
        try:
            yield f'http://127.0.0.1:{instance.server_port}'
        finally:
            instance.shutdown()
            thread.join()


def live_server(db):
    return live_instance(server(TestDetector(), db, port=0))


def http(url, method='GET', data=None, headers=None):
    with urlopen(Request(url, data=data, method=method, headers=headers or {}), timeout=5) as response:
        return response.status, response.read()


class AppTests(unittest.TestCase):
    def test_jpeg_and_png_then_save_reopen_export(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / 'scenes.sqlite3'
            with live_server(db) as base:
                for fmt in ('JPEG', 'PNG'):
                    code, response = http(base + '/api/detect', 'POST', image_bytes(fmt), {'X-Filename': 'fruit.png'})
                    self.assertEqual(code, 201)
                    scene = json.loads(response)
                    self.assertEqual(scene['counts'], dict(apple=1, banana=0, pear=0, orange=0))
                self.assertEqual(json.loads(http(base + '/api/history')[1]), [])
                path = f'/api/scenes/{scene["id"]}'
                saved = json.loads(http(base + path, 'POST', b'')[1])
                self.assertEqual(json.loads(http(base + path, 'POST', b'')[1]), saved)
            with live_server(db) as base:
                self.assertEqual(json.loads(http(base + '/api/history')[1]), [saved])
                self.assertEqual(json.loads(http(base + path)[1]), saved)
                self.assertEqual(decode_photo(http(base + saved['photo_url'])[1]).size, (32, 24))
                report = json.loads(http(base + '/api/export?format=json&id=' + saved['id'])[1])
                self.assertEqual(report, saved)
                _, buffer = http(base + '/api/export?format=csv')
                [row] = list(csv.DictReader(io.StringIO(buffer.decode('utf-8-sig'))))
                self.assertEqual(row['apple'], '1')
                self.assertEqual(json.loads(row['boxes_xyxy_json']), saved['boxes'])

    def test_invalid_upload_and_unrelated_origin(self):
        with tempfile.TemporaryDirectory() as temp, live_server(Path(temp) / 'db.sqlite') as base:
            for raw, headers, expected in [(b'garbage', {}, 400), (image_bytes(), {'Origin': 'http://example.test'}, 403)]:
                with self.assertRaises(HTTPError) as error:
                    http(base + '/api/detect', 'POST', raw, headers)
                self.assertEqual(error.exception.code, expected)
                error.exception.close()


class DatasetTests(unittest.TestCase):
    def test_minima_include_sixty_per_class_overall(self):
        base = {'train': {'images': 150, 'negative': 30, 'objects': dict.fromkeys(CLASSES, 40)},
                'val': {'images': 50, 'negative': 10, 'objects': dict.fromkeys(CLASSES, 15)},
                'total': {'images': 200, 'negative': 40, 'positive': 160, 'objects': dict.fromkeys(CLASSES, 55)}}
        self.assertEqual(len(minimum_errors(base)), 4)

    def test_refuses_cross_split_series_and_missing_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split, fmt in [('train', 'PNG'), ('val', 'JPEG')]:
                (root / f'images/{split}').mkdir(parents=True)
                (root / f'labels/{split}').mkdir(parents=True)
                (root / f'images/{split}/fruit.png').write_bytes(image_bytes(fmt))
                (root / f'labels/{split}/fruit.txt').write_text('0 0.5 0.5 1 1\n', encoding='utf-8')
            (root / 'manifest.csv').write_text('image,series\nimages/train/fruit.png,x\nimages/val/fruit.png,x\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'обе части'):
                audit(root)
            self.assertEqual(read_labels(root / 'labels/train/fruit.txt', 30, 20)[0]['xyxy'], [0, 0, 30, 20])
            with self.assertRaisesRegex(ValueError, 'Нет разметки'):
                read_labels(root / 'missing.txt')

    def test_editor_saves_a_box_and_a_negative_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for split in ('train', 'val'):
                folder = root / 'images' / split / f'series-{split}'
                folder.mkdir(parents=True)
                for index in range(2):
                    (folder / f'{index}.png').write_bytes(image_bytes())
            make_manifest(root)
            with (root / 'manifest.csv').open(encoding='utf-8-sig', newline='') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
            instance = ThreadingHTTPServer(('127.0.0.1', 0), LabelHandler)
            instance.root = root
            instance.files = index_files(root, 'train')
            with live_instance(instance) as base:
                box = {'class': 'pear', 'xyxy': [.1, .2, .9, .8]}
                http(base + '/api/item/0', 'POST', json.dumps([box]).encode())
                http(base + '/api/item/1', 'POST', b'[]')
                loaded = json.loads(http(base + '/api/item/0')[1])['boxes'][0]
                self.assertEqual(loaded['class'], 'pear')
                for received, expected in zip(loaded['xyxy'], box['xyxy']):
                    self.assertAlmostEqual(received, expected)
                self.assertTrue(all(item['done'] for item in json.loads(http(base + '/api/list')[1])))
            self.assertEqual(instance.files[1][1].read_bytes(), b'')


class MetricTests(unittest.TestCase):
    def test_duplicate_and_negative_frame_count(self):
        apple = {'class': 'apple', 'xyxy': [0, 0, 10, 10]}
        predictions = [{**apple, 'confidence': .9}, {**apple, 'confidence': .8}]
        data = [{'truth': [apple], 'boxes': predictions}, {'truth': [], 'boxes': predictions[:1]}]
        metrics = working_metrics(data, .3)
        self.assertEqual(metrics['classes']['apple']['tp'], 1)
        self.assertEqual(metrics['classes']['apple']['fp'], 2)
        self.assertAlmostEqual(metrics['macro_f1'], .125)
        self.assertEqual(metrics['count_mae'], 1)

    def test_coco_perfect_boxes(self):
        fruit = [{'class': name, 'xyxy': [i * 10, 0, i * 10 + 9, 9], 'confidence': .9}
                 for i, name in enumerate(CLASSES)]
        metrics = coco_metrics([{'image': 'four.jpg', 'width': 40, 'height': 9, 'boxes': fruit, 'truth': fruit}])
        self.assertAlmostEqual(metrics['map50'], 1)
        self.assertAlmostEqual(metrics['map50_95'], 1)
