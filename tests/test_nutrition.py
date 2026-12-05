import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError

from nutrition import calculate, catalog
from test_project import TestDetector, http, image_bytes, live_instance, live_server
from serve import server


class NutritionTests(unittest.TestCase):
    def test_colleague_model_label_survives_nutrition_integration(self):
        with tempfile.TemporaryDirectory() as temp:
            instance = server(TestDetector(), Path(temp) / 'db.sqlite', port=0,
                              model_label='YOLO · V5 с моделью для садовых сцен')
            with live_instance(instance) as base:
                self.assertEqual(json.loads(http(base + '/api/status')[1])['model_label'],
                                 'YOLO · V5 с моделью для садовых сцен')

    def test_portions_are_total_user_mass_not_multiplied_by_count(self):
        result = calculate({'apple': 150, 'banana': 200}, {'apple': 3, 'banana': 5, 'pear': 1})
        self.assertEqual(result['totals'], {
            'mass_g': 350, 'kcal': 256.0, 'protein_g': 2.57, 'fat_g': .915, 'carbs_g': 66.395})
        self.assertEqual(result['missing_classes'], ['pear'])
        self.assertEqual(result['portions']['apple']['fdc_id'], 171688)
        self.assertEqual(result['portions']['banana']['per_100g']['kcal'], 89)

    def test_empty_is_not_assumed_weight_and_zero_is_explicit(self):
        self.assertEqual(calculate({}, {'apple': 1})['missing_classes'], ['apple'])
        result = calculate({'apple': 0}, {'apple': 1})
        self.assertEqual(result['missing_classes'], [])
        self.assertEqual(result['totals']['kcal'], 0)
        self.assertEqual(calculate({'orange': 250.5}, {'orange': 1})['totals']['kcal'], 117.735)

    def test_validation_and_reference_isolation(self):
        for value in (True, None, '100', -1, 100001, 10**400, float('nan'), float('inf'), [], {}):
            with self.subTest(value=str(value)), self.assertRaises(ValueError):
                calculate({'apple': value}, {'apple': 1})
        for payload in ([], {'mango': 100}, {'pear': 100}):
            with self.assertRaises(ValueError):
                calculate(payload, {'apple': 1})
        changed = catalog()
        changed['foods']['apple']['per_100g']['kcal'] = 999
        self.assertEqual(catalog()['foods']['apple']['per_100g']['kcal'], 52)

    def test_draft_save_restart_edit_and_export_keep_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / 'scenes.sqlite3'
            with live_server(db) as base:
                self.assertEqual(json.loads(http(base + '/api/nutrition')[1])['foods']['pear']['fdc_id'], 169118)
                original = json.loads(http(base + '/api/detect', 'POST', image_bytes())[1])
                path = f'/api/scenes/{original["id"]}'
                updated = json.loads(http(base + path + '/nutrition', 'POST', b'{"masses_g":{"apple":150}}')[1])
                self.assertIsNone(updated['saved_at'])
                self.assertEqual(updated['nutrition']['totals']['kcal'], 78)
                self.assertEqual(json.loads(http(base + '/api/history')[1]), [])
                saved = json.loads(http(base + path, 'POST', b'')[1])
            with live_server(db) as base:
                self.assertEqual(json.loads(http(base + path)[1]), saved)
                edited = json.loads(http(base + path + '/nutrition', 'POST', b'{"masses_g":{"apple":200}}')[1])
                self.assertEqual(edited['saved_at'], saved['saved_at'])
                self.assertEqual({k: edited[k] for k in original}, {**original, 'saved_at': saved['saved_at']})
                self.assertEqual(json.loads(http(base + '/api/history')[1]), [edited])
                exported = json.loads(http(base + '/api/export?format=json&id=' + saved['id'])[1])
                self.assertEqual(exported['nutrition']['totals']['kcal'], 104)
                [row] = list(csv.DictReader(io.StringIO(http(base + '/api/export?format=csv')[1].decode('utf-8-sig'))))
                self.assertEqual(float(row['nutrition_mass_g']), 200)
                self.assertEqual(float(row['nutrition_kcal']), 104)
                self.assertEqual(json.loads(row['nutrition_json']), edited['nutrition'])
                cleared = json.loads(http(base + path + '/nutrition', 'POST', b'{"masses_g":{}}')[1])
                self.assertEqual(cleared['nutrition']['portions'], {})
                self.assertEqual(json.loads(http(base + path)[1]), cleared)

    def test_api_rejects_bad_input_without_replacing_saved_result(self):
        with tempfile.TemporaryDirectory() as temp, live_server(Path(temp) / 'db.sqlite') as base:
            record = json.loads(http(base + '/api/detect', 'POST', image_bytes())[1])
            path = f'/api/scenes/{record["id"]}'
            for body in (b'bad', b'[]', b'{"masses_g":{"apple":-1}}', b'{"masses_g":{"banana":100}}',
                         b'{"masses_g":{"apple":NaN}}', b'{"masses_g":{},"boxes":[]}'):
                with self.subTest(body=body), self.assertRaises(HTTPError) as error:
                    http(base + path + '/nutrition', 'POST', body)
                self.assertEqual(error.exception.code, 400)
                error.exception.close()
            self.assertEqual(json.loads(http(base + path)[1]), record)
            with self.assertRaises(HTTPError) as error:
                http(base + path + '/nutrition', 'POST', b'{"masses_g":{}}', {'Origin': 'http://example.test'})
            self.assertEqual(error.exception.code, 403)
            error.exception.close()
