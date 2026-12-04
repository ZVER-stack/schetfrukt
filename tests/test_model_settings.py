import csv,io,json,tempfile,unittest
from pathlib import Path
from core import Settings
from serve import server
from test_project import TestDetector,live_instance,http,image_bytes

class ModelSettingsHistoryTests(unittest.TestCase):
    def test_same_weights_new_settings_preserve_old_result_and_expose_new_signature(self):
        first=TestDetector();first.settings=Settings(confidence=.25)
        second=TestDetector();second.settings=Settings(confidence=.7,refiner_reject=.95)
        self.assertEqual(first.weights_hash,second.weights_hash)
        with tempfile.TemporaryDirectory() as temp:
            db=Path(temp)/'history.sqlite3'
            with live_instance(server(first,db,port=0)) as url:
                old=json.loads(http(url+'/api/detect','POST',image_bytes(),{'X-Filename':'test.png'})[1])
                saved=json.loads(http(url+'/api/scenes/'+old['id'],'POST',b'')[1])
                self.assertEqual(saved['model_signature'],json.loads(http(url+'/api/status')[1])['model_signature'])
            with live_instance(server(second,db,port=0)) as url:
                status=json.loads(http(url+'/api/status')[1])
                self.assertNotEqual(saved['model_signature'],status['model_signature'])
                restored=json.loads(http(url+'/api/scenes/'+saved['id'])[1])
                self.assertEqual(restored,saved)
                self.assertEqual(restored['model_settings']['confidence'],.25)
                [row]=list(csv.DictReader(io.StringIO(http(url+'/api/export?format=csv')[1].decode('utf-8-sig'))))
                self.assertEqual(row['model_signature'],saved['model_signature'])

if __name__=='__main__':unittest.main()
