"""Smoke check real model inference, persisted history, and export through local HTTP."""
import argparse
import io
import json
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
from core import Detector, ROOT, config, sha256
from serve import server
from test_project import live_instance,http
from PIL import Image

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,default=ROOT/'weights/public-fruit.pt')
    p.add_argument('--config',type=Path,default=ROOT/'public.json')
    p.add_argument('--output',type=Path,default=ROOT/'reports/real-model-check.json')
    a=p.parse_args()
    settings,expected,vocab=config(a.config)
    detector=Detector(a.weights,settings,expected,vocabulary=vocab)
    runtime=ROOT/'.runtime';runtime.mkdir(exist_ok=True)
    records=[]
    with tempfile.TemporaryDirectory(dir=runtime) as temp:
        assert Path(temp).resolve().is_relative_to(runtime.resolve())
        db=Path(temp)/'check.sqlite3'
        with live_instance(server(detector,db,port=0,public_weights=True)) as url:
            for name in ['apples-and-pear.jpg','fruit-bowl.jpg']:
                raw=(ROOT/'examples'/name).read_bytes()
                code,payload=http(url+'/api/detect','POST',raw,{'X-Filename':name})
                assert code==201
                row=json.loads(payload)
                assert tuple(row['counts'])==('apple','banana','pear','orange')
                assert sum(row['counts'].values())==len(row['boxes'])
                assert row['weights_sha256']==detector.weights_hash
                code,saved=http(url+'/api/scenes/'+row['id'],'POST',b'')
                assert code==201
                records.append(json.loads(saved))
            buffer=io.BytesIO();Image.open(ROOT/'examples/apples-and-pear.jpg').save(buffer,'PNG')
            assert http(url+'/api/detect','POST',buffer.getvalue(),{'X-Filename':'fruit.png'})[0]==201
        with live_instance(server(detector,db,port=0,public_weights=True)) as url:
            assert json.loads(http(url+'/api/status')[1])['weights_sha256']==detector.weights_hash
            history=json.loads(http(url+'/api/history')[1])
            assert len(history)==2
            for saved in records:
                restored=json.loads(http(url+'/api/scenes/'+saved['id'])[1])
                assert restored==saved
                exported=json.loads(http(url+'/api/export?format=json&id='+saved['id'])[1])
                assert exported==saved
            old=records[0]
            raw=http(url+old['photo_url'])[1]
            new=json.loads(http(url+'/api/detect','POST',raw,{'X-Filename':old['filename']})[1])
            assert new['id']!=old['id']
            assert json.loads(http(url+'/api/scenes/'+old['id'])[1])==old
            assert http(url+'/api/export?format=csv')[0]==200
    result={'passed':True,'weights_sha256':detector.weights_hash,'checks':['real JPEG and PNG inference','class/count consistency','model hash','save','history after server restart','JSON and CSV export'],'examples':[{'image':name, 'counts':r['counts']} for name,r in zip(['apples-and-pear.jpg','fruit-bowl.jpg'],records)]}
    a.output.parent.mkdir(exist_ok=True,parents=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
