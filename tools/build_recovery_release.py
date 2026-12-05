"""Package the verified recovery extension on top of the published v0.4.0 ZIP."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
BASE_SHA='0b22283b179564ed9519390a0118ea89a9e8516b55ea9ea83373383e8d557325'
PREFIX='SchetFrukt-Final/'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def build(archive, components, output):
    assert archive.resolve()!=output.resolve()
    assert sha(archive.read_bytes())==BASE_SHA,'Wrong v0.4.0 base archive.'
    with ZipFile(archive) as source:
        assert all(name.startswith(PREFIX) and '..' not in Path(name).parts for name in source.namelist())
        files={name[len(PREFIX):]:source.read(name) for name in source.namelist() if not name.endswith('/')}
    preserved={name:sha(raw) for name,raw in files.items() if name.startswith('weights/')}
    for name in ('core.py','serve.py','fruit_recovery.py','tight_fruit_boxes.py','banana_recheck.py','focused_fruit.py','docs/recovery-v041.md'):
        files[name]=(ROOT/name).read_bytes()
    files['public.json']=(ROOT/'configs/recovery-v041.json').read_bytes()
    profile=json.loads(files['public.json']);settings=profile['settings']
    for name,key in [('recovery-fruit.pt','recovery_weights_sha256'),('recovery-refiner.pt','recovery_refiner_sha256')]:
        raw=(components/'weights'/name).read_bytes();assert sha(raw)==settings[key]
        files['weights/'+name]=raw
    assert all(sha(files[name])==expected for name,expected in preserved.items())
    assert sha(files['weights/public-fruit.pt'])==profile['weights_sha256']
    assert sha(files['weights/crop-refiner.pt'])==settings['refiner_sha256']
    files['README.md']=('''# СчётФрукт v0.4.3

Распакуйте целиком в новую папку. Запустите start-preview.cmd: http://127.0.0.1:8002.
Добавлены дополнительная проверка пропущенных объектов и проход для тёмных сцен.
КБЖУ и история сохранены. Подробные результаты и ограничения: docs/recovery-v041.md.
Для старой истории закройте обе копии приложения, сделайте резервные копии баз
и перенесите state/scenes.sqlite3 в новую папку. Не используйте посторонние final.pt/release.json.

''').encode('utf-8')+files['README.md']
    for name in ('working-point.json','reported-cases.json','crop-training.json'):
        files['reports/recovery-v041/'+name]=(ROOT/'reports/recovery-v041'/name).read_bytes()
    manifest={'build':'v0.4.3','source_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
        'base_release':'v0.4.0','base_archive_sha256':BASE_SHA,'preserved_original_weights':preserved,
        'weights_sha256':{name:sha(raw) for name,raw in files.items() if name.startswith('weights/')},
        'settings_sha256':sha(files['public.json']),'recovery_code_sha256':sha(files['fruit_recovery.py']),
        'scope':'Development-verified recovery. Organizer evaluation not performed; original and prepared own views are paired.'}
    files['BUILD.json']=json.dumps(manifest,ensure_ascii=False,indent=2).encode('utf-8')
    files.pop('SHA256SUMS.txt',None)
    files['SHA256SUMS.txt']=''.join(f'{sha(raw)}  {name}\n' for name,raw in sorted(files.items())).encode('utf-8')
    output.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(output,'w',ZIP_DEFLATED,compresslevel=6) as target:
        for name,raw in sorted(files.items()):target.writestr(PREFIX+name,raw)
    with ZipFile(output) as target:
        assert target.testzip() is None
        for name,raw in files.items():assert target.read(PREFIX+name)==raw
    return {'archive':str(output),'size':output.stat().st_size,'sha256':sha(output.read_bytes()),'manifest':manifest}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base','components','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.base,a.components,a.output),ensure_ascii=False,indent=2))
