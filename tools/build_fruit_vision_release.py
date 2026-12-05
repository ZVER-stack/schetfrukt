"""Rebrand the pinned v0.4.3 package without changing any model component."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
BASE_SHA = 'd1f9af609e846916a095f8cd5b8c022eafcc0d3532aa0e571083f3deabfee5df'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def build(base, output):
    if base.resolve() == output.resolve() or sha(base.read_bytes()) != BASE_SHA:
        raise ValueError('Expected original v0.4.3 archive; never overwrite it.')
    with ZipFile(base) as archive:
        prefix = 'SchetFrukt-Final/'
        if not all(name.startswith(prefix) and '..' not in Path(name).parts for name in archive.namelist()):
            raise ValueError('Unsafe archive.')
        files = {name[len(prefix):]: archive.read(name) for name in archive.namelist() if not name.endswith('/')}
    frozen = json.loads((ROOT / 'FINAL_MODEL.json').read_text(encoding='utf-8'))
    for name, expected in frozen['files_sha256'].items():
        if sha(files[name]) != expected:
            raise ValueError(f'Original component differs: {name}')
    for name in ['ui/index.html', 'ui/label.html', 'serve.py', 'pipeline.py', 'annotate.py',
                 'README.md', 'FINAL_MODEL.json', 'tools/evaluate_final.py', 'tools/build_fruit_vision_release.py']:
        files[name] = (ROOT / name).read_bytes()
    for path in (ROOT / 'reports/fruit-vision').glob('*.json'):
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for name, expected in frozen['files_sha256'].items():
        if sha(files[name]) != expected:
            raise ValueError(f'Frozen component changed: {name}')
    manifest = {'build': 'v1.0.0', 'product': 'Fruit Vision',
                'source_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                'base_release': 'v0.4.3', 'base_archive_sha256': BASE_SHA,
                'model_signature': frozen['model_signature'],
                'weights_and_inference_unchanged': True,
                'weights_sha256': {name: sha(raw) for name, raw in files.items() if name.startswith('weights/')},
                'scope': 'Branding, README, immutable model manifest and evaluation tooling. No retraining or tuning.'}
    files['BUILD.json'] = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
    files.pop('SHA256SUMS.txt', None)
    files['SHA256SUMS.txt'] = ''.join(f'{sha(raw)}  {name}\n' for name, raw in sorted(files.items())).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'w', ZIP_DEFLATED, compresslevel=6) as target:
        for name, raw in sorted(files.items()):
            target.writestr('Fruit-Vision/' + name, raw)
    with ZipFile(output) as target:
        if target.testzip() is not None:
            raise ValueError('Archive CRC failed.')
        for name, raw in files.items():
            assert target.read('Fruit-Vision/' + name) == raw
    return {'size': output.stat().st_size, 'sha256': sha(output.read_bytes()), 'manifest': manifest}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.base, a.output), ensure_ascii=False, indent=2))
