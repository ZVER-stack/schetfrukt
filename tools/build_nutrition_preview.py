"""Add nutrition to the exact colleague Colab-orange Windows build, preserving its model."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = 'https://github.com/ZVER-stack/schetfrukt/releases/download/v0.3.9-colab-orange-testing/SchetFrukt-Colab-Orange-Windows.zip'
BASE_SHA256 = '0ac9dcb9770049ec27f8d1e99e14b30ace103ef733a493377db9597d5896c0cd'
PREFIX = 'SchetFrukt-Colab-Preview/'
OVERLAY = ('serve.py', 'nutrition.py', 'configs/nutrition-usda.json',
           'ui/app.js', 'ui/nutrition.js', 'ui/index.html', 'ui/style.css',
           'docs/nutrition.md', 'docs/nutrition-final-build.md')
MODEL_CODE = ('core.py', 'crop_refiner.py', 'scene_router.py', 'detection_views.py')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def build(archive, output):
    archive, output = Path(archive), Path(output)
    if archive.resolve() == output.resolve():
        raise ValueError('Output must differ from the original colleague archive.')
    if digest(archive.read_bytes()) != BASE_SHA256:
        raise ValueError('Base archive does not match the published v0.3.9-colab-orange-testing build.')
    original = {}
    with ZipFile(archive) as source:
        for item in source.infolist():
            name = item.filename
            if not name.startswith(PREFIX) or '\\' in name or '..' in PurePosixPath(name).parts:
                raise ValueError('Unexpected path in base archive: ' + name)
            if not item.is_dir():
                relative = name[len(PREFIX):]
                if relative in original:
                    raise ValueError('Duplicate base path: ' + name)
                original[relative] = source.read(item)
    for name in MODEL_CODE:
        if (ROOT / name).read_bytes().replace(b'\r\n', b'\n') != original[name].replace(b'\r\n', b'\n'):
            raise ValueError('Model code differs from the colleague build: ' + name)
    files = dict(original)
    for name in OVERLAY:
        files[name] = (ROOT / name).read_bytes()
    files['README.md'] = original['README.md'] + '''

## Сборка с КБЖУ

В эту сборку добавлен расчёт КБЖУ. Веса, public.json, пороги и выбор садовой модели
сохранены из v0.3.9-colab-orange-testing без изменений. Запуск: start-preview.cmd,
адрес: http://127.0.0.1:8002. Сначала распакуйте весь архив в новую папку,
а затем запускайте приложение. Не используйте папку с чужими release.json/final.pt.

После распознавания введите общую массу съедобной части каждого вида фруктов,
в граммах, и нажмите «Рассчитать». Для бананов и апельсинов — без кожуры.
Масса не определяется по фото. Карточки показывают USDA и значения на 100 г.
Расчёт сохраняется со сценой и экспортируется в CSV/JSON; подробности —
docs/nutrition.md. Интернет для КБЖУ после установки зависимостей не нужен.

История хранится в state/scenes.sqlite3 в папке приложения. Если нужна прежняя
история, закройте оба приложения и скопируйте этот файл из старой папки в новую,
предварительно сохранив резервные копии обеих баз. Старые сцены поддерживаются.
BUILD.json и SHA256SUMS.txt позволяют проверить состав и происхождение сборки.
'''.encode('utf-8')
    preserved = {name: digest(raw) for name, raw in original.items()
                 if name.startswith('weights/') or name in ('public.json', *MODEL_CODE, 'start-preview.cmd', 'start.cmd', 'comparison.json', 'comparison-colab-orange.json')}
    assert all(files[name] == original[name] for name in preserved)
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = {'build': 'v0.3.10-nutrition', 'source_commit': commit,
                'base_release': 'v0.3.9-colab-orange-testing', 'base_archive_url': BASE_URL,
                'base_archive_sha256': BASE_SHA256, 'model_changed': False,
                'preserved_sha256': preserved, 'overlay': list(OVERLAY),
                'notes': 'Nutrition UI/API only. Original local-testing model status and limitations remain in public.json.'}
    files['BUILD.json'] = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
    files['SHA256SUMS.txt'] = ''.join(f'{digest(raw)}  {name}\n' for name, raw in sorted(files.items())).encode('utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'w', compression=ZIP_DEFLATED, compresslevel=6) as target:
        for name, raw in sorted(files.items()):
            target.writestr(PREFIX + name, raw)
    with ZipFile(output) as target:
        assert target.testzip() is None
        for name, raw in files.items():
            assert target.read(PREFIX + name) == raw
    sha = digest(output.read_bytes())
    output.with_suffix('.sha256.txt').write_text(f'{sha}  {output.name}\n', encoding='utf-8')
    return {'path': str(output), 'size': output.stat().st_size, 'sha256': sha, 'manifest': manifest}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-archive', type=Path, required=True, help=BASE_URL)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.base_archive, args.output), ensure_ascii=False, indent=2))
