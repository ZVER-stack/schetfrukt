"""Build the combined SchetFrukt Windows release from the published nutrition ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
BASE_RELEASE = 'v0.3.10-nutrition'
BASE_SHA256 = 'c98b23023fe90aeb6161122bc483b02c359b4067569cf81ff337d50ed5ff3c48'
BASE_PREFIX = 'SchetFrukt-Colab-Preview/'
FINAL_PREFIX = 'SchetFrukt-Final/'
OVERLAY = (
    'core.py', 'serve.py', 'tight_fruit_boxes.py', 'banana_recheck.py', 'focused_fruit.py', 'nutrition.py', 'configs/nutrition-usda.json',
    'ui/index.html', 'ui/app.js', 'ui/style.css', 'ui/nutrition.js',
    'docs/nutrition.md', 'docs/nutrition-final-build.md',
)

README = """# СчётФрукт

Распакуйте архив в отдельную папку и запустите start-preview.cmd. Приложение откроется по адресу http://127.0.0.1:8002. Для первой установки нужны интернет и Python 3.12 x64 либо uv.

Загрузите JPG или PNG. Приложение определит яблоки, бананы, груши и апельсины. На обычных фото оно уточняет рамки по границам видимых плодов, перепроверяет объекты в компактных группах фруктов на увеличенном фрагменте, а для садовых кадров автоматически выбирает веса из Colab.

Для расчёта КБЖУ введите общую массу съедобной части каждого найденного вида в граммах. Бананы и апельсины взвешивайте без кожуры. Нажмите «Рассчитать», затем «Сохранить». Фото, рамки и расчёт сохраняются локально. КБЖУ включено в экспорт CSV и JSON. Справочные значения и источники показаны в приложении.

История хранится в state/scenes.sqlite3. Для переноса закройте обе копии приложения, сделайте резервную копию и перенесите этот файл в папку state нового приложения. Старые сцены открываются в новой сборке. Кнопка «Распознать заново» обновляет рамки.

Сведения о модели и её проверках доступны в BUILD.json и отчётах comparison.json и comparison-colab-orange.json. Подробности расчёта КБЖУ приведены в docs/nutrition.md.
"""


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_base(path):
    if digest(path.read_bytes()) != BASE_SHA256:
        raise ValueError(f'Expected the published archive from {BASE_RELEASE}.')
    files = {}
    with ZipFile(path) as archive:
        for item in archive.infolist():
            name = PurePosixPath(item.filename)
            if (not item.filename.startswith(BASE_PREFIX) or name.is_absolute() or
                    '\\' in item.filename or '..' in name.parts):
                raise ValueError(f'Unexpected path: {item.filename}')
            if item.is_dir():
                continue
            relative = item.filename.removeprefix(BASE_PREFIX)
            if relative in files:
                raise ValueError(f'Duplicate file: {relative}')
            files[relative] = archive.read(item)
    return files


def build(base, output):
    files = read_base(base)
    original_manifest = json.loads(files['BUILD.json'])
    components = {name: digest(data) for name, data in files.items() if name.startswith('weights/')}
    prior_components = {name: value for name, value in original_manifest['preserved_sha256'].items()
                        if name.startswith('weights/')}
    if len(components) != 5 or components != prior_components:
        raise ValueError('The model components in the nutrition archive do not match its manifest.')
    for name in OVERLAY:
        files[name] = (ROOT/name).read_bytes()
    profile = json.loads(files['public.json'])
    profile['settings']['tight_boxes'] = True
    profile['settings']['banana_recheck'] = True
    profile['settings']['focus_recheck'] = True
    files['public.json'] = (json.dumps(profile, ensure_ascii=False, indent=2)+'\n').encode()
    files['README.md'] = README.encode()
    commit = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'], text=True).strip()
    files['BUILD.json'] = (json.dumps({
        'build': 'v0.4.2',
        'source_commit': commit,
        'base_release': BASE_RELEASE,
        'base_archive_sha256': BASE_SHA256,
        'model_weights_sha256': components,
        'settings_sha256': digest(files['public.json']),
        'changes': ['nutrition', 'tight-boxes-on-general-scenes', 'hide-header-model-label', 'recheck-overlapping-bananas', 'filter-large-background',
                    'recheck-fruit-groups', 'refine-visible-bounds'],
    }, ensure_ascii=False, indent=2)+'\n').encode()
    files.pop('SHA256SUMS.txt')
    files['SHA256SUMS.txt'] = ''.join(f'{digest(data)}  {name}\n' for name,data in sorted(files.items())).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x') as release:
        for name, data in sorted(files.items()):
            item = ZipInfo(FINAL_PREFIX+name)
            item.compress_type = ZIP_DEFLATED
            release.writestr(item, data)
    with ZipFile(output) as release:
        if release.testzip() or any(release.read(FINAL_PREFIX+name) != data for name,data in files.items()):
            raise ValueError('Windows archive failed verification.')
    return digest(output.read_bytes())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(build(args.base_archive, args.output), args.output.name)
