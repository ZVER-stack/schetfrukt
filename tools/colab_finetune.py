"""Prepare GitHub release data and fine-tune the SchetFrukt detector in Colab."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import re
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageOps
import requests
import yaml

REPO = 'ZVER-stack/schetfrukt'
URL = f'https://github.com/{REPO}/releases/download'
CLASSES = ('apple', 'banana', 'pear', 'orange')
ASSETS = {
    'base': ('v0.3.1-lookalikes', 'fruit-detector-v2.pt', 'b2c720c7452e4131b60f088743f5d41aaade129640b35aa7eb3a5988cc2f2525'),
    'replay': ('v0.3.1-lookalikes', 'fruit-data-r3.zip', '9ce723658dfb120dabdc77027faa9c7e2cf867d464658402561ac094ef3a6d7e'),
    'eval': ('v0.3.0-real-scenes', 'fruit-data-v2.zip', 'd50476e8d59aad02192a2b80f83509ea60af18420d11eb339e709dcfef92e9df'),
    'reviewed': ('v0.3.2-finetuning-data', 'schetfrukt-finetune-reviewed-yolo.zip', 'a0ea68ecb4c3340eea4a0834ec1a749e803e007ced1aaedeb552c257e0742551'),
    'roboflow': ('v0.3.2-finetuning-data', 'schetfrukt-roboflow-review.zip', '1f8c34c7feeceaf105520f1b561321ce2942d9e006551091164431b257c9e8c8'),
    'baseline': ('v0.3.2-finetuning-data', 'schetfrukt-kaggle-baseline-yolo-voc.zip', 'b3617c1a80506c26c6093c76f93154cec353dc484dde9170c947014cb5f66104'),
    'pear640': ('v0.3.2-finetuning-data', 'pear640-yolo-ready.zip', 'ee51bae6079966b6a7190cc8099674b4f2f608a81ed8201ae2521388abac47d0'),
}
TEAM_TAG = 'v0.3.2-team-annotations'
TEAM_ASSET = 'schetfrukt-team-yolo.zip'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def asset(location, spec):
    tag, name, expected = spec
    target = location / name
    if not target.is_file() or sha(target) != expected:
        temp = target.with_suffix(target.suffix + '.partial')
        with requests.get(f'{URL}/{tag}/{name}', stream=True, timeout=(25, 120)) as response:
            response.raise_for_status()
            with temp.open('wb') as stream:
                for block in response.iter_content(1024 * 1024):
                    stream.write(block)
        if sha(temp) != expected:
            raise ValueError(f'Checksum failed: {name}')
        temp.replace(target)
    print(f'{name}: SHA-256 verified', flush=True)
    return target


def latest_team_asset():
    response = requests.get(f'https://api.github.com/repos/{REPO}/releases/tags/{TEAM_TAG}', timeout=25)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    for entry in response.json()['assets']:
        if entry['name'] == TEAM_ASSET:
            return TEAM_TAG, TEAM_ASSET, entry['digest'].removeprefix('sha256:')
    return None


def records(archive, prefix, source, split, aliases=None):
    stems = set(archive.namelist())
    for member in sorted(stems):
        if not member.startswith(prefix) or not member.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        label = member.replace('/images/', '/labels/', 1) if '/images/' in member else 'labels/' + member[7:]
        label = label.rsplit('.', 1)[0] + '.txt'
        if label not in stems:
            raise ValueError(f'Missing label: {member}')
        stem = PurePosixPath(member).stem
        key = aliases.get(member, stem) if aliases else stem
        yield source, split, key, member, label


def key_for(key):
    name = key.casefold()
    oi = re.search(r'(?<![a-f0-9])[a-f0-9]{16}(?![a-f0-9])', name)
    if oi:
        return 'oi-' + oi.group()
    baseline = re.fullmatch(r'(?:kg-)?(apple|banana|orange)_\d+', name)
    return name.removeprefix('kg-') if baseline else name


def reviewed_aliases(archive):
    member = 'schetfrukt-finetune-reviewed-yolo/manifest.csv'
    with archive.open(member) as raw:
        with io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as stream:
            return {
                'schetfrukt-finetune-reviewed-yolo/' + row['file']: row['source_image']
                for row in csv.DictReader(stream)
            }


def validated_labels(data):
    rows = []
    for line in data.decode('utf-8-sig').splitlines():
        if not line.strip():
            continue
        category, x, y, w, h = line.split()
        category = int(category)
        x,y,w,h = map(float,(x,y,w,h))
        if not (0 <= category < len(CLASSES) and -1e-6 <= x-w/2 < x+w/2 <= 1+1e-6
                and -1e-6 <= y-h/2 < y+h/2 <= 1+1e-6):
            raise ValueError(f'Invalid YOLO row: {line}')
        rows.append((category,x,y,w,h))
    return rows


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def prepare(root, require_team):
    downloads = root / 'downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    specs = dict(ASSETS)
    team = latest_team_asset()
    if team:
        specs['team'] = team
    if require_team and team is None:
        raise RuntimeError('No paired JPEG/YOLO team asset on GitHub yet. Publish schetfrukt-team-yolo.zip first.')
    files = {key: asset(downloads, value) for key,value in specs.items()}
    target = root / 'dataset'
    if target.exists():
        shutil.rmtree(target)
    expected_capacity = 3000
    fingerprints = np.empty((expected_capacity, 12, 12, 3), dtype=np.int16)
    keys, digests = {}, {}
    accepted, skipped = [], []
    train_items = 0
    heldout_items = 0
    pear_groups = Counter()

    def ingest(file, prefix, source, split, aliases=None, pear_limit=None):
        nonlocal train_items, heldout_items
        with ZipFile(file) as archive:
            for source, split, key, member, label in records(archive,prefix,source,split,aliases):
                image_data = archive.read(member)
                content_hash = hashlib.sha256(image_data).hexdigest()
                stem = PurePosixPath(member).stem
                canon = key_for(key)
                parent = stem.rsplit('_', 1)[0]
                reason = ''
                if canon in keys or content_hash in digests:
                    reason = 'same-source-or-bytes'
                elif pear_limit and pear_groups[parent] >= pear_limit:
                    reason = 'pear-crops-cap-per-parent'
                else:
                    with Image.open(io.BytesIO(image_data)) as image:
                        thumb = np.asarray(ImageOps.exif_transpose(image).convert('RGB').resize((12,12)),dtype=np.int16)
                    count = len(accepted)
                    if count >= expected_capacity:
                        raise ValueError('Increase deduplication index capacity for this dataset')
                    if count:
                        pool = fingerprints[:count]
                        scores = np.abs(pool-thumb).mean((1,2,3))
                        flipped = np.abs(pool-thumb[:,::-1]).mean((1,2,3))
                        if np.minimum(scores,flipped).min() < 4.5:
                            reason = 'similar-thumbnail'
                if reason:
                    skipped.append({'source':source,'split':split,'member':member,'reason':reason})
                    continue
                raw = archive.read(label)
                labels = validated_labels(raw)
                row_path = Path(split) / source / PurePosixPath(member).name
                image_path = target / 'images' / row_path
                label_path = target / 'labels' / row_path.with_suffix('.txt')
                image_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(image_data)
                label_path.write_bytes(raw)
                fingerprints[len(accepted)] = thumb
                keys[canon] = len(accepted)
                digests[content_hash] = len(accepted)
                accepted.append({'image':image_path.relative_to(target).as_posix(), 'label':label_path.relative_to(target).as_posix(),
                    'key':canon, 'sha256':content_hash,'source':source,'split':split,'source_file':member,
                    'boxes':dict(Counter(CLASSES[row[0]] for row in labels))})
                if split == 'train':
                    train_items += 1
                else:
                    heldout_items += 1
                if pear_limit:
                    pear_groups[parent] += 1

    # Prefer retained validation images if any source submitted a duplicate in its train split.
    ingest(files['eval'], 'fruit-data-v2/evaluation-data/images/val/', 'general', 'val')
    ingest(files['eval'], 'fruit-data-v2/evaluation-data/images/test/', 'real_scenes', 'test')
    ingest(files['pear640'], 'images/val/', 'pear640', 'val')
    if team:
        ingest(files['team'], 'images/val/', 'team', 'val')
        ingest(files['team'], 'images/train/', 'team', 'train')
    with ZipFile(files['reviewed']) as archive:
        aliases = reviewed_aliases(archive)
    ingest(files['reviewed'], 'schetfrukt-finetune-reviewed-yolo/images/train/', 'reviewed', 'train', aliases)
    ingest(files['roboflow'], 'schetfrukt-roboflow-review/public-review/images/', 'roboflow_public', 'train')
    ingest(files['replay'], 'fruit-data-r3/images/train/', 'replay', 'train')
    ingest(files['baseline'], 'schetfrukt-kaggle-baseline-yolo-voc/images/train/', 'kaggle_baseline', 'train')
    ingest(files['pear640'], 'images/train/', 'pear640', 'train', pear_limit=7)
    assert train_items >= 400 and heldout_items >= 150
    if team and not any(r['source']=='team' and r['split']=='train' for r in accepted):
        raise ValueError('Team archive contains no matching usable training pairs')
    data = {'path':str(target.resolve()),'train':'images/train','val':'images/val','test':'images/test','names':list(CLASSES)}
    (root/'data.yaml').write_text(yaml.safe_dump(data,sort_keys=False),encoding='utf-8')
    totals = defaultdict(Counter)
    for row in accepted:
        totals[row['split']][row['source']] += 1
    audit = {'counts':dict(totals),'team_included':team is not None,
             'skipped_reasons':dict(Counter(row['reason'] for row in skipped)),
             'assets':specs,'samples':accepted,'excluded':skipped}
    write_json(root/'dataset-audit.json',audit)
    print(json.dumps({key:audit[key] for key in ('counts','team_included','skipped_reasons')},indent=2),flush=True)


def overlap(first, second):
    w = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    h = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    a=(first[2]-first[0])*(first[3]-first[1])
    b=(second[2]-second[0])*(second[3]-second[1])
    return w*h / max(a+b-w*h, 1e-16)


def benchmark(model, root, audit):
    groups = {'general':[r for r in audit['samples'] if r['split']=='val' and r['source']=='general'],
              'pear640':[r for r in audit['samples'] if r['split']=='val' and r['source']=='pear640'],
              'real_scenes':[r for r in audit['samples'] if r['split']=='test'],
              'team':[r for r in audit['samples'] if r['split']=='val' and r['source']=='team']}
    output = {}
    for name, entries in groups.items():
        if not entries:
            continue
        paths = [root/'dataset'/r['image'] for r in entries]
        mode = model.predict(paths, stream=True, imgsz=640, conf=0.45, iou=0.6, max_det=300,
                             device=0, batch=16, verbose=False)
        errors, matches, exact = 0, np.zeros((4,3),dtype=int), 0
        for record,result in zip(entries,mode,strict=True):
            truth = validated_labels((root/'dataset'/record['label']).read_bytes())
            pred = [(*coords,int(category),score) for coords,category,score in zip(result.boxes.xyxyn.cpu().tolist(),
                 result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist(),strict=True)]
            gc = Counter(row[0] for row in truth)
            pc = Counter(row[-2] for row in pred)
            if name == 'pear640':
                errors += abs(gc[2]-pc[2])
                exact += gc[2] == pc[2]
            else:
                errors += sum(abs(gc[c]-pc[c]) for c in range(4))
                exact += gc == pc
            targets = [(c,(x-w/2,y-h/2,x+w/2,y+h/2)) for c,x,y,w,h in truth]
            unused=set(range(len(targets)))
            for x1,y1,x2,y2,c,score in sorted(pred,key=lambda row:row[-1],reverse=True):
                iou,index=max(((overlap((x1,y1,x2,y2), targets[i][1]),i)
                               for i in unused if targets[i][0]==c),default=(0,-1))
                if iou>=.5:
                    unused.remove(index)
                    matches[c,0]+=1
                else:
                    matches[c,1]+=1
            for i in unused:
                matches[targets[i][0],2]+=1
        per_class={}
        for c,(tp,fp,fn) in enumerate(matches.tolist()):
            if tp+fn:
                per_class[CLASSES[c]]={'p':tp/max(tp+fp,1),'r':tp/(tp+fn),
                                      'f1':2*tp/(2*tp+fp+fn),'tp':tp,'fp':fp,'fn':fn}
        output[name]={'images':len(entries),'count_mae':errors/len(entries),'exact_count':exact/len(entries),
                      'macro_f1':sum(r['f1'] for r in per_class.values())/len(per_class) if per_class else 0,
                      'classes':per_class}
    return output


def train(root, epochs, require_team):
    import torch
    import ultralytics
    from ultralytics import YOLO

    assert torch.cuda.is_available(), 'Choose a Colab GPU runtime before training'
    audit = json.loads((root/'dataset-audit.json').read_text('utf-8'))
    if require_team and not audit['team_included']:
        raise RuntimeError('Data preparation did not include the team dataset')
    out = root/'export'
    out.mkdir(exist_ok=True)
    base = root/'downloads'/ASSETS['base'][1]
    template = {'confidence':0.45,'nms_iou':0.6,'image_size':640,
                'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,
                'ultralytics':ultralytics.__version__,'platform':'Google Colab'}
    original = YOLO(str(base))
    metrics = {'configuration':template,'source_counts':audit['counts'],'team_included':audit['team_included'],
               'baseline':benchmark(original,root,audit)}
    write_json(out/'metrics-before.json',metrics)
    del original
    torch.cuda.empty_cache()
    settings = {'data':str(root/'data.yaml'),'epochs':epochs,'imgsz':640,'batch':16,'device':0,'workers':2,
                'optimizer':'AdamW','lr0':0.0007,'lrf':0.1,'weight_decay':0.0005,'warmup_epochs':1.0,
                'mosaic':0.35,'close_mosaic':3,'mixup':0.0,'degrees':3.0,'translate':0.08,'scale':0.30,
                'hsv_h':0.012,'hsv_s':0.45,'hsv_v':0.30,'seed':20261205,'patience':6,'save':True,
                'plots':False,'project':str(root/'runs'),'name':'finetune','exist_ok':False}
    candidate = YOLO(str(base))
    candidate.train(**settings)
    run = Path(candidate.trainer.save_dir)
    checkpoint = run/'weights'/'best.pt'
    assert checkpoint.is_file(), 'No checkpoint produced'
    shutil.copyfile(checkpoint,out/'best.pt')
    shutil.copyfile(run/'results.csv',out/'training-results.csv')
    shutil.copyfile(root/'dataset-audit.json',out/'dataset-audit.json')
    metrics['finetuned'] = benchmark(YOLO(str(checkpoint)),root,audit)
    metrics['training_options'] = settings
    metrics['checkpoint_sha256'] = sha(out/'best.pt')
    old,new=metrics['baseline']['general'],metrics['finetuned']['general']
    metrics['comparison'] = {'general_macro_f1_delta':new['macro_f1']-old['macro_f1'],
                             'general_count_mae_delta':new['count_mae']-old['count_mae'],
                             'pear640_count_mae_delta':metrics['finetuned']['pear640']['count_mae']-metrics['baseline']['pear640']['count_mae']}
    write_json(out/'metrics.json',metrics)
    with ZipFile(root/'schetfrukt-colab-results.zip','w',ZIP_DEFLATED,compresslevel=3) as bundle:
        for file in sorted(out.iterdir()):
            if file.is_file():
                bundle.write(file,file.name)
    print(json.dumps({'comparison':metrics['comparison'],'configuration':template,
                      'team_included':audit['team_included']},indent=2),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare','train'))
    parser.add_argument('--root',type=Path,default=Path('/content/schetfrukt-colab'))
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--require-team',action='store_true')
    args=parser.parse_args()
    if args.stage=='prepare':
        prepare(args.root,args.require_team)
    else:
        train(args.root,args.epochs,args.require_team)
