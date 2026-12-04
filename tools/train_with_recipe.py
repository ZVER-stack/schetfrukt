"""Portable continuation from a recorded public-data recipe, with separate validation."""
import argparse,json,os,hashlib
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('seed_weights',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--recipe',type=Path,required=True);p.add_argument('--threads',type=int,default=8)
    p.add_argument('--device',default='cpu');p.add_argument('--epochs',type=int);p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();root=a.data.resolve();out=a.output.resolve();seed=a.seed_weights.resolve()
    assert seed.is_file(),'Seed weights missing.'
    assert not out.exists(),'Use a new output directory to preserve previous runs.'
    import yaml
    spec=yaml.safe_load((root/'data.yaml').read_text(encoding='utf-8-sig'))
    assert list(spec['names'])==['apple','banana','pear','orange'],'Unexpected class order.'
    train=root/spec['train']
    assert train.suffix=='.txt','Recipe datasets use an explicit weighted training list.'
    paths=[(root/line.removeprefix('./')).resolve() for line in train.read_text().splitlines() if line.strip()]
    assert paths and all(path.is_file() for path in paths),'Training list contains missing images.'
    out.mkdir(parents=True)
    absolute=out/'train-absolute.txt';absolute.write_text('\n'.join(path.as_posix() for path in paths)+'\n')
    spec['path']=str(root);spec['train']=str(absolute)
    local=out/'data.yaml';local.write_text(yaml.safe_dump(spec,sort_keys=False),encoding='utf-8')
    recipe=json.loads(a.recipe.read_text());options=dict(recipe['options'])
    options.update(data=str(local),project=str(out),name='fit',exist_ok=False,device=a.device,workers=0)
    if a.epochs is not None:options['epochs']=a.epochs
    assert options.get('val') is False,'External validation is selected separately after training.'
    with seed.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    metadata={'seed_sha256':digest,'options':options,'train_weighted':len(paths),'train_unique':len(set(paths)),
              'validation':'Trainer uses train diagnostics only. Evaluate an independent validation directory separately.'}
    (out/'run.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(metadata['train_unique'],'unique /',len(paths),'weighted samples; paths OK',flush=True)
    if not a.dry_run:
        os.environ['YOLO_CONFIG_DIR']=str(out/'settings');os.environ['YOLO_OFFLINE']='true';os.environ['YOLO_AUTOINSTALL']='false'
        import torch
        from ultralytics import YOLO
        from ultralytics.utils import torch_utils
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch_utils.NUM_THREADS=a.threads
        YOLO(str(seed)).train(**options)
        print(out/'fit/weights/last.pt',flush=True)
