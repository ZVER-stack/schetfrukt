"""Repeat the two CPU training stages using packaged data and recorded options."""
import argparse,json,os
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('seed',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--dry-run',action='store_true',help='Check portable data/config paths without starting training.')
    a=p.parse_args();root=a.data.resolve();out=a.output.resolve()
    os.environ['YOLO_CONFIG_DIR']=str(out/'settings');os.environ['YOLO_OFFLINE']='true';os.environ['YOLO_AUTOINSTALL']='false'
    import torch,yaml
    from ultralytics import YOLO
    from ultralytics.utils import torch_utils
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch_utils.NUM_THREADS=a.threads
    seed=a.seed.resolve()
    for stage,folder in [('corrected','training-data'),('hard','trusted-data')]:
        # Ultralytics resolves both YAML roots and train list entries absolutely.
        data=root/folder;spec=yaml.safe_load((data/'data.yaml').read_text())
        spec['path']=str(data)
        lines=(data/'train-weighted.txt').read_text().splitlines()
        paths=[(data/line.removeprefix('./')).resolve() for line in lines]
        assert paths and all(path.is_file() for path in paths), 'Training list contains missing images.'
        absolute=out/f'{stage}-train.txt';absolute.parent.mkdir(exist_ok=True,parents=True)
        absolute.write_text('\n'.join(str((data/line.removeprefix('./')).resolve()) for line in lines)+'\n')
        spec['train']=str(absolute)
        local=out/f'{stage}-data.yaml';local.write_text(yaml.safe_dump(spec,sort_keys=False))
        options=json.loads((root/f'{stage}-run.json').read_text())['options']
        options.update(data=str(local),project=str(out),name=stage,exist_ok=False,device='cpu',workers=0)
        if a.dry_run:
            print(stage,len(paths),'weighted samples; paths OK')
        else:
            YOLO(str(seed)).train(**options)
        seed=out/stage/'weights/last.pt'
    print(seed)
