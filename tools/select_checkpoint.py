"""Select public checkpoints by reviewed validation Macro F1, without test inference."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path);p.add_argument('weights_dir',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--review',type=Path,required=True);p.add_argument('--size',type=int,default=512)
    a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    os.environ.setdefault('YOLO_CONFIG_DIR',str(a.output.resolve()/'settings'))
    paths=sorted(a.weights_dir.glob('epoch*.pt'),key=lambda f:int(f.stem[5:]))
    if not paths:p.error('No epoch*.pt checkpoints. Train with save_period=1.')
    candidates=[]
    for path in paths:
        epoch=int(path.stem[5:])+1;folder=a.output/f'epoch-{epoch:02}'
        folder.mkdir(exist_ok=True)
        with (folder/'evaluation.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,str(Path(__file__).with_name('evaluate_robust.py')),str(a.data),str(path),str(folder),'--review',str(a.review),'--size',str(a.size)],stdout=log,stderr=subprocess.STDOUT,check=True)
        report=json.loads((folder/'report.json').read_text(encoding='utf-8'))['reviewed_val']
        row={'epoch':epoch,'weights':str(path),**{k:report[k] for k in ['macro_f1','count_mae','map50','map50_95','confidence']}}
        candidates.append(row);print(json.dumps(row),flush=True)
    best=max(candidates,key=lambda r:(r['macro_f1'],-r['count_mae'],r['map50']))
    from ultralytics.utils.torch_utils import strip_optimizer
    output=a.output/'selected.pt'
    strip_optimizer(best['weights'],s=str(output))
    (a.output/'selection.json').write_text(json.dumps({**best,'criterion':'Maximum reviewed validation Macro F1; ties: count MAE, then mAP50. No test/stress selection.','candidates':candidates,'deployment_sha256':hashlib.sha256(output.read_bytes()).hexdigest()},indent=2),encoding='utf-8')
