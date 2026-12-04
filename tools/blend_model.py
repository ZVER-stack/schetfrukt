"""Interpolate compatible source/fine-tuned weights; evaluate on validation before use."""
import argparse
import os
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('finetuned',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--alpha',type=float,default=.5,help='Fine-tuned contribution between 0 and 1.')
    a=p.parse_args()
    if not 0<a.alpha<1:p.error('alpha must be between zero and one')
    os.environ.setdefault('YOLO_CONFIG_DIR',str(a.output.resolve().parent/'settings'))
    from ultralytics import YOLO
    import torch
    first,second=YOLO(str(a.source)),YOLO(str(a.finetuned))
    assert first.names==second.names
    old,new=first.model.state_dict(),second.model.state_dict()
    assert old.keys()==new.keys()
    with torch.no_grad():
        blended={key:old[key].float().lerp(new[key].float(),a.alpha) if torch.is_floating_point(new[key]) else new[key] for key in new}
        second.model.load_state_dict(blended,strict=True)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    second.save(str(a.output))
