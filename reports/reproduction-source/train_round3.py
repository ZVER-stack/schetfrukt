"""Conservative continuation with corrected development labels and hard negatives."""
import json,os,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parent;OUT=BASE/'round3'
if __name__=='__main__':
    os.environ['YOLO_CONFIG_DIR']=str(OUT/'settings');os.environ['YOLO_OFFLINE']='true';os.environ['YOLO_AUTOINSTALL']='false'
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import torch_utils
    torch.set_num_threads(8);torch.set_num_interop_threads(1);torch_utils.NUM_THREADS=8
    seed=BASE/'final/fruit-real-scenes.pt'
    options=dict(data=str(OUT/'data/data.yaml'),epochs=4,imgsz=640,batch=8,workers=0,device='cpu',amp=False,plots=False,
        seed=20261207,deterministic=True,freeze=4,optimizer='AdamW',lr0=.00012,lrf=.2,cos_lr=True,warmup_epochs=.3,warmup_bias_lr=.001,
        weight_decay=.0005,patience=0,mosaic=.15,close_mosaic=2,mixup=0,hsv_h=.012,hsv_s=.35,hsv_v=.35,degrees=14,translate=.08,scale=.3,
        fliplr=.5,flipud=.1,shear=1.,box=9.,cls=.6,dfl=2.,max_det=100,iou=.6,project=str(OUT),name='fit',exist_ok=False,cache=False,save_period=1,val=False)
    (OUT/'run.json').write_text(json.dumps({'seed_sha256':hashlib.sha256(seed.read_bytes()).hexdigest(),'options':options,
        'notes':'Human-corrected user development cases, replay of trusted data and mined verified training negatives. No validation/test gradients.'},indent=2))
    YOLO(str(seed)).train(**options)
