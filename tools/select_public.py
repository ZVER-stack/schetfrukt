import argparse
from dataclasses import asdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from core import Detector, Settings
from metrics import coco_metrics, working_metrics
from pipeline import predict_dir, write_json

def select(weights,root,output,config):
    candidates=[]
    for size,augment in ((448,False),(640,False),(640,True)):
        settings=Settings(image_size=size,augment=augment)
        detector=Detector(weights,settings)
        records=predict_dir(detector,root/"images/val",root/"labels/val")
        scored=[working_metrics(records,i/100) for i in range(10,76,5)]
        best=max(scored,key=lambda m:(m["macro_f1"],-m["count_mae"],m["confidence"]))
        candidates.append({"size":size,"augment":augment,"images":len(records),**coco_metrics(records),**best})
    selected=max(candidates,key=lambda m:(m["macro_f1"],-m["count_mae"],m["map50_95"]))
    report={"weights":weights.name,"sha256":detector.weights_hash,**selected,"candidates":candidates}
    write_json(output,report)
    write_json(config,{"status":"public-finetuned","vocabulary":"four","weights_sha256":detector.weights_hash,
                       "settings":asdict(Settings(image_size=selected["size"],confidence=selected["confidence"],augment=selected["augment"]))})
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("weights","root","output","config"):
        p.add_argument(arg,type=Path)
    select(**vars(p.parse_args()))
