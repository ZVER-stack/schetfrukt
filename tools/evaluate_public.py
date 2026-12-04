import argparse
import json
from collections import Counter
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from core import Detector, Settings, decode_photo, counts
from pipeline import predict_dir, write_json
from metrics import working_metrics,coco_metrics

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--vocab",default="four")
    p.add_argument("--augment",action="store_true")
    p.add_argument("--size",type=int,default=640)
    p.add_argument("--threshold",type=float)
    p.add_argument("--split",default="val")
    p.add_argument("--examples",type=Path)
    a=p.parse_args()
    settings=Settings(image_size=a.size,augment=a.augment)
    model=Detector(a.weights,settings,vocabulary=a.vocab)
    records=predict_dir(model,a.data/"images"/a.split,a.data/"labels"/a.split)
    scores=[working_metrics(records,t) for t in ([a.threshold] if a.threshold else [i/100 for i in range(10,76,5)])]
    chosen=max(scores,key=lambda s:(s["macro_f1"],-s["count_mae"],s["confidence"]))
    report={"weights":a.weights.name,"sha256":model.weights_hash,"size":a.size,"augment":a.augment,"images":len(records),
            **coco_metrics(records),**chosen}
    if a.split=="test":
        for stage in ("unripe","ripe","overripe"):
            selected=[r for r in records if r["image"].startswith("bn-"+stage+"_")]
            if selected:
                exact=sum(Counter(b["class"] for b in r["truth"]) ==
                          Counter(b["class"] for b in r["boxes"] if b["confidence"]>=chosen["confidence"])
                          for r in selected)
                report[stage]={"images":len(selected),"exact_per_class_count":exact,
                               **working_metrics(selected,chosen["confidence"])["classes"]["banana"]}
    if a.examples:
        for path in sorted(a.examples.glob("*.jpg")):
            boxes,_=model.predict(decode_photo(path.read_bytes()),full_scores=True)
            selected=[b for b in boxes if b["confidence"]>=chosen["confidence"]]
            report.setdefault("examples",{})[path.name]=dict(counts=counts(selected),boxes=selected)
    write_json(a.report, report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("examples","classes")}))
