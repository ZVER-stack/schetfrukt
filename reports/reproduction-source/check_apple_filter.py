"""Development-only experiment: conservative rejection of apple lookalikes."""
import json,sys,copy
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'project'))
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
from crop_refiner import CropRefiner
from metrics import working_metrics,coco_metrics
from PIL import Image
if __name__=='__main__':
    model=CropRefiner(BASE/'refiner-trusted/crop-refiner.pt')
    rows=json.loads((BASE/'final/after-val-records.json').read_text());cache=[]
    for row in rows:
        boxes=[(i,b) for i,b in enumerate(row['boxes']) if b['class']=='apple' and b['confidence']>=.03 and min(b['xyxy'][2]-b['xyxy'][0],b['xyxy'][3]-b['xyxy'][1])>=8]
        if not boxes:continue
        photo=Image.open(BASE/'evaluation-data/images/val'/row['image']).convert('RGB')
        probs=model.probabilities(photo,[b for i,b in boxes]);cache.extend({'image':row['image'],'index':i,'probabilities':p} for (i,b),p in zip(boxes,probs))
    out=BASE/'round3/apple-filter';out.mkdir(exist_ok=True)
    (out/'probabilities.json').write_text(json.dumps(cache,indent=2));results=[]
    for reject in [.8,.9,.95,.98]:
        dropped={(r['image'],r['index']) for r in cache if sum(r['probabilities'][4:])>=reject and sum(r['probabilities'][4:])-max(r['probabilities'][:4])>=.15}
        filtered=[{**r,'boxes':[b for i,b in enumerate(r['boxes']) if (r['image'],i) not in dropped]} for r in rows]
        best=max([working_metrics(filtered,t/100) for t in range(20,81,5)],key=lambda r:(r['macro_f1'],-r['count_mae']))
        result={'reject':reject,'dropped_val_boxes':len(dropped),'val':{**coco_metrics(filtered),**best}};results.append(result)
        print(reject,best['macro_f1'],best['count_mae'],best['confidence'],len(dropped),flush=True)
    (out/'report.json').write_text(json.dumps({'source':'Known development validation only, V2 detector. No independent test used.','results':results},indent=2))
