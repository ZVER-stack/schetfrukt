"""Recalculate a fixed reviewed validation view from stored low-score detections."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate_robust import summarize, reviewed_view
from metrics import working_metrics
from pipeline import write_json

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('review',type=Path)
    a=p.parse_args()
    records=json.loads((a.folder/'val-records.json').read_text(encoding='utf-8'))
    reviewed=reviewed_view(records,json.loads(a.review.read_text(encoding='utf-8')))
    scores=[working_metrics(reviewed,t/100) for t in range(10,81,5)]
    chosen=max(scores,key=lambda r:(r['macro_f1'],-r['count_mae'],r['confidence']))
    report=json.loads((a.folder/'report.json').read_text(encoding='utf-8'))
    report['threshold_source']='reviewed-public-val'
    report['val']=summarize(records,chosen['confidence'])
    report['reviewed_val']=summarize(reviewed,chosen['confidence'])
    negatives=[r for r in reviewed if not r['truth']]
    threshold=chosen['confidence']
    report['negative_diagnostics']={'images':len(negatives),
        'frames_with_false_positives':sum(any(b['confidence']>=threshold for b in r['boxes']) for r in negatives),
        'false_positive_boxes':sum(sum(b['confidence']>=threshold for b in r['boxes']) for r in negatives)}
    crowded=[r for r in reviewed if len(r['truth'])>=3]
    if crowded:report['multi_object_diagnostic']=summarize(crowded,threshold)
    write_json(a.folder/'report.json',report)
    write_json(a.folder/'threshold-sweep.json',scores)
    print(json.dumps({k:v for k,v in report['reviewed_val'].items() if k not in ['classes','unripe','ripe','overripe']},indent=2))
