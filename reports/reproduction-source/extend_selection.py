"""Additional validation-only candidates. Independent test stays unopened."""
import copy, json, shutil, time
from pathlib import Path
from dataclasses import replace
from select_pipeline import BASE,OUT,evaluate,Settings,sha256,write_json,torch
from ultralytics import YOLO

if __name__=='__main__':
    while not (OUT/'selection.json').exists():time.sleep(10)
    previous=json.loads((OUT/'selection.json').read_text())
    reports=previous['candidates']
    baseline=BASE.parent/'selected-model.pt'
    hard=BASE/'run-hard/fit/weights/last.pt'
    base_model,hard_model=YOLO(str(baseline)),YOLO(str(hard))
    first,second=base_model.model.state_dict(),hard_model.model.state_dict()
    for alpha in [.25,.5,.75]:
        path=OUT/f'blend-{alpha}.pt'
        if not path.exists():
            model=copy.deepcopy(hard_model)
            mixed={key:first[key].float().lerp(second[key].float(),alpha) if torch.is_floating_point(second[key]) else second[key] for key in second}
            model.model.load_state_dict(mixed,strict=True);model.save(str(path));del model
        reports.append(evaluate(f'blend-{alpha}',path,Settings(image_size=640)))
    # Check rejection of non-target fruit separately from class relabeling.
    plain=sorted([r for r in reports if not r['settings']['refiner'] and not r['settings']['tile_size']],key=lambda r:(r['val']['macro_f1'],-r['val']['count_mae']),reverse=True)[:2]
    for candidate in plain:
        folder=OUT/(candidate['name']+'-reject');folder.mkdir(exist_ok=True)
        shutil.copy2(candidate['path'],folder/'fruit.pt')
        shutil.copy2(BASE/'refiner-trusted/crop-refiner.pt',folder/'crop-refiner.pt')
        reports.append(evaluate(candidate['name']+'-reject',folder/'fruit.pt',Settings(image_size=candidate['settings']['image_size'],refiner=True,
             refiner_sha256=sha256(folder/'crop-refiner.pt'),refiner_relabel=1.0)))
    selected=max(reports,key=lambda r:(r['val']['macro_f1'],-r['val']['count_mae']))
    write_json(OUT/'final-selection.json',{'selection_source':'Reviewed validation only. Test was not used for candidate or threshold selection.',
              'candidates':reports,'selected':selected})
    print('FINAL_FROZEN',selected['name'],selected['val']['macro_f1'],flush=True)
