"""Reproduce the optional eight-class crop head using a training-only crop archive."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from crop_refiner import create_model,transform,REFINER_CLASSES
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--threads',type=int,default=2);p.add_argument('--dry-run',action='store_true')
    p.add_argument('--initial',type=Path);p.add_argument('--lr',type=float,default=.002);p.add_argument('--label-smoothing',type=float,default=.05)
    p.add_argument('--cache',type=Path,default=Path(__file__).resolve().parents[1]/'.runtime/torch-hub');a=p.parse_args()
    manifest=json.loads((a.data/'manifest.json').read_text());assert manifest['classes']==list(REFINER_CLASSES)
    rows=manifest['records'];assert rows and all((a.data/r['image']).is_file() for r in rows)
    print(len(rows),'training crops; no independent validation in this crop archive',flush=True)
    if a.dry_run:raise SystemExit(0)
    assert not a.output.exists(),'Use a new output directory.'
    import torch
    from PIL import Image
    from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(20261205)
    torch.hub.set_dir(str(a.cache))
    if a.initial:
        from crop_refiner import CropRefiner
        model=CropRefiner(a.initial).model;pretrained=None
    else:
        pretrained=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).eval()
        model=create_model();model.features.load_state_dict(pretrained.features.state_dict());model.eval()
    for parameter in model.features.parameters():parameter.requires_grad=False
    features=[]
    with torch.inference_mode():
        for start in range(0,len(rows),32):
            inputs=torch.stack([transform(Image.open(a.data/r['image']).convert('RGB')) for r in rows[start:start+32]])
            features.append(model.avgpool(model.features(inputs)).flatten(1))
    X=torch.cat(features);y=torch.tensor([r['class_id'] for r in rows]);del features,pretrained
    rng=torch.Generator().manual_seed(20261205);train=torch.randperm(len(y),generator=rng)
    counts=torch.bincount(y,minlength=8).float();weights=(counts.sum()/counts.clamp_min(1)).sqrt();weights/=weights.mean()
    optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=a.lr,weight_decay=.03)
    sample=torch.tensor([r.get('weight',1.) for r in rows])
    if a.initial:torch.manual_seed(20261205)
    model.classifier.train();journal=[]
    for epoch in range(a.epochs):
        order=train[torch.randperm(len(train),generator=rng)];total=0.
        for start in range(0,len(order),128):
            index=order[start:start+128]
            if a.initial:
                per_item=torch.nn.functional.cross_entropy(model.classifier(X[index]),y[index],weight=weights,label_smoothing=a.label_smoothing,reduction='none')
                loss=(per_item*sample[index]).sum()/sample[index].sum()
            else:loss=torch.nn.functional.cross_entropy(model.classifier(X[index]),y[index],weight=weights,label_smoothing=a.label_smoothing)
            optimizer.zero_grad();loss.backward();optimizer.step();total+=loss.item()*len(index)
        journal.append({'epoch':epoch+1,'train_loss':total/len(y)})
        if (epoch+1)%20==0:print(journal[-1],flush=True)
    model.eval();a.output.mkdir(parents=True)
    torch.save({'classes':list(REFINER_CLASSES),'state_dict':model.state_dict(),'input_size':224,'source_weights':'MobileNet_V3_Small_Weights.IMAGENET1K_V1'},a.output/'crop-refiner.pt')
    (a.output/'training.json').write_text(json.dumps({'classes':{REFINER_CLASSES[i]:int(n) for i,n in enumerate(counts)},'epochs':journal,
          'initial':str(a.initial) if a.initial else None,'lr':a.lr,'label_smoothing':a.label_smoothing,'frozen_backbone':True,
          'validation':'Training loss only. Select the complete detector+filter on a separate whole-photo validation set. Numeric retraining may differ across platforms; use published checkpoint hashes for exact inference reproduction.'},indent=2))
