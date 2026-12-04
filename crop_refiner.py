"""Local optional crop classifier for target fruits and common lookalikes."""
from pathlib import Path
from PIL import ImageOps

REFINER_CLASSES=('apple','banana','pear','orange','mango','pomegranate','peach','other')

def transform(photo,size=224):
    import torch
    import numpy as np
    photo=ImageOps.pad(photo.convert('RGB'),(size,size),color=(127,127,127))
    tensor=torch.from_numpy(np.asarray(photo).copy()).permute(2,0,1).float()/255
    return (tensor-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]

def create_model():
    import torch
    from torchvision.models import mobilenet_v3_small
    model=mobilenet_v3_small(weights=None)
    model.classifier=torch.nn.Sequential(torch.nn.Linear(576,128),torch.nn.Hardswish(),torch.nn.Dropout(.2),torch.nn.Linear(128,len(REFINER_CLASSES)))
    return model

class CropRefiner:
    def __init__(self,path):
        import torch
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        if tuple(checkpoint['classes'])!=REFINER_CLASSES:raise ValueError('Некорректные классы уточняющей модели.')
        self.model=create_model();self.model.load_state_dict(checkpoint['state_dict']);self.model.eval()

    def probabilities(self,photo,boxes):
        import torch
        inputs=[]
        for box in boxes:
            x1,y1,x2,y2=box['xyxy'];dx=(x2-x1)*.06;dy=(y2-y1)*.06
            crop=photo.crop((max(0,int(x1-dx)),max(0,int(y1-dy)),min(photo.width,int(x2+dx+.5)),min(photo.height,int(y2+dy+.5))))
            inputs.append(transform(crop))
        output=[]
        with torch.inference_mode():
            for start in range(0,len(inputs),32):output.extend(self.model(torch.stack(inputs[start:start+32])).softmax(1).tolist())
        return output

def refine(boxes,probabilities,reject=.8,relabel=.85,margin=.15,fusion=False):
    result=[]
    for box,probs in zip(boxes,probabilities):
        index=max(range(len(probs)),key=lambda i:probs[i]);top=probs[index]
        runner=max(p for i,p in enumerate(probs) if i!=index)
        unknown=sum(probs[4:])
        if unknown>=reject and unknown-max(probs[:4])>=margin:continue
        item=dict(box)
        if index<4 and top>=relabel and top-runner>=margin:item['class']=REFINER_CLASSES[index]
        if fusion and index<4 and top>=.7 and top-runner>=margin:
            item['confidence']=(box['confidence']+top)/2
        result.append(item)
    return result
