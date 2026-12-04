"""Build training-only multi-fruit scenes from the attributed Fruits-360 crops."""
import argparse
import random
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

def build(root):
    rng=random.Random(938)
    noise=np.random.default_rng(938)
    inputs=sorted((root/"images/train").glob("f360-*.jpg"))
    if not inputs:
        raise ValueError("Prepare Fruits-360 first")
    for idx in range(72):
        color=np.array(rng.choice([(192,167,140),(109,104,96),(207,212,214),(120,142,119),(231,223,203)]))
        texture=noise.normal(0,7,(416,416,1))
        canvas=Image.fromarray(np.uint8(np.clip(color+texture,0,255)))
        labels=[]
        for cx,cy in rng.sample([(115,110),(275,110),(115,275),(275,275)],rng.randint(2,4)):
            path=rng.choice(inputs)
            src=np.asarray(Image.open(path).convert("RGB"))
            mask=np.uint8(src.min(2)<235)*255
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            hull=max(contours,key=cv2.contourArea)
            alpha=np.zeros_like(mask)
            cv2.drawContours(alpha,[hull],-1,255,-1)
            label=int((root/"labels/train"/(path.stem+".txt")).read_text().split()[0])
            if label==1 and idx%3!=0:
                hsv=cv2.cvtColor(src,cv2.COLOR_RGB2HSV)
                hsv[:,:,0]=rng.randint(34,41) if idx%3==1 else rng.randint(8,15)
                if idx%3==2:
                    hsv[:,:,2]=(hsv[:,:,2].astype(float)*rng.uniform(.19,.42)).astype(np.uint8)
                src=cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
            pic=Image.fromarray(src)
            pic.putalpha(Image.fromarray(alpha))
            angle=rng.randint(-130,130)
            pic=pic.rotate(angle,Image.Resampling.BICUBIC,expand=True)
            pic=pic.crop(pic.getchannel("A").getbbox())
            size=rng.randint(115,186)
            factor=size/max(pic.size)
            pic=pic.resize(tuple(max(1,round(n*factor)) for n in pic.size),Image.Resampling.LANCZOS)
            x=int(cx-pic.width/2+rng.randint(-12,12))
            y=int(cy-pic.height/2+rng.randint(-12,12))
            canvas.paste(pic,(x,y),pic)
            labels.append(f"{label} {(x+pic.width/2)/416:.7f} {(y+pic.height/2)/416:.7f} {pic.width/416:.7f} {pic.height/416:.7f}")
        key=f"mix-{idx:03}"
        canvas.save(root/"images/train"/(key+".jpg"),quality=93)
        (root/"labels/train"/(key+".txt")).write_text("\n".join(labels)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    build(p.parse_args().root)

