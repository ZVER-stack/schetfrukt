import argparse,csv,io,json,random,zipfile,shutil
from collections import defaultdict
from pathlib import Path,PurePosixPath
import numpy as np
from PIL import Image

def yolo_rows(z):
    files=set(z.namelist())
    for f in sorted(files):
        if not f.lower().endswith(".jpg"): continue
        label=f.replace("images/","labels/")[:-4]+".txt"
        if label not in files: continue
        boxes=[]
        for row in z.read(label).decode("utf-8-sig").splitlines():
            if not row.strip(): continue
            c,x,y,w,h=map(float,row.split())
            if c==0 and w>0 and h>0: boxes.append(((x-w/2)*640,(y-h/2)*640,w*640,h*640))
        if boxes:
            yield f,boxes

def orange_rows(z):
    for f in sorted(z.namelist()):
        if not f.endswith("annotations.json") or not any(g in f for g in ("AC_CLIP_AFT_CLO","AS_CLIP_AFT_SUN")):continue
        j=json.loads(z.read(f))
        anns=defaultdict(list)
        for ann in j["annotations"]:
            if ann["category_id"]==0 and not ann.get("iscrowd"):
                anns[ann["image_id"]].append(ann["bbox"])
        for im in j["images"]:
            if anns[im["id"]]:
                yield im["file_name"],anns[im["id"]]

def green_score(im,b):
    x,y,w,h=b
    if min(w,h)<24:return 0
    q=np.asarray(im.crop((x+.28*w,y+.28*h,x+.72*w,y+.72*h)).resize((12,12))).astype(float)
    r,g,b=q[:,:,0],q[:,:,1],q[:,:,2]
    return np.mean((g>1.10*r)&(g>1.35*b)&(g>40))

def prepare(src,root,manifest):
    rng=random.Random(4864)
    for split in ("train","val","test"):
        for folder in ("images","labels"):
            (root/folder/split).mkdir(exist_ok=True,parents=True)
    records=[]
    for cls,name in [(0,"applebbch76"),(2,"pfruitlet640"),(3,"orchard-oranges")]:
        with zipfile.ZipFile(src/(name+".zip")) as z:
            names={PurePosixPath(f).name:f for f in z.namelist() if f.lower().endswith(".jpg")}
            entries=list(orange_rows(z) if cls==3 else yolo_rows(z))
            rng.shuffle(entries)
            used=set()
            samples=[]
            for f,boxes in entries:
                key=PurePosixPath(f).stem
                parent=key.rsplit("_",1)[0]
                if parent in used or PurePosixPath(f).name not in names:continue
                raw=z.read(names[PurePosixPath(f).name])
                im=Image.open(io.BytesIO(raw)).convert("RGB")
                W,H=im.size
                if cls!=3 and (W,H)!=(640,640):
                    boxes=[(x*W/640,y*H/640,w*W/640,h*H/640) for x,y,w,h in boxes]
                eligible=[b for b in boxes if min(b[2:])>=18 and (cls!=3 or green_score(im,b)>.6)]
                if not eligible:continue
                x,y,w,h=max(eligible,key=lambda v:v[2]*v[3])
                size=round(min(W,H,max(115,rng.uniform(2.2,3.8)*max(w,h))))
                left=max(0,min(W-size,int(x+w/2-size/2)))
                top=max(0,min(H-size,int(y+h/2-size/2)))
                labels=[]
                for x,y,w,h in boxes:
                    x1=max(0,x-left); x2=min(size,x+w-left); y1=max(0,y-top); y2=min(size,y+h-top)
                    if min(x2-x1,y2-y1)<4 or (x2-x1)*(y2-y1)<.25*w*h:continue
                    labels.append(f"{cls} {(x1+x2)/2/size:.7f} {(y1+y2)/2/size:.7f} {(x2-x1)/size:.7f} {(y2-y1)/size:.7f}")
                if not labels:continue
                samples.append((key,parent,im.crop((left,top,left+size,top+size)),labels,f,left,top,size))
                used.add(parent)
                if len(samples)==74:break
            n=len(samples)
            if n<12:raise ValueError(f"{name}: only {n} usable source frames")
            nv=max(2,min(10,n//6)); nt=max(2,min(12,n//6))
            for idx,(key,parent,img,labels,f,x,y,size) in enumerate(samples):
                split="val" if idx<nv else "test" if idx<nv+nt else "train"
                stem=f"young-{cls}-{key}"
                img.save(root/"images"/split/(stem+".jpg"),quality=94)
                (root/"labels"/split/(stem+".txt")).write_text("\n".join(labels)+"\n")
                records.append([stem,name,split,f,parent,x,y,size,len(labels)])
            print(name,n,nv,nt,flush=True)
    with manifest.open("w",encoding="utf-8",newline="") as out:
        w=csv.writer(out);w.writerow(["id","dataset","split","source","parent","left","top","size","boxes"]);w.writerows(records)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("src","root","manifest"):p.add_argument(arg,type=Path)
    prepare(**vars(p.parse_args()))

