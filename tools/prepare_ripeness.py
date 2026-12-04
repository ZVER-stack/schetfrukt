"""Convert Mendeley v1 banana boxes to the project's banana class."""
import argparse
import csv
import io
import random
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image, ImageOps

def prepare(archive, dest, manifest):
    rng=random.Random(741)
    seen=[]
    records=[]
    with zipfile.ZipFile(archive) as source:
        for split,limit in (("test",100),("val",9),("train",65)):
            paths=sorted(n for n in source.namelist() if f"/images/{split}/" in n and n.endswith(".jpg"))
            rng.shuffle(paths)
            totals=Counter()
            for item in ("images","labels"):
                (dest/item/split).mkdir(exist_ok=True,parents=True)
            for path in paths:
                key=PurePosixPath(path).stem
                stage=key.split("_")[0]
                if totals[stage]>=limit:
                    continue
                target="bn-"+key
                label=source.read(path.replace("/images/","/labels/")[:-4]+".txt").decode("utf-8-sig").strip()
                lines=[]
                for box in label.splitlines():
                    cls,*xywh=box.split()
                    if len(xywh)!=4 or not all(0<=float(n)<=1 for n in xywh):
                        lines.clear()
                        break
                    x,y,w,h=map(float,xywh)
                    left,right=max(0,x-w/2),min(1,x+w/2)
                    top,bottom=max(0,y-h/2),min(1,y+h/2)
                    lines.append(f"1 {(left+right)/2:.8f} {(top+bottom)/2:.8f} {right-left:.8f} {bottom-top:.8f}")
                if not lines:
                    continue
                image=ImageOps.exif_transpose(Image.open(io.BytesIO(source.read(path)))).convert("RGB")
                image.thumbnail((896,896))
                thumb=np.asarray(image.resize((24,24)),dtype=np.int16)
                if any(np.abs(thumb-other).mean()<6.8 or np.abs(thumb[:,::-1]-other).mean()<6.8 for other in seen):
                    continue
                seen.append(thumb)
                image.save(dest/"images"/split/(target+".jpg"),quality=93)
                (dest/"labels"/split/(target+".txt")).write_text("\n".join(lines)+"\n")
                totals[stage]+=1
                records.append([path,split,stage,len(lines),target])
            print(split,totals,flush=True)
    with manifest.open("w",encoding="utf-8",newline="") as file:
        w=csv.writer(file)
        w.writerow(["source","split","stage","boxes","target"])
        w.writerows(records)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("archive","dest","manifest"):
        p.add_argument(name,type=Path)
    prepare(**vars(p.parse_args()))
