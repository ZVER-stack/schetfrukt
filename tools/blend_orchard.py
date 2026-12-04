import argparse,random,shutil
from collections import defaultdict
from pathlib import Path

def blend(base,orchard,dest):
    rng=random.Random(434)
    for split in ("train","val","test"):
        for folder in ("images","labels"):
            (dest/folder/split).mkdir(exist_ok=True,parents=True)
        for src in (base,orchard):
            files=sorted((src/"images"/split).glob("*.jpg"))
            if split=="train" and src==base:
                groups=defaultdict(list)
                for f in files: groups[f.stem.split("-")[0]].append(f)
                files=[]
                for prefix,n in (("kg",95),("oi",78),("bn",60),("f360",40),("mix",16)):
                    files.extend(rng.sample(groups[prefix],n))
            for f in files:
                shutil.copyfile(f,dest/"images"/split/f.name)
                shutil.copyfile(src/"labels"/split/(f.stem+".txt"),dest/"labels"/split/(f.stem+".txt"))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("base","orchard","dest"): p.add_argument(arg,type=Path)
    blend(**vars(p.parse_args()))
