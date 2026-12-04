"""Sample multiple views per training category from the pinned Fruits-360 dataset."""
import argparse
import csv
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
import requests
from PIL import Image

COMMIT = "bed1c24ee70de1569272de3882fbde88211c08b5"
REPO = "fruits-360/fruits-360-100x100"
NAMES = ["Apple Braeburn 1", "Apple Crimson Snow 1", "Apple Golden 1", "Apple Granny Smith 1",
         "Apple Pink Lady 1", "Apple Red Delicious 1", "Apple Red Yellow 1", "Banana 1",
         "Banana Lady Finger 1", "Banana Red 1", "Pear Abate 1", "Pear Forelle 1", "Pear Kaiser 1",
         "Pear Monster 1", "Pear Red 1", "Pear Stone 1", "Pear Williams 1",
         "Orange 1", "Orange 2", "Orange 3", "orange 4", "Orange 5"]
IDS = {"apple": 0, "banana": 1, "pear": 2, "orange": 3}


def prepare(dest, manifest):
    def category(name):
        api = f"https://api.github.com/repos/{REPO}/contents/Training/{quote(name)}?ref={COMMIT}"
        listing = requests.get(api, timeout=50)
        listing.raise_for_status()
        files = sorted(x["name"] for x in listing.json() if x["name"].endswith(".jpg"))
        rows = []
        for i in np.linspace(0, len(files)-1, 5, dtype=int):
            filename = files[i]
            url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/Training/{quote(name)}/{quote(filename)}"
            r = requests.get(url, timeout=40)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            rgb = np.asarray(img)
            mask = (rgb.min(axis=2) < 225).astype(np.uint8)
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
            x, y, w, h, area = max(stats[1:], key=lambda b:b[-1])
            if area < 150:
                continue
            key = "f360-" + name.lower().replace(" ","-") + "-" + filename[:-4]
            img.save(dest/"images/train"/(key+".jpg"),quality=96)
            label = IDS[name.lower().split()[0]]
            (dest/"labels/train"/(key+".txt")).write_text(
                f"{label} {(x+w/2)/img.width:.6f} {(y+h/2)/img.height:.6f} {w/img.width:.6f} {h/img.height:.6f}\n")
            rows.append([key,name,url])
        return rows
    with manifest.open("w",encoding="utf-8",newline="") as file, ThreadPoolExecutor(4) as pool:
        writer=csv.writer(file)
        writer.writerow(["id","category","url"])
        for rows in pool.map(category,NAMES):
            writer.writerows(rows)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("manifest",type=Path)
    prepare(**vars(p.parse_args()))
