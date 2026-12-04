"""Prepare the four fruit classes from Open Images bbox and metadata CSV files."""
import argparse
import csv
import io
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from PIL import Image

CLASSES = {"/m/014j1m": 0, "/m/09qck": 1, "/m/061_f": 2, "/m/0cyhj_": 3}


def prepare(source, dest, manifest):
    records = []
    for subset, split, limit in [("test", "train", [45, 70, 180, 45]), ("validation", "val", [10, 15, 40, 10])]:
        grouped = defaultdict(list)
        excluded = set()
        bbox = "test-bbox.csv" if subset == "test" else "validation-annotations-bbox.csv"
        with (source / bbox).open(encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                if row["LabelName"] not in CLASSES:
                    continue
                key = row["ImageID"]
                if row["IsGroupOf"] == "1" or row["IsDepiction"] == "1":
                    excluded.add(key)
                x, r, y, b = [float(row[k]) for k in ("XMin","XMax","YMin","YMax")]
                grouped[key].append((CLASSES[row["LabelName"]], (x+r)/2, (y+b)/2, r-x, b-y))
        with (source / ("test-meta.csv" if subset == "test" else "val-meta.csv")).open(encoding="utf-8-sig") as f:
            meta = {r["ImageID"]:r for r in csv.DictReader(f) if r["ImageID"] in grouped}
        ids = sorted(set(meta)-excluded)
        random.Random(253).shuffle(ids)
        chosen = []
        for cls, target in enumerate(limit):
            selected = [k for k in ids if any(b[0]==cls for b in grouped[k])][:target]
            chosen.extend(selected)

        def fetch(key):
            row = meta[key]
            if not row["License"].startswith("https://creativecommons.org/"):
                return
            url = f"https://open-images-dataset.s3.amazonaws.com/{subset}/{key}.jpg"
            for attempt in range(3):
                try:
                    resp = requests.get(url, timeout=16)
                    resp.raise_for_status()
                    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    img.thumbnail((960,960))
                    img.save(dest / "images" / split / f"oi-{key}.jpg", quality=90)
                    (dest / "labels" / split / f"oi-{key}.txt").write_text("".join("%d %.8f %.8f %.8f %.8f\n"%b for b in grouped[key]))
                    return [key,split,row["Author"],row["OriginalLandingURL"],row["License"]]
                except (requests.RequestException,OSError) as exc:
                    if attempt==2:
                        print(key,str(exc)[:120],flush=True)
        with ThreadPoolExecutor(max_workers=12) as pool:
            records.extend(r for r in pool.map(fetch, dict.fromkeys(chosen)) if r)
        print(subset,len(records),flush=True)
    with manifest.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["image","split","author","source","license"])
        writer.writerows(records)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ("source","dest","manifest"):
        p.add_argument(arg,type=Path)
    prepare(**vars(p.parse_args()))
