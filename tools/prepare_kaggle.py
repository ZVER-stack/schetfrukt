"""Convert the official Kaggle archive to the four-class project layout."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

import numpy as np
from PIL import Image


IDS = {"apple": 0, "banana": 1, "orange": 3}


def labels_for(root, width, height):
    rows = []
    names = []
    for obj in root.findall("object"):
        name = obj.findtext("name").strip().lower()
        coords = [float(obj.findtext(f"bndbox/{field}")) for field in ("xmin", "ymin", "xmax", "ymax")]
        x1, y1, x2, y2 = coords
        x1, y1 = max(0, x1 - 1), max(0, y1 - 1)
        x2, y2 = min(x2, width), min(y2, height)
        if not (x1 < x2 and y1 < y2):
            raise ValueError(f"Invalid source box {coords} in {root.findtext('filename')}")
        values = [(x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height]
        rows.append(f"{IDS[name]} " + " ".join(f"{n:.8f}" for n in values))
        names.append(name)
    return rows, names


def thumbnail(image):
    small = image.resize((24, 24), Image.Resampling.LANCZOS)
    return np.asarray(small, dtype=np.float32)


def similar(first, second):
    for sample in (second, second[:, ::-1]):
        difference = first - sample
        if np.mean(np.abs(difference)) <= 6.5 and np.mean(difference * difference) <= 165:
            return True
    return False


def convert(archive_path, destination, manifest, excluded):
    fingerprints, kept, omitted = [], [], []
    totals = {"train": Counter(), "val": Counter()}
    reviewed = {}
    if excluded:
        reviewed = json.loads(excluded.read_text(encoding="utf-8-sig"))
    for split in totals:
        for folder in ("images", "labels"):
            (destination / folder / split).mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as source:
        # If both splits contain a duplicate, keep the held-out copy.
        files = sorted(PurePosixPath(s) for s in source.namelist() if s.endswith(".xml"))
        for annotation in files:
            image_path = annotation.with_suffix(".jpg")
            split = {"train": "train", "test": "val"}[annotation.parent.name]
            name = "kg-" + image_path.stem
            if image_path.stem in reviewed:
                omitted.append({"image": str(image_path), "reason": reviewed[image_path.stem]})
                continue
            data = source.read(str(image_path))
            root = ElementTree.fromstring(source.read(str(annotation)))
            with Image.open(io.BytesIO(data)) as original:
                image = original.convert("RGB")
            fingerprint = thumbnail(image)
            duplicate = next((path for path, other in fingerprints if similar(fingerprint, other)), None)
            if duplicate:
                omitted.append({"image": str(image_path), "reason": "similar-thumbnail", "kept": duplicate})
                continue
            rows, names = labels_for(root, image.width, image.height)
            fingerprints.append((str(image_path), fingerprint))
            image.save(destination / "images" / split / (name + ".jpg"), quality=95)
            (destination / "labels" / split / (name + ".txt")).write_text("\n".join(rows)+"\n", encoding="utf-8")
            totals[split].update(names)
            kept.append({"image": str(image_path), "split": split, "target": name, "source_sha256": hashlib.sha256(data).hexdigest()})
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image", "split", "target", "source_sha256"])
        writer.writeheader()
        writer.writerows(kept)
    report = {"images": dict(Counter(row["split"] for row in kept)), "objects": totals, "omitted": omitted}
    manifest.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--exclude", type=Path)
    args = parser.parse_args()
    convert(args.archive, args.destination, args.manifest, args.exclude)
