"""Fine-tune a local four-class detector using only public training images."""
import argparse
import os
from pathlib import Path
import yaml

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("seed", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--size", type=int, default=416)
    p.add_argument("--device", default="cpu")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--warmup", type=float, default=3.0)
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(args.run / "settings"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("MPLCONFIGDIR", str(args.run / "mpl"))
    from ultralytics import YOLO
    import torch
    torch.set_num_threads(5)
    yaml_file = args.run / "public.yaml"
    yaml_file.write_text(yaml.safe_dump(dict(path=args.data.resolve().as_posix(), train="images/train",
        val="images/val", names=["apple","banana","pear","orange"])), encoding="utf-8")
    YOLO(str(args.seed.resolve())).train(data=str(yaml_file), project=str(args.run.resolve()), name="fit",
        imgsz=args.size, epochs=args.epochs, batch=8, workers=0, device=args.device, seed=42,
        amp=False, plots=False, freeze=9, optimizer="AdamW", lr0=args.lr, cos_lr=True,
        patience=7, warmup_epochs=args.warmup, mosaic=0.65, close_mosaic=3, hsv_h=0.026, hsv_s=0.65, hsv_v=0.48,
        degrees=15, scale=0.4, verbose=False)
