import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huan luyen mo hinh YOLO11s-seg phan doan lan duong.")
    parser.add_argument("--data", type=Path, default=ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--weights", type=str, default="yolo11s-seg.pt")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--name", type=str, default="lane_seg")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"Khong tim thay file cau hinh dataset: {args.data}")

    model = YOLO(args.weights)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=2,
        optimizer="Adam",
        lr0=0.0004,
        lrf=0.2,
        cos_lr=True,
        cls=1.5,
        scale=0.08,
        translate=0.03,
        erasing=0.0,
        hsv_h=0.01,
        hsv_s=0.2,
        hsv_v=0.15,
        fliplr=0.0,
        mosaic=0.0,
        freeze=10,
        patience=8,
        project=str(ROOT / "runs" / "segment"),
        name=args.name,
    )


if __name__ == "__main__":
    main()
