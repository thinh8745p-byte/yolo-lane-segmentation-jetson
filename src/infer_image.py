import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from lane_postprocess import lam_lien_vach_giua

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chay phan doan lan duong va noi vach giua tren anh.")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt")
    parser.add_argument("--source", type=Path, default=ROOT / "demo" / "sample_images")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "images")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--show", action="store_true", help="Mo cua so xem tung anh.")
    return parser.parse_args()


def ve_ket_qua(ket_qua):
    anh = ket_qua.plot(boxes=False, labels=False)
    anh, vach = lam_lien_vach_giua(anh, ket_qua)
    if ket_qua.boxes is None or ket_qua.masks is None:
        return anh

    cao, rong = anh.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    for i, cls_id in enumerate(ket_qua.boxes.cls.tolist()):
        if i >= len(ket_qua.masks.xy):
            continue
        pts = ket_qua.masks.xy[i]
        if len(pts) == 0:
            continue
        ten = ket_qua.names[int(cls_id)]
        if ten == "vachgiua":
            continue
        chu = f"{ten} {float(ket_qua.boxes.conf[i]):.2f}"
        (tw, th), _ = cv2.getTextSize(chu, font, 0.5, 1)
        x = min(max(4, int(pts[:, 0].mean()) - tw // 2), rong - tw - 4)
        y = min(max(th + 4, int(pts[:, 1].mean())), cao - 4)
        cv2.rectangle(anh, (x - 2, y - th - 3), (x + tw + 2, y + 3), (0, 0, 0), -1)
        cv2.putText(anh, chu, (x, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    for cx, cy, diem in vach:
        chu = f"vachgiua {diem:.2f}"
        (tw, th), _ = cv2.getTextSize(chu, font, 0.5, 1)
        x = min(max(4, cx - tw // 2), rong - tw - 4)
        y = min(max(th + 4, cy), cao - 4)
        cv2.rectangle(anh, (x - 2, y - th - 3), (x + tw + 2, y + 3), (0, 0, 0), -1)
        cv2.putText(anh, chu, (x, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return anh


def collect_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Khong tim thay nguon anh: {source}")


def main() -> None:
    args = parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Khong tim thay file trong so: {args.weights}")

    images = collect_images(args.source)
    if not images:
        raise FileNotFoundError(f"Khong co anh hop le trong: {args.source}")

    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    predict_kw = {"conf": args.conf, "iou": args.iou, "imgsz": args.imgsz, "verbose": False}
    if args.device:
        predict_kw["device"] = args.device

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Bo qua anh loi: {img_path.name}")
            continue

        result = model.predict(frame, **predict_kw)[0]
        ve = ve_ket_qua(result)
        out_path = args.output / img_path.name
        cv2.imwrite(str(out_path), ve)

        so_lop = len(result.boxes) if result.boxes is not None else 0
        print(f"{img_path.name}: {so_lop} vung -> {out_path}")

        if args.show:
            hien = ve
            if hien.shape[1] > 1280:
                ty_le = 1280 / hien.shape[1]
                hien = cv2.resize(hien, (1280, int(hien.shape[0] * ty_le)))
            cv2.imshow("YOLO Segment (Q de thoat)", hien)
            if cv2.waitKey(0) & 0xFF == ord("q"):
                break

    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
