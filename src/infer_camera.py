import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

from infer_video import ConfidenceSmoother, ve_khung

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chay phan doan lan duong truc tiep tu camera.")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt")
    parser.add_argument("--camera", type=int, default=0, help="Chi so camera (0 hoac 1).")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Khong tim thay file trong so: {args.weights}")

    model = YOLO(str(args.weights))
    if sys.platform == "win32":
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(args.camera)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 848)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc camera {args.camera}")

    predict_kw = {"conf": args.conf, "iou": args.iou, "imgsz": args.imgsz, "verbose": False}
    if args.device:
        predict_kw["device"] = args.device

    smoother = ConfidenceSmoother(keep=0.85)
    print("Nhan Q de thoat.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ket_qua = model.predict(frame, **predict_kw)[0]
            ve = ve_khung(ket_qua, smoother, noi_vach=True)
            if ve.shape[1] > 1280:
                ty_le = 1280 / ve.shape[1]
                ve = cv2.resize(ve, (1280, int(ve.shape[0] * ty_le)))
            cv2.imshow("YOLO Segment Camera", ve)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
