import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from lane_postprocess import lam_lien_vach_giua

ROOT = Path(__file__).resolve().parents[1]


class ConfidenceSmoother:
    """Giu do tin cay giam muot giua cac khung hinh lien tiep de tranh nhap nhay."""

    def __init__(self, keep: float = 0.85, max_dist: int = 160):
        self.keep = keep
        self.max_dist_sq = max_dist * max_dist
        self.prev: list[tuple[str, int, int, float]] = []

    def smooth(self, name: str, x: int, y: int, conf: float, used: set[int]) -> float:
        nearest = None
        min_dist = self.max_dist_sq
        for idx, (old_name, ox, oy, _) in enumerate(self.prev):
            if idx in used or old_name != name:
                continue
            dist = (x - ox) ** 2 + (y - oy) ** 2
            if dist < min_dist:
                min_dist = dist
                nearest = idx
        if nearest is None:
            return conf
        used.add(nearest)
        old_conf = self.prev[nearest][3]
        if conf < old_conf:
            return old_conf * self.keep + conf * (1.0 - self.keep)
        return conf


def ve_khung(ket_qua, smoother: ConfidenceSmoother, noi_vach: bool = True):
    anh = ket_qua.plot(boxes=False, labels=False)
    vach = []
    if noi_vach:
        anh, vach = lam_lien_vach_giua(anh, ket_qua)

    if ket_qua.boxes is None or ket_qua.masks is None:
        smoother.prev = []
        return anh

    cao, rong = anh.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    used: set[int] = set()
    cur: list[tuple[str, int, int, float]] = []

    for i, cls_id in enumerate(ket_qua.boxes.cls.tolist()):
        if i >= len(ket_qua.masks.xy):
            continue
        pts = ket_qua.masks.xy[i]
        if len(pts) == 0:
            continue
        ten = ket_qua.names[int(cls_id)]
        if noi_vach and ten == "vachgiua":
            continue
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        diem = smoother.smooth(ten, cx, cy, float(ket_qua.boxes.conf[i]), used)
        cur.append((ten, cx, cy, diem))
        chu = f"{ten} {diem:.2f}"
        (tw, th), _ = cv2.getTextSize(chu, font, 0.5, 1)
        x = min(max(4, cx - tw // 2), rong - tw - 4)
        y = min(max(th + 4, cy), cao - 4)
        cv2.rectangle(anh, (x - 2, y - th - 3), (x + tw + 2, y + 3), (0, 0, 0), -1)
        cv2.putText(anh, chu, (x, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    for cx, cy, diem0 in vach:
        diem = smoother.smooth("vachgiua", cx, cy, diem0, used)
        cur.append(("vachgiua", cx, cy, diem))
        chu = f"vachgiua {diem:.2f}"
        (tw, th), _ = cv2.getTextSize(chu, font, 0.5, 1)
        x = min(max(4, cx - tw // 2), rong - tw - 4)
        y = min(max(th + 4, cy), cao - 4)
        cv2.rectangle(anh, (x - 2, y - th - 3), (x + tw + 2, y + 3), (0, 0, 0), -1)
        cv2.putText(anh, chu, (x, y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    smoother.prev = cur
    return anh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chay phan doan lan duong tren video va xuat file ket qua.")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "best.pt")
    parser.add_argument("--source", type=Path, default=ROOT / "demo" / "sample_video.mp4")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "segment_result.mp4")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--no-merge-lane", action="store_true", help="Tat hau xu ly noi vach giua.")
    parser.add_argument("--show", action="store_true", help="Hien cua so xem truc tiep.")
    return parser.parse_args()


def open_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if writer.isOpened():
            return writer
    raise RuntimeError(f"Khong khoi tao duoc VideoWriter cho: {path}")


def main() -> None:
    args = parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Khong tim thay file trong so: {args.weights}")
    if not args.source.is_file():
        raise FileNotFoundError(f"Khong tim thay video: {args.source}")

    model = YOLO(str(args.weights))
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = open_writer(args.output, fps, width, height)

    predict_kw = {"conf": args.conf, "iou": args.iou, "imgsz": args.imgsz, "verbose": False}
    if args.device:
        predict_kw["device"] = args.device

    smoother = ConfidenceSmoother(keep=0.85)
    frames = 0
    t0 = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t_frame = time.perf_counter()
            ket_qua = model.predict(frame, **predict_kw)[0]
            ve = ve_khung(ket_qua, smoother, noi_vach=not args.no_merge_lane)
            inst_fps = 1.0 / max(1e-6, time.perf_counter() - t_frame)

            cv2.putText(
                ve,
                f"FPS: {inst_fps:.1f}",
                (16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            writer.write(ve)
            frames += 1

            if args.show:
                cv2.imshow("YOLO Segment Video (Q de thoat)", ve)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = max(1e-6, time.perf_counter() - t0)
    print(f"Da xu ly {frames} khung hinh ({frames / elapsed:.1f} FPS) -> {args.output}")


if __name__ == "__main__":
    main()
