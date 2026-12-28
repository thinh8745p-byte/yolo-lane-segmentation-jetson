"""Dieu khien xe mo hinh tren Jetson Nano (headless, khong mo cua so).

Chay tren Jetson Nano:
    python3 src/jetson_controller.py

Toi uu cho Jetson Nano (GPU Maxwell):
- Kich thuoc anh suy luan 416px thay vi 800px.
- Khong ve mat na va khong goi imshow.
- Su dung bounding box thay vi polygon masks.xy de giam tai CPU.
- Doc camera tren thread nen, bo qua khung hinh cu tranh tre.
- Gui lenh servo UART dang #1P<xung>T<ms>, khong sleep trong vong lap chinh.
- Uu tien tu nap best.engine (TensorRT) neu da xuat tren chinh Jetson.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import threading
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# Cau hinh phan cung (xem docs/jetson_pinout.md)
CONG_SERVO = "/dev/ttyTHS1"
BAUD = 115200
KENH_SERVO = 1
LED = (18, 23, 24, 25)  # ne vat can, bam lane, bien chi dan, dung (active low)
SANG = 0
TAT = 1
TRA_TIEN, TRA_LUI = 17, 27
PHA_TIEN, PHA_LUI = 22, 4
MOTOR = (TRA_TIEN, TRA_LUI, PHA_TIEN, PHA_LUI)
LCD_ADDR = 0x27
CAMERA = 0

# Goc lai servo: 35..155 do, di thang 95 do (>95 danh phai, <95 danh trai)
GOC_MIN, GOC_MAX = 35, 155
GOC_THANG = 95
BUOC_DO = 6
XUNG_DAU, XUNG_CUOI = 784, 1924
XUNG_6_DO = 57
THOI_GIAN_BUOC = 200

ROOT = Path(__file__).resolve().parents[1]
IMGSZ = 416
CONF = 0.4
LOP_DUNG = {"banlane", "chidan", "dung", "mepduong", "ngatu", "vachgiua", "vatcan"}
CHUA = object()
GPIO = None


def goc_sang_xung(goc: int) -> int:
    goc = max(GOC_MIN, min(GOC_MAX, int(goc)))
    return XUNG_DAU + (goc - GOC_MIN) * XUNG_6_DO // BUOC_DO


def lam_tron_6(goc: float) -> int:
    goc = max(GOC_MIN, min(GOC_MAX, goc))
    return int(round((goc - GOC_MIN) / BUOC_DO) * BUOC_DO + GOC_MIN)


def nap_gpio():
    global GPIO
    try:
        import Jetson.GPIO as gpio
    except ImportError:
        import RPi.GPIO as gpio
    sys.modules["RPi.GPIO"] = gpio
    GPIO = gpio
    return gpio


def mo_serial():
    import serial

    try:
        return serial.Serial(
            port=CONG_SERVO,
            baudrate=BAUD,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            bytesize=serial.EIGHTBITS,
            timeout=1,
        )
    except serial.SerialException as loi:
        raise SystemExit(
            f"Khong mo duoc {CONG_SERVO}: {loi}\n"
            "Tren Jetson: sudo systemctl disable --now nvgetty && sudo chmod 666 /dev/ttyTHS1"
        ) from loi


def gui_xung(ser, xung: int, ms: int = THOI_GIAN_BUOC) -> None:
    lenh = f"#{KENH_SERVO}P{int(xung)}T{int(ms)}\r\n".encode("utf-8")
    ser.write(lenh)
    ser.flush()


def quay_dan(ser, goc_ht: int, goc_moi: float) -> int:
    goc_moi = lam_tron_6(goc_moi)
    if goc_moi == goc_ht:
        return goc_ht
    so_buoc = max(1, abs(goc_moi - goc_ht) // BUOC_DO)
    gui_xung(ser, goc_sang_xung(goc_moi), min(1000, THOI_GIAN_BUOC * so_buoc))
    return goc_moi


def bat_led(chi_so) -> None:
    for i, chan in enumerate(LED):
        GPIO.output(chan, SANG if i == chi_so else TAT)


def tien() -> None:
    GPIO.output(TRA_TIEN, GPIO.HIGH)
    GPIO.output(TRA_LUI, GPIO.LOW)
    GPIO.output(PHA_TIEN, GPIO.HIGH)
    GPIO.output(PHA_LUI, GPIO.LOW)


def dung_xe() -> None:
    for chan in MOTOR:
        GPIO.output(chan, GPIO.LOW)


def _mang(tensor):
    if hasattr(tensor, "detach"):
        tensor = tensor.detach()
    if hasattr(tensor, "cpu"):
        return tensor.cpu().numpy()
    return tensor


def liet_ke(kq) -> list[dict]:
    if kq.boxes is None or len(kq.boxes) == 0:
        return []
    cao, rong = kq.orig_shape
    xyxy = _mang(kq.boxes.xyxy)
    cls = _mang(kq.boxes.cls)
    conf = _mang(kq.boxes.conf)
    ds = []
    for (x1, y1, x2, y2), c, p in zip(xyxy, cls, conf):
        ten = kq.names[int(c)]
        if ten not in LOP_DUNG:
            continue
        ds.append(
            {
                "ten": ten,
                "x": float((x1 + x2) * 0.5 / rong),
                "y": float((y1 + y2) * 0.5 / cao),
                "y_duoi": float(y2 / cao),
                "x1": float(x1 / rong),
                "x2": float(x2 / rong),
                "conf": float(p),
            }
        )
    return ds


def _gan_mui(ds: list[dict], ten: str, y_min: float):
    ung = [o for o in ds if o["ten"] == ten and o["y_duoi"] >= y_min]
    if not ung:
        return None
    return min(ung, key=lambda o: (o["x"] - 0.5) ** 2 + (o["y_duoi"] - 1.0) ** 2)


def tam_lane(ds: list[dict]):
    giua = _gan_mui(ds, "vachgiua", 0.55)
    if giua is not None:
        return giua["x"]
    mep = [o for o in ds if o["ten"] == "mepduong" and o["y_duoi"] >= 0.55]
    trai = [o for o in mep if o["x"] < 0.5]
    phai = [o for o in mep if o["x"] >= 0.5]
    if trai and phai:
        b_trai = max(trai, key=lambda o: o["x2"])
        b_phai = min(phai, key=lambda o: o["x1"])
        return (b_trai["x2"] + b_phai["x1"]) / 2
    lane = _gan_mui(ds, "banlane", 0.55)
    if lane is not None:
        return lane["x"]
    return None


def vat_gan(ds: list[dict]):
    ung = [
        o
        for o in ds
        if o["ten"] == "vatcan" and o["y_duoi"] >= 0.62 and 0.22 <= o["x"] <= 0.78
    ]
    if not ung:
        return None
    return max(ung, key=lambda o: o["y_duoi"])


def bien(ds: list[dict]):
    ung = [o for o in ds if o["ten"] == "chidan" and o["y"] >= 0.50 and 0.08 <= o["x"] <= 0.92]
    if not ung:
        return None
    return max(ung, key=lambda o: o["y"])


def gap_dung(ds: list[dict]) -> bool:
    dung = [o for o in ds if o["ten"] == "dung" and o["y"] >= 0.45 and 0.08 <= o["x"] <= 0.92]
    nga = [o for o in ds if o["ten"] == "ngatu" and o["y"] >= 0.38 and 0.12 <= o["x"] <= 0.88]
    return bool(dung) and bool(nga)


def goc_ne(vat: dict) -> int:
    huong = 1 if vat["x"] < 0.5 else -1
    gan_tam = 1.0 - min(1.0, abs(vat["x"] - 0.5) / 0.5)
    gan_xe = min(1.0, max(0.0, (vat["y_duoi"] - 0.62) / 0.38))
    do = 24 + 18 * gan_tam * gan_xe
    return lam_tron_6(GOC_THANG + huong * do)


def goc_cua(bien_bao: dict) -> int:
    if abs(bien_bao["x"] - 0.5) < 0.08:
        return GOC_THANG
    huong = 1 if bien_bao["x"] > 0.5 else -1
    return lam_tron_6(GOC_THANG + huong * 24)


def goc_lane(tam) -> int:
    if tam is None:
        return GOC_THANG
    lech = tam - 0.5
    if abs(lech) < 0.08:
        return GOC_THANG
    return lam_tron_6(GOC_THANG + max(-18, min(18, lech * 50)))


def quyet_dinh(ds: list[dict]):
    """Uu tien: dung den -> ne vat can -> cua theo bien chi dan -> bam lane -> tien thang."""
    if gap_dung(ds):
        return "Dung den", GOC_THANG, 3, False
    vat = vat_gan(ds)
    if vat is not None:
        return "Ne vat can", goc_ne(vat), 0, True
    bao = bien(ds)
    if bao is not None and abs(bao["x"] - 0.5) >= 0.08:
        return "Cua chi dan", goc_cua(bao), 2, True
    if any(o["ten"] in ("banlane", "vachgiua", "mepduong") for o in ds):
        tam = tam_lane(ds)
        if tam is not None:
            return "Bam lane", goc_lane(tam), 1, True
    return "Tien thang", GOC_THANG, None, True


def buoc_ve(goc_ht: int, goc_moi: int, toi_da: int) -> int:
    goc_moi = lam_tron_6(goc_moi)
    lech = goc_moi - goc_ht
    if abs(lech) < BUOC_DO:
        return goc_ht
    buoc = int(lech / BUOC_DO) * BUOC_DO
    buoc = max(-toi_da, min(toi_da, buoc))
    return lam_tron_6(goc_ht + buoc)


def trang_thai_moi() -> dict:
    return {"ten": "Cho", "goc": GOC_THANG, "led": None, "chay": False, "dem": 0, "tha": 0, "cho": None}


def cap_nhat(st: dict, moi) -> dict:
    """Chong rung quyet dinh: dung ngay lap tuc, hanh dong khac xac nhan qua 2 khung hinh."""
    ten, goc, led, chay = moi
    if ten == "Dung den":
        st.update(ten="Dung den", goc=buoc_ve(st["goc"], GOC_THANG, 12), led=3, chay=False, dem=2, tha=0, cho=ten)
        return st
    if st["ten"] == "Dung den":
        st["tha"] += 1
        if st["tha"] < 4:
            st["goc"] = buoc_ve(st["goc"], GOC_THANG, 12)
            return st
        st["ten"] = "Cho"
        st["dem"] = 0
        st["cho"] = None
    if ten == st["cho"]:
        st["dem"] += 1
    else:
        st["cho"] = ten
        st["dem"] = 1
    if st["dem"] < 2:
        return st
    toi_da = 6 if ten in ("Bam lane", "Tien thang") else 12 if ten == "Cua chi dan" else 18
    st["goc"] = buoc_ve(st["goc"], goc, toi_da)
    st["ten"] = ten
    st["led"] = led
    st["chay"] = chay
    return st


def mo_camera():
    cap = cv2.VideoCapture(CAMERA, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"Khong mo duoc camera {CAMERA}. Kiem tra: ls /dev/video*")
    return cap


class CameraNgam:
    def __init__(self):
        self.cap = mo_camera()
        self._khoa = threading.Lock()
        self._anh = None
        self._chay = True
        self._luong = threading.Thread(target=self._doc, name="camera", daemon=True)
        self._luong.start()

    def _doc(self) -> None:
        while self._chay:
            if not self.cap.grab():
                time.sleep(0.02)
                continue
            with self._khoa:
                trong = self._anh is None
            if not trong:
                continue
            ok, frame = self.cap.retrieve()
            if not ok:
                continue
            with self._khoa:
                if self._anh is None:
                    self._anh = frame.copy()

    def lay(self):
        with self._khoa:
            anh = self._anh
            self._anh = None
            return anh

    def dong(self) -> None:
        self._chay = False
        self._luong.join(timeout=1.0)
        self.cap.release()


def mo_lcd():
    try:
        from RPi_GPIO_i2c_LCD import lcd

        return lcd.HD44780(LCD_ADDR)
    except Exception as loi:
        print(f"LCD chua san sang ({loi}). Xe van chay binh thuong.")
        return None


def hien(man_hinh, dong1: str, dong2: str) -> None:
    if man_hinh is None:
        return
    try:
        man_hinh.set(dong1[:16].ljust(16), 1)
        man_hinh.set(dong2[:16].ljust(16), 2)
    except Exception as loi:
        print(f"LCD: {loi}")


def chon_model() -> tuple[Path, bool]:
    candidates = [
        (ROOT / "weights" / "best.engine", True),
        (ROOT / "best.engine", True),
        (ROOT / "weights" / "best.pt", False),
        (ROOT / "best.pt", False),
    ]
    for path, is_engine in candidates:
        if path.is_file():
            return path, is_engine
    raise SystemExit(f"Khong tim thay best.engine hoac best.pt trong {ROOT / 'weights'}")


def chi_so_lop(model) -> list[int]:
    names = model.names
    cap = names.items() if isinstance(names, dict) else enumerate(names)
    return [i for i, ten in cap if ten in LOP_DUNG]


def gioi_han_cpu() -> None:
    cv2.setNumThreads(1)
    try:
        import torch

        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = True
    except Exception as loi:
        print(f"Khong gioi han duoc thread Torch ({loi}).")


def tham_so_predict(lop: list[int], la_engine: bool) -> dict:
    kw = {
        "conf": CONF,
        "iou": 0.5,
        "imgsz": IMGSZ,
        "device": 0,
        "verbose": False,
        "retina_masks": False,
        "max_det": 12,
    }
    if not la_engine:
        kw["half"] = False
    if lop:
        kw["classes"] = lop
    return kw


def dat_motor(chay: bool, truoc):
    if chay == truoc:
        return truoc
    if chay:
        tien()
    else:
        dung_xe()
    return chay


def dat_led(chi_so, truoc):
    if chi_so == truoc:
        return truoc
    bat_led(chi_so)
    return chi_so


def main() -> None:
    gioi_han_cpu()
    duong, la_engine = chon_model()

    gpio = nap_gpio()
    gpio.setwarnings(False)
    gpio.setmode(gpio.BCM)
    for chan in LED:
        gpio.setup(chan, gpio.OUT, initial=TAT)
    for chan in MOTOR:
        gpio.setup(chan, gpio.OUT, initial=gpio.LOW)

    ser = None
    cam = None
    man_hinh = None
    goc = GOC_THANG
    try:
        ser = mo_serial()
        man_hinh = mo_lcd()
        gui_xung(ser, goc_sang_xung(goc), 1000)

        model = YOLO(str(duong))
        try:
            model.fuse()
        except Exception:
            pass
        lop = chi_so_lop(model)
        kw = tham_so_predict(lop, la_engine)

        cam = CameraNgam()
        print(f"Nap {duong.name} (imgsz={IMGSZ}). Dang khoi dong model...")
        khung = None
        han = time.monotonic() + 5
        while khung is None and time.monotonic() < han:
            khung = cam.lay()
            if khung is None:
                time.sleep(0.01)
        if khung is None:
            raise SystemExit("Camera khong tra ve khung hinh.")

        model.predict(khung, **kw)
        print("San sang. Nhan Ctrl+C de dung xe.")

        st = trang_thai_moi()
        da_in = None
        den = CHUA
        may = CHUA
        so_khung = 0
        moc = time.monotonic()

        while True:
            frame = cam.lay()
            if frame is None:
                time.sleep(0.005)
                continue

            kq = model.predict(frame, **kw)[0]
            st = cap_nhat(st, quyet_dinh(liet_ke(kq)))
            ten, led, chay = st["ten"], st["led"], st["chay"]

            may = dat_motor(chay, may)
            goc = quay_dan(ser, goc, st["goc"])
            den = dat_led(led, den)

            dong = (ten, goc)
            if dong != da_in:
                chu_goc = f"Servo {goc:03d} do"
                print(f"{ten:12} {chu_goc}")
                hien(man_hinh, ten, chu_goc)
                da_in = dong

            so_khung += 1
            nay = time.monotonic()
            if nay - moc >= 2:
                print(f"FPS: {so_khung / (nay - moc):.1f}")
                so_khung = 0
                moc = nay
    except KeyboardInterrupt:
        print("\nDung xe.")
    finally:
        dung_xe()
        bat_led(None)
        if ser is not None:
            gui_xung(ser, goc_sang_xung(GOC_THANG), 1000)
            time.sleep(0.05)
            ser.close()
        hien(man_hinh, "Dung", "Servo 095 do")
        if cam is not None:
            cam.dong()
        gpio.cleanup()


if __name__ == "__main__":
    main()
