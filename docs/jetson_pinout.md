# So do noi chan Jetson Nano (Header J41 - 40 chan)

File dieu khien su dung: `src/jetson_controller.py`  
Che do GPIO: `BCM` (`Jetson.GPIO`, ban do `JETSON_NANO_PIN_DEFS`). Cac so chan trong code la so BCM, khong phai so chan vat ly tren header.

Luu y phan cung:
- Chan GPIO Jetson ra muc 3.3V, khong noi truc tiep vao dong co.
- Hai chan `ENA` va `ENB` cua cau H L298N de jumper, khong dieu khien qua GPIO.
- Nguon dong co lay pin rieng va noi chung `GND` voi Jetson (chan 6, 9 hoac 14).
- LCD lay nguon `5V` o chan 2, khong lay `3.3V` o chan 1.
- Camera USB dung chi so `/dev/video0`, khong nam tren header 40 chan.

## 1. Bang day tin hieu dang su dung

| Chuc nang | So BCM | Chan vat ly | Ket noi phan cung |
| :--- | :---: | :---: | :--- |
| LCD VCC | - | 2 | Mach I2C LCD 16x2 (nguon 5V) |
| LCD SDA | - | 3 | I2C bus 1, dia chi `0x27` |
| LCD SCL | - | 5 | I2C bus 1 |
| LCD GND | - | 6 | GND |
| Servo RX | - | 8 | TX cua `/dev/ttyTHS1` (115200 bps, kenh servo 1) |
| Servo GND | - | 9 | GND chung bang dieu khien servo |
| Servo TX | - | 10 | RX cua `/dev/ttyTHS1` |
| Motor trai tien | 17 | 11 | L298N IN tien banh trai |
| Motor trai lui | 27 | 13 | L298N IN lui banh trai |
| Motor phai tien | 22 | 15 | L298N IN tien banh phai |
| Motor phai lui | 4 | 7 | L298N IN lui banh phai |
| LED ne vat can | 18 | 12 | Module LED (muc `0` = sang, `1` = tat) |
| LED bam lane | 23 | 16 | Module LED (muc `0` = sang, `1` = tat) |
| LED bien chi dan | 24 | 18 | Module LED (muc `0` = sang, `1` = tat) |
| LED dung | 25 | 22 | Module LED (muc `0` = sang, `1` = tat) |

## 2. Giao thuc dieu khien servo lai

- Cong UART: `/dev/ttyTHS1`, baudrate `115200`, 8N1.
- Cu phap lenh: `#1P<xung>T<ms>\r\n`
- Goc di thang: `95` do. Goc lon hon `95` la danh phai, nho hon `95` la danh trai.
- Dai goc lai: `35..155` do, tuong ung do rong xung `784..1924` (buoc `6` do = `57` don vi xung).

Truoc khi chay lan dau tren Jetson Nano, tat dich vu serial console chiem cong UART:

```bash
sudo systemctl disable --now nvgetty
sudo chmod 666 /dev/ttyTHS1
```

## 3. Ghi chu header 40 chan

- Chan 8 va 10 la UART phan cung (`ttyTHS1`), khong dung lam GPIO thuong.
- Chan 3 va 5 la I2C bus 1 dung cho LCD. Chan 27 va 28 la I2C bus 0, code khong su dung.
