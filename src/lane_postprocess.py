import cv2
import numpy as np
from ultralytics.utils.plotting import colors

MAU_VACH = np.array(colors(7, True), dtype=np.float32)


def _thong_tin_manh(vung: np.ndarray):
    """Trich xuat 2 dau mut, huong tiep tuyen (PCA) va do rong cua mot manh vach giua."""
    ys, xs = np.nonzero(vung)
    if len(xs) < 40:
        return None

    diem = np.stack([xs, ys], axis=1).astype(np.float64)
    tam = diem.mean(axis=0)
    _, vec = np.linalg.eigh(np.cov(diem.T))
    truc = vec[:, -1]

    chieu = (diem - tam) @ truc
    i0 = int(chieu.argmin())
    i1 = int(chieu.argmax())
    dau = [diem[i0], diem[i1]]
    dai = float(chieu.max() - chieu.min())

    khoang = cv2.distanceTransform(vung, cv2.DIST_L2, 3)
    rong = float(np.median(khoang[vung > 0]) * 2.4)
    rong = float(np.clip(rong, 8, 80))

    tiep = []
    for moc in dau:
        gan = diem[np.linalg.norm(diem - moc, axis=1) < max(28, 0.35 * dai)]
        if len(gan) < 8:
            huong = truc
        else:
            _, vec_g = np.linalg.eigh(np.cov((gan - gan.mean(axis=0)).T))
            huong = vec_g[:, -1]
        if np.dot(huong, moc - tam) < 0:
            huong = -huong
        tiep.append(huong)

    return {"dau": dau, "tiep": tiep, "rong": rong, "dai": max(dai, rong), "vung": vung}


def _goc_lech(huong: np.ndarray, truc: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(huong, truc)), 0.0, 1.0))))


def _noi_cac_manh(mat: np.ndarray) -> np.ndarray:
    """Noi cac doan vach giua dut khuc co cung huong tiep tuyen va lam min bang closing."""
    so, nhan, thong_ke, _ = cv2.connectedComponentsWithStats(mat)
    manh = []
    for i in range(1, so):
        if thong_ke[i, cv2.CC_STAT_AREA] < 120:
            continue
        tin = _thong_tin_manh((nhan == i).astype(np.uint8))
        if tin is not None:
            manh.append(tin)
    if not manh:
        return mat

    cap = []
    for i in range(len(manh)):
        for j in range(i + 1, len(manh)):
            for a in (0, 1):
                for b in (0, 1):
                    noi = manh[j]["dau"][b] - manh[i]["dau"][a]
                    cach = float(np.linalg.norm(noi))
                    if cach < 1:
                        continue
                    gioi = max(
                        (manh[i]["rong"] + manh[j]["rong"]) * 2.5,
                        min(manh[i]["dai"], manh[j]["dai"]) * 1.3,
                    )
                    gioi = min(170.0, gioi)
                    if cach > gioi:
                        continue
                    huong = noi / cach
                    if _goc_lech(huong, manh[i]["tiep"][a]) > 58:
                        continue
                    if _goc_lech(huong, manh[j]["tiep"][b]) > 58:
                        continue
                    cap.append((cach, i, j, a, b))

    cap.sort()
    cha = list(range(len(manh)))

    def tim_goc(idx: int) -> int:
        while cha[idx] != idx:
            cha[idx] = cha[cha[idx]]
            idx = cha[idx]
        return idx

    da_dung = set()
    cau = []
    for _, i, j, a, b in cap:
        if (i, a) in da_dung or (j, b) in da_dung or tim_goc(i) == tim_goc(j):
            continue
        da_dung.add((i, a))
        da_dung.add((j, b))
        cha[tim_goc(i)] = tim_goc(j)
        rong = (manh[i]["rong"] + manh[j]["rong"]) * 0.5
        cau.append((manh[i]["dau"][a], manh[j]["dau"][b], rong))

    ra = mat.copy()
    for p0, p1, rong in cau:
        noi = p1 - p0
        dai = np.linalg.norm(noi)
        if dai < 1:
            continue
        phap = np.array([-noi[1], noi[0]]) / dai * (rong * 0.5)
        bon = np.stack([p0 + phap, p1 + phap, p1 - phap, p0 - phap]).astype(np.int32)
        cv2.fillPoly(ra, [bon], 255)

    rong_tb = int(np.median([m["rong"] for m in manh]))
    k = max(9, rong_tb | 1)
    nhan_tron = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(ra, cv2.MORPH_CLOSE, nhan_tron)


def lam_lien_vach_giua(anh: np.ndarray, ket_qua):
    """To lien vung mask lop vachgiua len anh va tra ve toa do dat nhan."""
    if ket_qua.boxes is None or ket_qua.masks is None:
        return anh, []

    cao, rong = anh.shape[:2]
    mat = np.zeros((cao, rong), np.uint8)
    diem_lop = []
    for i, cls_id in enumerate(ket_qua.boxes.cls.tolist()):
        if ket_qua.names[int(cls_id)] != "vachgiua":
            continue
        if i >= len(ket_qua.masks.xy):
            continue
        pts = ket_qua.masks.xy[i]
        if len(pts) < 3:
            continue
        cv2.fillPoly(mat, [np.round(pts).astype(np.int32)], 255)
        diem_lop.append((float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(ket_qua.boxes.conf[i])))

    if mat.max() == 0:
        return anh, []

    lien = _noi_cac_manh(mat)
    goc = ket_qua.orig_img
    if goc.shape[:2] != anh.shape[:2]:
        goc = cv2.resize(goc, (rong, cao))

    vung = lien > 0
    anh = anh.copy()
    anh[vung] = (goc[vung].astype(np.float32) * 0.12 + MAU_VACH * 0.88).astype(np.uint8)

    so, nhan, thong_ke, tam = cv2.connectedComponentsWithStats((lien > 0).astype(np.uint8))
    nhan_ve = []
    for i in range(1, so):
        if thong_ke[i, cv2.CC_STAT_AREA] < 200:
            continue
        diem = 0.0
        for x, y, cf in diem_lop:
            ix, iy = int(x), int(y)
            if 0 <= iy < cao and 0 <= ix < rong and nhan[iy, ix] == i:
                diem = max(diem, cf)
        if diem == 0 and diem_lop:
            diem = max(cf for _, _, cf in diem_lop)
        nhan_ve.append((int(tam[i][0]), int(tam[i][1]), diem))
    return anh, nhan_ve
