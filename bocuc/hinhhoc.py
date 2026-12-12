"""Dựng cảnh 3D từ một ảnh và chiếu lại sang góc mới.

Quy ước: `x` là vector 4 số trên thang [-1, 1] = (yaw, pitch, tx, roll) chuẩn hoá;
`to_params(x)` đổi ra độ / tỉ lệ thật theo CH.*_MAX.
"""
import numpy as np
import cv2
from .cauhinh import CH


# ---------------------------------------------------------------- nới khung
def extend(rgb, pad=None, op=None, seed=0):
    """Nới khung mỗi bên `pad` × cạnh dài trước khi dựng 3D (đúng thứ tự của Uchida).

    Trả (canvas, mặt nạ phần bịa [0/1], pad_x, pad_y). `pad=0` -> không nới.
    `op=None` -> vá viền bằng cv2.INPAINT_TELEA (điều kiện các lượt luận văn).
    Mặt nạ để ĐẾM chừa 2 px quanh ảnh thật: sai số làm tròn của phép dựng không tính là bịa.
    """
    pad = CH.OUTPAINT_PAD if pad is None else pad
    H0, W0 = rgb.shape[:2]
    if pad <= 0:
        return rgb, np.zeros((H0, W0), np.float32), 0, 0
    p = int(round(pad * max(H0, W0)))
    cv = np.zeros((H0 + 2 * p, W0 + 2 * p, 3), np.uint8); cv[p:p + H0, p:p + W0] = rgb
    fk = np.ones(cv.shape[:2], np.float32); fk[p:p + H0, p:p + W0] = 0.0
    m8 = (fk > 0.5).astype(np.uint8) * 255
    fk[max(0, p - 2):p + H0 + 2, max(0, p - 2):p + W0 + 2] = 0.0
    if op is None:
        cv = cv2.inpaint(cv, m8, 7, cv2.INPAINT_TELEA)
    else:
        cv = op(cv, m8, fk, seed)
    return cv, fk, p, p


# ---------------------------------------------------------------- cảnh
def make_scene(rgb, maps_, P, mask, Kk, side, pad=(0, 0)):
    """Gói ảnh + các bản đồ + đám mây điểm thành một `cảnh`, thu về cạnh dài `side`.

    rgb/P/maps_ nằm trên canvas (có thể đã nới). Khung ảnh RA là vùng ảnh gốc giữa canvas.
    maps_ = [U, W] hoặc [U, W, F] (F = mặt nạ phần bịa).
    """
    H0, W0 = rgb.shape[:2]
    fx, fy, cx, cy = Kk[0, 0] * W0, Kk[1, 1] * H0, Kk[0, 2] * W0, Kk[1, 2] * H0
    P = P.copy(); good = mask & np.isfinite(P).all(-1) & (P[..., 2] > 1e-4)
    zfar = 2.0 * np.percentile(P[good][:, 2], 99) if good.any() else 10.0
    vv, uu = np.mgrid[0:H0, 0:W0].astype(np.float32)
    ray = np.stack([(uu + 0.5 - cx) / fx, (vv + 0.5 - cy) / fy, np.ones_like(uu)], -1); P[~good] = ray[~good] * zfar
    s = side / max(H0, W0)
    if abs(s - 1) > 1e-6:
        W, H = max(8, round(W0 * s)), max(8, round(H0 * s))
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        maps_ = [cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA) for m in maps_]
        P = np.stack([cv2.resize(P[..., i], (W, H), interpolation=cv2.INTER_NEAREST) for i in range(3)], -1)
    H, W = rgb.shape[:2]
    sc_ = 1.0 if abs(s - 1) <= 1e-6 else s
    px, py = int(round(pad[0] * sc_)), int(round(pad[1] * sc_))
    Wo, Ho = max(8, W - 2 * px), max(8, H - 2 * py)
    cx, cy = Kk[0, 2] * W, Kk[1, 2] * H
    return dict(rgb=rgb, U=maps_[0].astype(np.float32), W=maps_[1].astype(np.float32),
                F=(maps_[2] if len(maps_) > 2 else np.zeros((H, W), np.float32)).astype(np.float32),
                Pf=P.reshape(-1, 3), H=H, W_=W, Ho=Ho, Wo=Wo, px=px, py=py,
                Usum0=float(maps_[0][py:py + Ho, px:px + Wo].sum()),
                fx=Kk[0, 0] * W, fy=Kk[1, 1] * H, cx=cx, cy=cy, cxo=cx - px, cyo=cy - py,
                dmed=float(np.median(P[..., 2])), LP=[])


def gan_tham_chieu(sc, R_vao, pad_xy, cv_shape, in_shape):
    """Đặt bản đồ chủ thể tham chiếu (cỡ ảnh vào) lên canvas rồi về cỡ cảnh. Chỉ để ĐO."""
    px0, py0 = pad_xy
    Rr = cv2.resize(R_vao, (in_shape[1], in_shape[0]), interpolation=cv2.INTER_AREA)
    Rc = np.zeros(cv_shape[:2], np.float32); Rc[py0:py0 + Rr.shape[0], px0:px0 + Rr.shape[1]] = Rr
    sc['R'] = cv2.resize(Rc, (sc['W_'], sc['H']), interpolation=cv2.INTER_AREA)
    return sc


# ---------------------------------------------------------------- chiếu lại
def rot(yaw, pitch, roll=0.0):
    a, b, c = np.deg2rad(yaw), np.deg2rad(pitch), np.deg2rad(roll)
    R = (np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
         @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]))
    if c == 0.0:
        return R
    return R @ np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])


def reproject(sc, yaw, pitch, tx, roll=0.0):
    """Chiếu đám mây điểm sang góc mới. Trả `src` (Ho×Wo): chỉ số điểm nguồn của mỗi pixel, -1 = lỗ.

    Mỗi điểm rải ô (2r+1)² pixel (r = CH.SPLAT_RADIUS); điểm gần camera thắng (z-buffer).
    """
    H, W = sc['Ho'], sc['Wo']
    r = CH.SPLAT_RADIUS
    offs = [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)]
    Q = (sc['Pf'] - np.array([tx * sc['dmed'], 0, 0])) @ rot(yaw, pitch, roll); z = Q[:, 2]; ok = z > 1e-4
    idx = np.nonzero(ok)[0]; z = z[ok]
    u0 = np.round(sc['fx'] * Q[ok, 0] / z + sc['cxo'] - 0.5).astype(np.int64)
    v0 = np.round(sc['fy'] * Q[ok, 1] / z + sc['cyo'] - 0.5).astype(np.int64)
    L, Z, I = [], [], []
    for dx, dy in offs:
        ui, vi = u0 + dx, v0 + dy; m = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        L.append(vi[m] * W + ui[m]); Z.append(z[m] * (1.0 if dx == dy == 0 else 1.002)); I.append(idx[m])
    L, Z, I = np.concatenate(L), np.concatenate(Z), np.concatenate(I)
    o = np.lexsort((Z, L)); L, I = L[o], I[o]; first = np.ones(len(L), bool); first[1:] = L[1:] != L[:-1]
    src = np.full(H * W, -1, np.int64); src[L[first]] = I[first]
    return src.reshape(H, W)


def carry(M, src):
    """Mang một bản đồ trên canvas (cỡ cảnh) sang khung mới theo `src`."""
    return np.where(src >= 0, M.reshape(-1)[np.maximum(src, 0)], 0.0).astype(np.float32)


def render(sc, src, hole=(255, 0, 255)):
    v = sc['rgb'].reshape(-1, 3)[np.maximum(src, 0)].copy(); v[src < 0] = hole
    return v


def inpaint(img, src):
    m = (src < 0).astype(np.uint8) * 255
    return cv2.inpaint(np.ascontiguousarray(img), m, 3, cv2.INPAINT_TELEA) if m.any() else img


def anh_xem_truoc(sc, src):
    """Ảnh xem trước: dựng, lỗ vá TELEA; kèm mặt nạ phần không có trong ảnh vào."""
    va = (src < 0) | (carry(sc['F'], src) > 0.5)
    return inpaint(render(sc, src, (0, 0, 0)), src), va


def to_params(x):
    x = np.clip(np.asarray(x, float), -1, 1)
    return x[0] * CH.YAW_MAX, x[1] * CH.PITCH_MAX, x[2] * CH.TX_MAX, x[3] * CH.ROLL_MAX


# ---------------------------------------------------------------- hộp bao, IoU
def cover_box(sc, src):
    """Hộp bao vùng ảnh THẬT được dùng trong khung ra, toạ độ [0,1] theo ảnh vào."""
    s = src[src >= 0]
    if s.size == 0:
        return None
    ys, xs = np.divmod(s, sc['W_'])
    m = (xs >= sc['px']) & (xs < sc['px'] + sc['Wo']) & (ys >= sc['py']) & (ys < sc['py'] + sc['Ho'])
    if not m.any():
        return None
    xs, ys = xs[m] - sc['px'], ys[m] - sc['py']
    return [xs.min() / sc['Wo'], ys.min() / sc['Ho'], (xs.max() + 1) / sc['Wo'], (ys.max() + 1) / sc['Ho']]


def iou(a, b):
    if a is None or b is None:
        return np.nan
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1]); ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0., ix1 - ix0), max(0., iy1 - iy0); inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 1e-9 else np.nan


def huong_dan(x):
    """Góc x -> lời hướng dẫn người chụp. Quy ước OpenCV: yaw > 0 quay phải, pitch > 0 ngẩng lên, tx > 0 dời sang phải."""
    yaw, pitch, tx, roll = to_params(x)
    out = []
    if abs(yaw) >= 0.1:
        out.append(f'quay {"phải" if yaw > 0 else "trái"} {abs(yaw):.1f}°')
    if abs(pitch) >= 0.1:
        out.append(f'{"ngẩng lên" if pitch > 0 else "cúi xuống"} {abs(pitch):.1f}°')
    if abs(tx) >= 0.005:
        out.append(f'dời máy sang {"phải" if tx > 0 else "trái"} {abs(tx) * 100:.0f}% khoảng cách tới cảnh')
    if abs(roll) >= 0.1:
        out.append(f'nghiêng {"phải" if roll > 0 else "trái"} {abs(roll):.1f}°')
    return ' · '.join(out) or 'giữ nguyên'
