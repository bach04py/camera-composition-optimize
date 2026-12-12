"""Quy đổi góc mà một phương pháp đề xuất sang tư thế camera THẬT trong cảnh nhiều góc.

Dùng cho giao thức Bảng 2 của Tang et al. (CVPR 2026): mỗi phương pháp một ảnh chạy trên một
khung neo của cảnh, đề xuất một góc trong hệ toạ độ của riêng nó; góc đó được đặt lại vào cảnh
thật rồi dựng ảnh pseudo-GT từ bản tái tạo 3DGS dày để chấm điểm.

Quy ước chung (OpenCV): x sang phải, y xuống dưới, z nhìn tới. Một đề xuất được biểu diễn bằng
  R  : ma trận xoay camera mới -> camera neo (cột = trục camera mới trong hệ neo)
  t  : tâm camera mới trong hệ neo, theo ĐƠN VỊ độ sâu của phương pháp
  f_m: tiêu cự (pixel) mà phương pháp giả định cho khung ra, W × H
  zoom: tỉ số tiêu cự khung ra / tiêu cự ban đầu (Uchida đổi được fov)
  z_med: trung vị độ sâu vùng ảnh thật trong hệ của phương pháp (để quy đổi thang tịnh tiến)

Hai cách đặt vào cảnh thật (`che_do`):
  'anh' (chính): giữ ĐÚNG khung hình phương pháp đã chọn. Phương pháp giả định tiêu cự f_m, cảnh thật
         có f_r; một góc quay a của nó dời tâm khung f_m·tan(a) pixel, nên góc thật a' thoả
         f_r·tan(a') = f_m·tan(a). Tịnh tiến ngang cũng nhân f_m/f_r. Roll giữ nguyên.
  'goc': chép nguyên số độ. Đúng khi phương pháp biết tiêu cự thật.
Uchida giả định tiêu cự = cạnh dài canvas (FOV ngang ~28° cho canvas nới 0,5 mỗi bên), xa tiêu cự thật,
nên hai cách cho kết quả khác nhau nhiều; báo cả hai.
"""
import numpy as np
from .hinhhoc import rot as rot_bocuc, to_params


def Rx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def Ry(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def Rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def tach_goc(R):
    """R = Ry(yaw)·Rx(pitch)·Rz(roll) (quy ước của bocuc.hinhhoc.rot) -> (yaw, pitch, roll) độ."""
    b = np.arcsin(np.clip(-R[1, 2], -1, 1))
    a = np.arctan2(R[0, 2], R[2, 2])
    c = np.arctan2(R[1, 0], R[1, 1])
    return float(np.rad2deg(a)), float(np.rad2deg(b)), float(np.rad2deg(c))


# ---------------------------------------------------------------- hai phương pháp
def tu_bocuc(x, sc):
    """Đề xuất của pipeline mình: x (4 số chuẩn hoá) trên cảnh `sc` của bocuc.

    hinhhoc.reproject: Q = (P − t) @ R với R = rot(yaw, pitch, roll), t = (tx·dmed, 0, 0)
    <=> q = Rᵀ(p − t): camera mới có hướng R và tâm t trong hệ camera neo.
    """
    yaw, pitch, tx, roll = to_params(x)
    P = sc['Pf'].reshape(sc['H'], sc['W_'], 3)
    z = P[sc['py']:sc['py'] + sc['Ho'], sc['px']:sc['px'] + sc['Wo'], 2]
    return dict(R=rot_bocuc(yaw, pitch, roll), t=np.array([tx * sc['dmed'], 0.0, 0.0]),
                f_m=float(sc['fx']), zoom=1.0, W=int(sc['Wo']), H=int(sc['Ho']),
                z_med=float(np.median(z[z > 0])) if (z > 0).any() else float(sc['dmed']))


def R_uchida(yaw, pitch, roll):
    """Đúng core/utils.euler_to_rotation_matrix_torch của repo 3DViewOpt: Rz(yaw)·Rx(pitch)·Ry(roll).
    (Tên trong repo lệch quy ước OpenCV: 'yaw' của họ quay quanh trục z.)"""
    return Rz(yaw) @ Rx(pitch) @ Ry(roll)


def tu_uchida(p, W, H, f_c, z_med):
    """Đề xuất của Uchida: p = dict(yaw, pitch, roll [rad], tx, ty, tz, fov [rad]) như log Optuna.

    Repo dựng camera pytorch3d FoVPerspectiveCameras(R, T, fov) rồi lật ảnh cả hai chiều
    ("for opengl camera"). Ảnh sau khi lật = ảnh pinhole OpenCV của v = Rᵀ X + T (X: điểm trong hệ
    canvas). => camera mới có hướng R, tâm c = −R·T. fov phủ cạnh ngắn của khung ra:
    f_ra = (min(W, H)/2) / tan(fov/2). Ở fov ban đầu f_ra = f_c (= cạnh dài canvas).
    """
    R = R_uchida(p['yaw'], p['pitch'], p['roll'])
    T = np.array([p['tx'], p['ty'], p['tz']], float)
    f_ra = (min(W, H) / 2) / np.tan(p['fov'] / 2)
    return dict(R=R, t=-R @ T, f_m=float(f_c), zoom=float(f_ra / f_c), W=int(W), H=int(H), z_med=float(z_med))


def dung_yen(W, H, f_m=1.0, z_med=1.0):
    return dict(R=np.eye(3), t=np.zeros(3), f_m=float(f_m), zoom=1.0, W=int(W), H=int(H), z_med=float(z_med))


# ---------------------------------------------------------------- đặt vào cảnh thật
def tuong_doi_that(de, f_r, z_med_r, che_do='anh'):
    """Đề xuất -> (R', t') trong hệ camera neo THẬT, đơn vị cảnh thật.
    f_r: tiêu cự thật đã CHUẨN HOÁ theo chiều rộng khung (fx / W); de['f_m'] / de['W'] là của phương pháp."""
    s = z_med_r / max(de['z_med'], 1e-9)
    R, t = de['R'], np.asarray(de['t'], float) * s
    if che_do == 'goc':
        return R, t
    if che_do != 'anh':
        raise ValueError(che_do)
    k = (de['f_m'] / de['W']) / f_r                 # f_r: tiêu cự thật CHIA chiều rộng khung thật
    yaw, pitch, roll = tach_goc(R)
    a = np.arctan(k * np.tan(np.deg2rad(yaw))); b = np.arctan(k * np.tan(np.deg2rad(pitch)))
    R2 = rot_bocuc(np.rad2deg(a), np.rad2deg(b), roll)
    return R2, np.array([t[0] * k, t[1] * k, t[2]])


def sang_canh(de, c2w_neo, K_neo, W_neo, z_med_r, che_do='anh'):
    """-> (c2w mới [4×4, OpenCV], K mới [3×3]) để dựng pseudo-GT ở cùng cỡ khung với khung neo (rộng W_neo)."""
    R2, t2 = tuong_doi_that(de, float(K_neo[0, 0]) / W_neo, z_med_r, che_do)
    rel = np.eye(4); rel[:3, :3] = R2; rel[:3, 3] = t2
    K2 = np.array(K_neo, float).copy(); K2[0, 0] *= de['zoom']; K2[1, 1] *= de['zoom']
    return np.asarray(c2w_neo, float) @ rel, K2


def goc_that(c2w_neo, c2w_moi):
    """Góc quay thật giữa hai camera (độ) và khoảng dời tâm (đơn vị cảnh)."""
    Rr = np.asarray(c2w_neo)[:3, :3].T @ np.asarray(c2w_moi)[:3, :3]
    ang = np.rad2deg(np.arccos(np.clip((np.trace(Rr) - 1) / 2, -1, 1)))
    return float(ang), float(np.linalg.norm(np.asarray(c2w_moi)[:3, 3] - np.asarray(c2w_neo)[:3, 3]))


# ---------------------------------------------------------------- dựng điểm pinhole (kiểm thử, kiểm tra)
def chieu_diem(P, R, t, f, W, H, cx=None, cy=None):
    """Chiếu điểm P (N×3, hệ neo) sang camera (R, t) tiêu cự f. Trả bản đồ chỉ số điểm H×W (-1 = trống)."""
    cx = W / 2 if cx is None else cx; cy = H / 2 if cy is None else cy
    q = (np.asarray(P) - t) @ R
    ok = q[:, 2] > 1e-6
    idx = np.nonzero(ok)[0]; q = q[ok]
    u = np.floor(f * q[:, 0] / q[:, 2] + cx).astype(np.int64)
    v = np.floor(f * q[:, 1] / q[:, 2] + cy).astype(np.int64)
    m = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, idx = u[m], v[m], q[m, 2], idx[m]
    L = v * W + u; o = np.lexsort((z, L)); L, idx = L[o], idx[o]
    first = np.ones(len(L), bool); first[1:] = L[1:] != L[:-1]
    out = np.full(H * W, -1, np.int64); out[L[first]] = idx[first]
    return out.reshape(H, W)
