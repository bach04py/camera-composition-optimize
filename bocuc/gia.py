"""Mô hình giả — CHỈ dùng cho kiểm thử và chạy thử notebook không có GPU / trọng số.

Bật bằng `gia.dat_tat_ca()` hoặc biến môi trường BOCUC_GIA=1 trong notebook.
Số ra từ mô hình giả không có ý nghĩa khoa học.
"""
import numpy as np
import cv2


def u2_gia(rgb):
    x = rgb.astype(np.float32); d = np.linalg.norm(x - np.median(x.reshape(-1, 3), 0), axis=2)
    d = cv2.GaussianBlur(d, (0, 0), 3); d = (d / (d.max() + 1e-8)) ** 3
    return d.astype(np.float32)


def moge_gia(rgb):
    H, W = rgb.shape[:2]; fx = 0.8
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
    z = 3.0 + 0.2 * np.sin(uu / 40.0)
    X = (uu + .5 - W / 2) / (fx * W) * z; Y = (vv + .5 - H / 2) / (fx * W) * z
    K = np.array([[fx, 0, .5], [0, fx * W / H, .5], [0, 0, 1]], np.float32)
    return np.stack([X, Y, z], -1).astype(np.float32), np.ones((H, W), bool), K


def ven_gia(rgb):
    x = cv2.resize(rgb, (64, 64)).astype(np.float32) / 255.
    return float(x[..., 0].mean() - x[..., 2].std())


def dat_tat_ca():
    from . import saliency, dosau, ven
    saliency.dat_u2net(u2_gia); dosau.dat_moge(moge_gia); ven.dat_ven(ven_gia)
    print('⚠ ĐANG DÙNG MÔ HÌNH GIẢ — số liệu không có giá trị')


# ---------------------------------------------------------------- cảnh nhiều góc giả (giao thức Tang)
def samp_gia(rgb):
    x = cv2.resize(rgb, (32, 32)).astype(np.float32) / 255.
    return float(1 + 4 * np.clip(x.mean() + 0.3 * x[:, :16].mean() - 0.3 * x[:, 16:].mean(), 0, 1))


def _phong(n=60000, seed=0):
    """Căn phòng điểm: sàn, ba tường, vài khối màu — đủ để chiếu ra ảnh có cấu trúc."""
    rs = np.random.RandomState(seed); P, C = [], []
    def mat(n_, f, mau):
        a, b = rs.uniform(-1, 1, (2, n_)); P.append(f(a, b)); C.append(np.clip(mau(a, b), 0, 255))
    mat(n // 3, lambda a, b: np.stack([4 * a, np.full_like(a, 1.5), 4 + 4 * b], 1),
        lambda a, b: np.stack([120 + 60 * np.sign(np.sin(6 * a) * np.sin(6 * b)), 100 + 0 * a, 80 + 0 * a], 1))
    mat(n // 3, lambda a, b: np.stack([4 * a, 1.5 * b, np.full_like(a, 8.0)], 1),
        lambda a, b: np.stack([60 + 40 * a, 140 + 50 * b, 200 + 0 * a], 1))
    for cx, cz, m in [(-1.2, 5.0, (230, 40, 40)), (1.0, 6.0, (40, 200, 60))]:
        mat(n // 6, lambda a, b, cx=cx, cz=cz: np.stack([cx + 0.4 * a, 0.9 + 0.6 * b, cz + 0.2 * np.sin(3 * a)], 1),
            lambda a, b, m=m: np.tile(np.array(m, float), (len(a), 1)))
    return np.concatenate(P), np.concatenate(C).astype(np.uint8)


def canh_gia(n_khung=60, W=448, H=252, seed=0):
    """Cảnh có cùng khuôn với canh3d.doc_canh: camera đi ngang và xoay nhẹ trước căn phòng."""
    from .tuthe import chieu_diem
    from .hinhhoc import rot
    P, C = _phong(seed=seed); f = 0.9 * W
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    c2w, anh = [], []
    for i in range(n_khung):
        t = i / max(1, n_khung - 1)
        M = np.eye(4); M[:3, :3] = rot(-10 + 20 * t, 3 * np.sin(6 * t), 0); M[:3, 3] = [-1 + 2 * t, 0.2, 0.5 * t]
        c2w.append(M); anh.append(dung_3dgs_gia({'gia_P': P, 'gia_C': C}, M, K, W, H)[0])
    return dict(ten=[f'frame_{i + 1:05d}.png' for i in range(n_khung)], chi_so_goc=np.arange(n_khung),
                anh=np.stack(anh), K=K, c2w=np.stack(c2w), pts=P, cols=C, nguon='giả', w_goc=W, thu_muc_anh='')


def huan_luyen_gia(canh, n_iter=0, **kw):
    return {'gia_P': canh['pts'], 'gia_C': canh['cols'], 'sh_degree': 0}, [dict(khung=canh['ten'][0], psnr=99.0)]


def dung_3dgs_gia(params, c2w, K, W, H, sh_degree=None):
    """Thay canh3d.dung_3dgs: chiếu điểm pinhole + giãn 3×3, trả (rgb, độ sâu, alpha)."""
    from .tuthe import chieu_diem
    P, Cc = np.asarray(params['gia_P']), np.asarray(params['gia_C'])
    c2w = np.asarray(c2w, float); K = np.asarray(K, float)
    idx = chieu_diem(P, c2w[:3, :3], c2w[:3, 3], K[0, 0], int(W), int(H), K[0, 2], K[1, 2])
    rgb = np.zeros((int(H), int(W), 3), np.uint8); ok = idx >= 0; rgb[ok] = Cc[idx[ok]]
    z = np.zeros((int(H), int(W)), np.float32); z[ok] = ((P[idx[ok]] - c2w[:3, 3]) @ c2w[:3, :3])[:, 2]
    m = (~ok).astype(np.uint8) * 255
    if m.any():
        rgb = cv2.inpaint(rgb, m, 3, cv2.INPAINT_TELEA)
        z = np.where(ok, z, cv2.dilate(z, np.ones((5, 5), np.uint8)))
    al = cv2.dilate(ok.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    return rgb, z, al


def uchida_gia(data_dir, ten, so_luot=6, seed=0):
    """Thay lần chạy repo Uchida: ghi log + ảnh + độ sâu DPT đúng khuôn mà tang.doc_uchida đọc."""
    import json, os
    rs = np.random.RandomState(seed)
    inp = cv2.imread(os.path.join(data_dir, 'input', f'{ten}.png')); cvs = cv2.imread(os.path.join(data_dir, 'outpainted', f'{ten}.png'))
    H, W = inp.shape[:2]; Hc, Wc = cvs.shape[:2]
    out = os.path.join(data_dir, 'output')
    for sub in ('optimized', 'init', 'mask', 'logs/json'):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    best = int(rs.randint(so_luot))
    L = [{f'iter{i}': dict(total_loss=float(rs.rand()), iaa_loss=0.0, mask_loss=0.0, pred_score=float(rs.rand()),
                           trans=dict(tx=float(rs.uniform(-.05, .05)), ty=float(rs.uniform(-.05, .05)), tz=float(rs.uniform(-.2, .2))),
                           euler_angles=dict(yaw=float(rs.uniform(-.1, .1)), pitch=float(rs.uniform(-.1, .1)), roll=float(rs.uniform(-.1, .1))),
                           fov=float(2 * np.arctan(min(W, H) / 2 / max(Hc, Wc)) * rs.uniform(0.9, 1.1)), h_ratio=1.0, w_ratio=1.0)}
         for i in range(so_luot)]
    json.dump(L, open(os.path.join(out, 'logs', 'json', f'{ten}_gia.json'), 'w'))
    json.dump({ten: dict(original_score=0, initial_score=0.1, final_score=0.5, e_time=1.0, best_id=best)},
              open(os.path.join(out, 'logs', f'lr-0.01_inter-{so_luot}_wmask-10.0_cmaes_gia_{ten}.json'), 'w'))
    for sub in ('optimized', 'init'):
        cv2.imwrite(os.path.join(out, sub, f'{ten}.png'), inp)
    os.makedirs(os.path.join(data_dir, 'dpt_depth'), exist_ok=True)
    cv2.imwrite(os.path.join(data_dir, 'dpt_depth', f'{ten}.png'), np.full((Hc, Wc), 20000, np.uint16))
    return 0
