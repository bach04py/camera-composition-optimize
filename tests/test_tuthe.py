"""Quy đổi tư thế: phải tái hiện ĐÚNG ảnh mà mỗi phương pháp tự dựng ra.

- bocuc: so `hinhhoc.reproject` với phép chiếu pinhole ở tư thế (R, t) mà `tu_bocuc` trả về.
- Uchida: so renderer pytorch3d của repo 3DViewOpt (FoVPerspectiveCameras + lật hai chiều)
  với phép chiếu pinhole ở tư thế mà `tu_uchida` trả về. Bỏ qua nếu không có pytorch3d.
"""
import numpy as np
import pytest
from bocuc import tuthe as tt
from bocuc.hinhhoc import make_scene, reproject, rot, to_params


def test_tach_goc_nguoc_cua_rot():
    rs = np.random.RandomState(0)
    for _ in range(50):
        a, b, c = rs.uniform(-40, 40, 3)
        assert np.allclose(tt.tach_goc(rot(a, b, c)), (a, b, c), atol=1e-6)


def _canh(pad=0, H0=60, W0=80):
    vv, uu = np.mgrid[0:H0, 0:W0].astype(np.float32)
    fx = 0.9                                   # tiêu cự chuẩn hoá theo chiều rộng
    Kk = np.array([[fx, 0, 0.5], [0, fx * W0 / H0, 0.5], [0, 0, 1]], np.float32)
    z = 3.0 + 0.6 * np.sin(uu / 9.0) + 0.4 * (vv / H0)
    X = (uu + 0.5 - 0.5 * W0) / (fx * W0) * z; Y = (vv + 0.5 - 0.5 * H0) / (Kk[1, 1] * H0) * z
    P = np.stack([X, Y, z], -1).astype(np.float32)
    rgb = np.zeros((H0, W0, 3), np.uint8); U = np.ones((H0, W0), np.float32)
    return make_scene(rgb, [U, U], P, np.ones((H0, W0), bool), Kk, max(H0, W0), pad=(pad, pad))


@pytest.mark.parametrize('pad', [0, 10])
@pytest.mark.parametrize('x', [(0.6, 0.0, 0.0, 0.0), (0.0, -0.7, 0.0, 0.0), (0.4, 0.5, 0.6, 0.0),
                               (-0.5, 0.3, -0.4, 0.8)])
def test_bocuc_khop_reproject(pad, x):
    from bocuc.cauhinh import CH
    CH.SPLAT_RADIUS = 0          # không rải 3×3: so đúng điểm chiếu (rải ô làm lệch ~1 px, xem README)
    sc = _canh(pad)
    src = reproject(sc, *to_params(np.array(x)))
    de = tt.tu_bocuc(np.array(x), sc)
    mine = tt.chieu_diem(sc['Pf'], de['R'], de['t'], sc['fx'], sc['Wo'], sc['Ho'], sc['cxo'], sc['cyo'])
    both = (src >= 0) & (mine >= 0)
    assert both.mean() > 0.5
    ua, va = src[both] % sc['W_'], src[both] // sc['W_']
    ub, vb = mine[both] % sc['W_'], mine[both] // sc['W_']
    assert np.mean(np.hypot(ua - ub, va - vb)) < 1.0      # cùng điểm nguồn, sai số < 1 px
    # và phải khác hẳn khi đảo dấu góc
    de2 = dict(de, R=de['R'].T)
    wrong = tt.chieu_diem(sc['Pf'], de2['R'], de2['t'], sc['fx'], sc['Wo'], sc['Ho'], sc['cxo'], sc['cyo'])
    b2 = (src >= 0) & (wrong >= 0)
    if abs(x[0]) + abs(x[1]) + abs(x[3]) > 0 and b2.any():
        d2 = np.mean(np.hypot(src[b2] % sc['W_'] - wrong[b2] % sc['W_'], src[b2] // sc['W_'] - wrong[b2] // sc['W_']))
        assert d2 > 3.0


def test_tuong_doi_that_dung_yen_va_thang():
    # f_m = 200 px trên khung rộng 100 -> tiêu cự chuẩn hoá 2,0
    de = dict(R=rot(10, -5, 3), t=np.array([0.2, 0.0, 0.1]), f_m=200.0, zoom=1.0, W=100, H=60, z_med=2.0)
    R, t = tt.tuong_doi_that(de, 2.0, 4.0, 'anh')          # cùng tiêu cự chuẩn hoá: 'anh' = 'goc'
    R2, t2 = tt.tuong_doi_that(de, 2.0, 4.0, 'goc')
    assert np.allclose(R, R2) and np.allclose(t, t2) and np.allclose(t2, de['t'] * 2)
    R3, _ = tt.tuong_doi_that(de, 1.0, 4.0, 'anh')          # tiêu cự thật ngắn hơn -> góc thật lớn hơn
    y, p, r = tt.tach_goc(R3)
    assert y > 10 and p < -5 and abs(r - 3) < 1e-6
    assert np.isclose(np.tan(np.deg2rad(y)) * 1.0, np.tan(np.deg2rad(10)) * 2.0)


def test_khung_khac_co_cung_tieu_cu_chuan_hoa():
    """Khung của pipeline (256 px) và khung cảnh thật (448 px) khác cỡ: chỉ tỉ số f/W quyết định góc."""
    de = dict(R=rot(8, 4, 0), t=np.zeros(3), f_m=256 * 0.9, zoom=1.0, W=256, H=144, z_med=1.0)
    K = np.array([[448 * 0.9, 0, 224], [0, 448 * 0.9, 126], [0, 0, 1.0]])
    c2, _ = tt.sang_canh(de, np.eye(4), K, 448, 1.0, 'anh')
    assert np.allclose(tt.tach_goc(c2[:3, :3]), (8, 4, 0), atol=1e-6)


def test_sang_canh_giu_khung_dung_yen():
    c2w = np.eye(4); c2w[:3, :3] = rot(30, 0, 0); c2w[:3, 3] = [1, 2, 3]
    K = np.array([[300, 0, 224], [0, 300, 126], [0, 0, 1.0]])
    c2, K2 = tt.sang_canh(tt.dung_yen(448, 252, 500.0, 2.0), c2w, K, 448, 5.0)
    assert np.allclose(c2, c2w) and np.allclose(K2, K)
    assert tt.goc_that(c2w, c2) == (0.0, 0.0)


# ---------------------------------------------------------------- Uchida: so với pytorch3d thật
p3d = pytest.importorskip('pytorch3d.renderer')


def _uchida_p3d(P, p, W, H):
    """Đúng cách repo dựng ảnh: FoVPerspectiveCameras(R, T, fov, aspect 1) + rasterize + lật hai chiều."""
    import torch
    from pytorch3d.structures import Pointclouds
    R = torch.tensor(tt.R_uchida(p['yaw'], p['pitch'], p['roll']), dtype=torch.float32)[None]
    T = torch.tensor([[p['tx'], p['ty'], p['tz']]], dtype=torch.float32)
    cam = p3d.FoVPerspectiveCameras(R=R, T=T, fov=float(p['fov']), degrees=False, aspect_ratio=1,
                                    znear=0.01, zfar=1000)
    rs = p3d.PointsRasterizationSettings(image_size=(H, W), radius=0.02, points_per_pixel=1)
    fr = p3d.PointsRasterizer(cameras=cam, raster_settings=rs)(
        Pointclouds(points=[torch.tensor(P, dtype=torch.float32)]))
    return fr.idx[0, ..., 0].flip(dims=[0, 1]).numpy()


@pytest.mark.parametrize('p', [
    dict(yaw=0.0, pitch=0.0, roll=0.0, tx=0.0, ty=0.0, tz=0.0, fov=0.5),
    dict(yaw=0.0, pitch=0.0, roll=0.12, tx=0.0, ty=0.0, tz=0.0, fov=0.5),     # 'roll' của họ: quanh trục y
    dict(yaw=0.0, pitch=-0.1, roll=0.0, tx=0.0, ty=0.0, tz=0.0, fov=0.45),
    dict(yaw=0.15, pitch=0.05, roll=-0.08, tx=0.05, ty=-0.04, tz=0.3, fov=0.55),
])
def test_uchida_khop_pytorch3d(p):
    W, H = 96, 64
    vv, uu = np.mgrid[0:440, 0:660].astype(np.float32)
    z = 4.0 + 0.8 * np.cos(uu / 80.0)
    P = np.stack([(uu - 330) / 220 * z, (vv - 220) / 220 * z, z], -1).reshape(-1, 3)
    a = _uchida_p3d(P, p, W, H)
    de = tt.tu_uchida(p, W, H, f_c=1.0, z_med=1.0)
    f = (min(W, H) / 2) / np.tan(p['fov'] / 2)
    b = tt.chieu_diem(P, de['R'], de['t'], f, W, H)
    both = (a >= 0) & (b >= 0)
    assert both.mean() > 0.8
    # cùng một điểm 3D (sai số chiếu < 1,5 px tính trên lưới điểm ~0,5 px)
    q = lambda i: (P[i] - de['t']) @ de['R']
    qa, qb = q(a[both]), q(b[both])
    pa = np.stack([f * qa[:, 0] / qa[:, 2], f * qa[:, 1] / qa[:, 2]], 1)
    pb = np.stack([f * qb[:, 0] / qb[:, 2], f * qb[:, 1] / qb[:, 2]], 1)
    assert np.median(np.linalg.norm(pa - pb, axis=1)) < 1.5
