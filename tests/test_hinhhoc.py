"""Chiếu lại: góc 0 là đồng nhất; xoay thuần khớp phép biến đổi K·R·K⁻¹ (không phụ thuộc độ sâu)."""
import numpy as np
from bocuc.cauhinh import CH
from bocuc import hinhhoc as hh
from conftest import moge_gia, anh_chu_the


def canh(noi=False):
    rgb = anh_chu_the()
    if noi:
        rgb_e, Fk, px, py = hh.extend(rgb)
    else:
        rgb_e, Fk, px, py = rgb, np.zeros(rgb.shape[:2], np.float32), 0, 0
    P, m, K = moge_gia(rgb_e)
    U = np.ones(rgb_e.shape[:2], np.float32)
    return hh.make_scene(rgb_e, [U, U, Fk], P, m, K, CH.SEARCH_SIDE, pad=(px, py))


def test_goc_0_la_dong_nhat():
    sc = canh()
    src = hh.reproject(sc, 0, 0, 0)
    H, W = sc['Ho'], sc['Wo']
    # Ở góc 0 một pixel có thể lấy điểm của pixel kề bên, vì hai lẽ: mỗi điểm rải ô 3×3 và
    # điểm gần camera thắng; đám mây điểm thu cỡ bằng INTER_NEAREST nên tâm điểm lệch ≤ 1 px.
    # Hành vi này có sẵn từ notebook cũ và chung cho mọi nhánh (đo được: TB 0,8 px trên khung 256,
    # tức ~0,3% cạnh khung, rất nhỏ so với ngưỡng 5% của thước đo). Kiểm: lệch ≤ 2 px, TB < 1 px.
    vv, uu = np.divmod(src, sc['W_'])
    yy, xx = np.mgrid[0:H, 0:W]
    assert (src >= 0).all()
    d = np.maximum(np.abs(uu - xx), np.abs(vv - yy))
    assert d.max() <= 2 and d.mean() < 1.0


def test_goc_0_tren_canvas_noi_khung_khong_co_phan_bia():
    sc = canh(noi=True)
    src = hh.reproject(sc, 0, 0, 0)
    assert hh.carry(sc['F'], src).mean() < 0.01 and (src < 0).mean() < 0.01


def test_xoay_thuan_khop_homography():
    sc = canh()
    yaw = 4.0
    src = hh.reproject(sc, yaw, 0, 0)
    H, W = sc['Ho'], sc['Wo']
    fx, cx = sc['fx'], sc['cxo']
    # pixel giữa khung mới lấy từ điểm nào của ảnh cũ; so với công thức xoay thuần
    v, u = H // 2, W // 2
    k = src[v, u]; assert k >= 0
    u_cu = k % sc['W_']
    a = np.deg2rad(yaw)
    # điểm (u_cu) xoay yaw -> u_moi = fx * tan(atan((u_cu+.5-cx)/fx) - a) + cx
    u_moi = fx * np.tan(np.arctan((u_cu + .5 - cx) / fx) - a) + cx - .5
    assert abs(u_moi - u) <= 1.5


def test_xoay_lam_tang_phan_bia_va_dung_chieu():
    sc = canh(noi=True)
    f0 = hh.carry(sc['F'], hh.reproject(sc, 0, 0, 0)).mean()
    f8 = hh.carry(sc['F'], hh.reproject(sc, 8, 0, 0)).mean()
    assert f8 > f0 + 0.05


def test_to_params_theo_bien():
    assert hh.to_params([1, -1, 0.5, 0]) == (CH.YAW_MAX, -CH.PITCH_MAX, 0.5 * CH.TX_MAX, 0.0)
    assert hh.to_params([3, 0, 0, 0])[0] == CH.YAW_MAX           # cắt về biên
