"""Tìm góc: tìm đúng hướng trên cảnh tổng hợp, tôn trọng ràng buộc, đúng số lần thử."""
import numpy as np
from bocuc.cauhinh import CH
from bocuc import timgoc as tg, danhgia as dg
from conftest import anh_chu_the


def view_cua(cx, cy, noi=True):
    img = anh_chu_the(cx=cx, cy=cy)
    R = np.zeros(img.shape[:2], np.float32)
    sc = dg.dung_canh(img, R, noi=noi)
    return tg.View(sc)


def test_center_keo_chu_the_ve_giua():
    v = view_cua(0.62, 0.5)
    x = tg.de_xuat(v, 'cen')
    c0, c1 = v(np.zeros(4)), v(x)
    assert c1['center'] > c0['center'] + 0.2
    assert tg.feasible(c1)


def test_thirds_dua_chu_the_len_giao_diem():
    v = view_cua(0.5, 0.40)
    x = tg.de_xuat(v, 'rot')
    assert v(x)['thirds'] > 0.9 and v(np.zeros(4))['thirds'] < 0.5


def test_khong_vuot_rang_buoc():
    CH.FAKE_MAX = 0.05
    v = view_cua(0.85, 0.5)
    x = tg.de_xuat(v, 'cen')
    c = v(x)
    assert c['fake'] <= 0.05 + 1e-9 and c['hole'] <= CH.HOLE_MAX + 1e-9


def test_so_lan_thu_toi_da():
    v = view_cua(0.6, 0.5); nk = []
    tg.search(v, 'cen', lambda c: tg.gscore(c, 'cen'), nhat_ky=nk)
    assert len(nk) <= CH.GRID[0] * CH.GRID[1] + CH.COBYLA_ITERS + 1


def test_uchida_chay_duoc_va_tra_goc_hop_le():
    v = view_cua(0.6, 0.5)
    x = tg.uchida(v, 'cen')
    assert tg.feasible(v(x)) and np.isfinite(v(x, True)['ven'])


def test_khong_phan_loai_dung_3_truc():
    v = view_cua(0.6, 0.5)
    pts = tg.grid_points('all')
    assert len(pts) == 3 ** 3 and all(p[3] == 0 for p in pts)
    tg.khong_phan_loai(v)
