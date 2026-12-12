"""Hàm điểm cấu trúc: giá trị tại đích, đơn điệu theo khoảng cách, đúng công thức."""
import numpy as np
from bocuc.cauhinh import CH, TP
from bocuc.diem import centroid, m_thirds, m_center, m_balance


def dot(H, W, x, y, r=3):
    S = np.zeros((H, W), np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    S[(xx + .5 - x * W) ** 2 + (yy + .5 - y * H) ** 2 <= r * r] = 1.0
    return S


def test_centroid_dung_vi_tri():
    c, t = centroid(dot(120, 160, 0.3, 0.7))
    assert t > 0 and np.allclose(c, [0.3, 0.7], atol=0.01)


def test_thirds_bang_1_tai_giao_diem():
    for x, y in TP:
        assert m_thirds(dot(180, 240, x, y)) > 0.99


def test_thirds_dung_cong_thuc():
    d = 0.12
    v = m_thirds(dot(300, 300, 1 / 3 + d, 1 / 3))
    assert abs(v - np.exp(-(d / CH.SIG_THIRDS) ** 2)) < 0.02


def test_thirds_giam_khi_xa_dan():
    v = [m_thirds(dot(200, 200, 1 / 3 + d, 1 / 3)) for d in (0, 0.05, 0.10, 0.15)]
    assert all(a > b for a, b in zip(v, v[1:]))


def test_center_bang_1_tai_tam_va_doi_xung():
    assert m_center(dot(200, 200, 0.5, 0.5)) > 0.99
    assert abs(m_center(dot(200, 200, 0.4, 0.5)) - m_center(dot(200, 200, 0.6, 0.5))) < 1e-3


def test_sigma_doi_thi_diem_doi():
    S = dot(200, 200, 0.6, 0.5)
    a = m_center(S); CH.SIG_CENTER = 0.06; b = m_center(S)
    assert b < a


def test_balance_hai_khoi_doi_xung_cao_hon_lech():
    can = dot(100, 200, 0.3, 0.5, 8) + dot(100, 200, 0.7, 0.5, 8)
    lech = dot(100, 200, 0.2, 0.5, 8) + dot(100, 200, 0.45, 0.5, 8)
    assert m_balance(can, can) > 0.95 and m_balance(lech, lech) < m_balance(can, can)


def test_balance_mot_khoi_bi_chia_doi():
    assert m_balance(dot(100, 200, 0.5, 0.5, 8), dot(100, 200, 0.5, 0.5, 8)) <= 0.5 + 1e-6
