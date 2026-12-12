"""Lời giải trực tiếp: công thức đúng hình học, và trên cảnh tổng hợp cho điểm cấu trúc ngang lời giải tìm kiếm."""
import numpy as np
import pytest
from bocuc import giaitich as gt, timgoc as tg, danhgia as dg
from bocuc.hinhhoc import reproject, to_params
from conftest import anh_chu_the


def view_cua(cx, cy):
    img = anh_chu_the(cx=cx, cy=cy)
    return tg.View(dg.dung_canh(img, np.zeros(img.shape[:2], np.float32)))


@pytest.mark.parametrize('c,t', [((0.62, 0.5), (0.5, 0.5)), ((0.5, 0.4), (1 / 3, 1 / 3)),
                                 ((0.3, 0.7), (2 / 3, 2 / 3)), ((0.55, 0.45), (1 / 3, 2 / 3))])
def test_cong_thuc_dua_dung_diem(c, t):
    sc = view_cua(0.5, 0.5).sc
    yaw, pitch = gt.goc_dua_diem(sc, np.array(c), np.array(t))
    assert np.allclose(gt.chieu_diem(sc, np.array(c), yaw, pitch), t, atol=1e-9)


def test_cong_thuc_khop_reproject():
    """Pixel đi tới đâu theo công thức = pixel đi tới đâu khi dựng lại thật (hinhhoc.reproject)."""
    from bocuc.cauhinh import CH
    CH.SPLAT_RADIUS = 0
    sc = view_cua(0.5, 0.5).sc
    c, t = np.array([0.6, 0.45]), np.array([0.5, 0.5])
    yaw, pitch = gt.goc_dua_diem(sc, c, t)
    src = reproject(sc, yaw, pitch, 0.0)
    # chỉ số điểm nguồn của pixel c trong khung ra ở góc 0
    u0 = int(c[0] * sc['Wo']) + sc['px']; v0 = int(c[1] * sc['Ho']) + sc['py']; i0 = v0 * sc['W_'] + u0
    vv, uu = np.nonzero(src == i0)
    assert len(uu) and abs(uu.mean() / sc['Wo'] - 0.5) < 2.0 / sc['Wo'] and abs(vv.mean() / sc['Ho'] - 0.5) < 2.0 / sc['Ho']


def test_cen_ngang_tim_kiem():
    v = view_cua(0.62, 0.5)
    r = gt.giai_tich(v, 'cen', lap=2)
    x_tk = tg.de_xuat(v, 'cen')
    assert r['so_lan_cham'] <= 4 and r['kha_thi'] and v(r['x'])['center'] >= v(x_tk)['center'] - 0.03


def test_rot_co_ve_bien_rang_buoc():
    """Giao điểm 1/3 gần nhất đòi phần bịa vượt trần: không co thì vi phạm, co về biên thì khả thi."""
    from bocuc.cauhinh import CH
    v = view_cua(0.5, 0.40)
    r0 = gt.giai_tich(v, 'rot', lap=2)
    r1 = gt.giai_tich(v, 'rot', lap=2, co_bien=True)
    assert not r0['kha_thi'] and v(r0['x'])['fake'] > CH.FAKE_MAX
    assert r1['kha_thi'] and r1['he_so_co'] < 1 and v(r1['x'])['thirds'] > v(np.zeros(4))['thirds'] + 0.3
    assert r1['so_lan_cham'] <= 1 + 2 + 1 + 6


def test_bal_khong_co_loi_giai_truc_tiep():
    with pytest.raises(ValueError):
        gt.giai_tich(view_cua(0.5, 0.5), 'bal')


def test_huong_dan_dung_chieu():
    """yaw > 0: cảnh trôi sang TRÁI trong khung = máy quay PHẢI; pitch > 0: cảnh trôi XUỐNG = máy ngẩng LÊN."""
    from bocuc.hinhhoc import huong_dan
    sc = view_cua(0.5, 0.5).sc
    assert gt.chieu_diem(sc, np.array([0.5, 0.5]), 5, 0)[0] < 0.5
    assert gt.chieu_diem(sc, np.array([0.5, 0.5]), 0, 5)[1] > 0.5
    assert huong_dan([5 / 12, 0, 0, 0]) == 'quay phải 5.0°'
    assert huong_dan([0, -0.5, 0, 0]) == 'cúi xuống 4.0°'
    assert huong_dan(np.zeros(4)) == 'giữ nguyên'
