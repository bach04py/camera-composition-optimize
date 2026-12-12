"""So khớp với code notebook cũ (pipeline_dap_an v5), cùng mô hình giả, cùng đầu vào.

Thư viện phải cho RA ĐÚNG số cũ: nới khung, chiếu lại, các hàm điểm, góc chọn của
đề xuất / sai kiểu / gộp hàm / không phân loại / Uchida. Lệch ở đây = thư viện đã đổi hành vi.
"""
import os
import numpy as np
import pytest
from bocuc.cauhinh import CH
from bocuc import timgoc as tg, hinhhoc as hh, danhgia as dg, diem
from conftest import u2_gia, moge_gia, ven_gia, anh_chu_the

D = os.path.join(os.path.dirname(__file__), 'code_cu')


@pytest.fixture(scope='module')
def cu():
    import cv2, torch, torch.nn as nn, torchvision
    g = dict(os=os, torch=torch, nn=nn, torchvision=torchvision)
    c3 = open(f'{D}/c03_co.txt').read().replace("MODE = 'smoke'", "MODE = 'smoke'")
    c3 = c3.replace("WORK = '/kaggle/working' if os.path.isdir('/kaggle/working') else '.'", "WORK = '/tmp/_cu'")
    exec('import os\n' + c3, g)
    exec(open(f'{D}/c05_co.txt').read(), g)
    def maps(rgb):
        U = u2_gia(rgb); W = (1 - g['W_SR']) * U + g['W_SR'] * U
        return U, (W / (W.max() + 1e-8)).astype(np.float32)
    g.update(maps=maps, moge=moge_gia, pip=lambda *a: None)
    c7 = open(f'{D}/c07_co.txt').read(); exec(c7[c7.index('def centroid'):], g)
    exec(open(f'{D}/c08_co.txt').read(), g)
    exec(open(f'{D}/c09_co.txt').read().replace('if OUTPAINT:', 'if False:'), g)
    g['ven_score'] = ven_gia
    exec(open(f'{D}/c11_co.txt').read(), g)
    return g


def maps_moi(rgb):
    # thư viện dùng saliency.maps (U2Net giả + spectral residual); code cũ trong `cu` dùng U thay SR.
    # Để so khớp phần HÌNH HỌC + TÌM GÓC, đưa cùng bản đồ vào cả hai.
    U = u2_gia(rgb); W = (1 - CH.W_SR) * U + CH.W_SR * U
    return U, (W / (W.max() + 1e-8)).astype(np.float32)


def hai_canh(cu, cx, cy):
    img = anh_chu_the(cx=cx, cy=cy)
    rgb = cu['resize_long'](img, cu['CAP_SIDE'])
    e_cu = cu['extend'](rgb, 0); e_moi = hh.extend(rgb)
    assert np.array_equal(e_cu[0], e_moi[0]) and np.array_equal(e_cu[1], e_moi[1]) and e_cu[2:] == e_moi[2:]
    rgb_e, Fk, px, py = e_moi
    U, W = maps_moi(rgb_e); P, m, K = moge_gia(rgb_e)
    sc_cu = cu['make_scene'](rgb_e, [U, W, Fk], P, m, K, cu['SEARCH_SIDE'], pad=(px, py)); sc_cu['LP'] = []
    sc_moi = hh.make_scene(rgb_e, [U, W, Fk], P, m, K, CH.SEARCH_SIDE, pad=(px, py))
    return sc_cu, sc_moi


@pytest.mark.parametrize('cx,cy', [(0.62, 0.5), (0.5, 0.40), (0.3, 0.6)])
def test_chieu_lai_va_diem_trung_khop(cu, cx, cy):
    sc_cu, sc_moi = hai_canh(cu, cx, cy)
    for k in ['Ho', 'Wo', 'px', 'py', 'fx', 'fy', 'cxo', 'cyo', 'dmed', 'Usum0']:
        assert np.isclose(sc_cu[k], sc_moi[k]), k
    for a in [(0, 0, 0), (5, -3, 0), (-9, 6, 0), (3, 0, 0.1)]:
        assert np.array_equal(cu['reproject'](sc_cu, *a), hh.reproject(sc_moi, *a)), a
    vc, vm = cu['View'](sc_cu), tg.View(sc_moi)
    for x in [np.zeros(4), np.array([.4, -.3, 0, 0]), np.array([-.7, .2, .5, 0])]:
        a, b = vc(x), vm(x)
        for k in ['hole', 'fake', 'keep', 'd3', 'thirds', 'center', 'balance', 'symmetry']:
            assert np.isclose(a[k], b[k]), k


@pytest.mark.parametrize('cx,cy', [(0.62, 0.5), (0.5, 0.40)])
def test_goc_chon_trung_khop(cu, cx, cy):
    for k in ['GRID', 'COBYLA_ITERS', 'HOLE_MAX', 'FAKE_MAX', 'KEEP_MIN', 'LAMBDA_KEEP', 'YAW_MAX', 'PITCH_MAX', 'TX_MAX']:
        assert getattr(CH, k) == cu[k], k
    sc_cu, sc_moi = hai_canh(cu, cx, cy)
    for g in ['rot', 'cen', 'bal']:
        vc, vm = cu['View'](sc_cu), tg.View(sc_moi)
        a = cu['search'](vc, g, lambda c: cu['gscore'](c, g), False)
        b = tg.de_xuat(vm, g)
        assert np.allclose(a, b), (g, a, b)
        mu = None
        Gv = [vc(x_, True)['ven'] for x_ in cu['grid_points'](g)]; mu, sg = np.mean(Gv), np.std(Gv) + 1e-6
        a = cu['search'](vc, g, lambda c: (c['ven'] - mu) / sg, True)
        assert np.allclose(a, tg.uchida(vm, g)), ('uchida', g)
    vc, vm = cu['View'](sc_cu), tg.View(sc_moi)
    assert np.allclose(cu['search'](vc, 'all', lambda c: cu['gscore'](c, 'all'), False), tg.khong_phan_loai(vm))
