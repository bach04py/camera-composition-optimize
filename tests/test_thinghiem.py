"""Hai thí nghiệm chạy được đầu cuối trên ảnh tổng hợp.

Với U2Net giả, viền TELEA có chút saliency (khác màu nền) nên V2 có thể đổi góc nhẹ;
kiểm tra ở đây là V2 xoá đúng saliency vùng bịa và kết quả vị trí gần như không đổi.
"""
import numpy as np
import pandas as pd
from bocuc import thinghiem as th, danhgia as dg
from conftest import anh_chu_the


def anh_vao(g='cen', cx=0.62, cy=0.5):
    img = anh_chu_the(cx=cx, cy=cy)
    return dict(id='gia/1', g=g, mag=0.2, huong='phải', inp=img,
                Rin=dg.tham_chieu(img, g)[0], s_t=np.array([0.5, 0.5]), gt=img)


def test_benchmark2_du_nhanh_va_cot():
    rows, anh = th.chay_dap_an(anh_vao(), np.random.RandomState(0))
    DF = th.them_cot(pd.DataFrame(rows))
    assert set(DF.nhanh) == set(th.NHANH_DAP_AN)
    t = th.bang(DF, th.NHANH_DAP_AN)
    assert t.loc['đề xuất', 'sai số theo luật %'] < t.loc['đứng yên', 'sai số theo luật %']


def test_benchmark1_ba_bien_the():
    rows, anh = th.chay_phan_bia(anh_vao())
    DF = pd.DataFrame(rows)
    assert set(DF.bien) == set(th.BIEN_THE)
    a = DF[(DF.bien == 'V0 bình thường') & (DF.nhanh == 'đề xuất')].iloc[0]
    b = DF[(DF.bien == 'V2 mù phần bịa') & (DF.nhanh == 'đề xuất')].iloc[0]
    assert abs(a.e_luat - b.e_luat) < 0.02


def test_mu_phan_bia_xoa_saliency_vung_bia():
    sc = dg.dung_canh(anh_vao()['inp'], anh_vao()['Rin'])
    s2 = th.mu_phan_bia(sc)
    m = sc['F'] > 0.5
    assert m.any() and s2['U'][m].max() == 0 and s2['W'][m].max() == 0
    assert np.array_equal(s2['U'][~m], sc['U'][~m])
