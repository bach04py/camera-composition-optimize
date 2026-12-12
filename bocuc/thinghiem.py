"""Hai thí nghiệm chuẩn của luận văn, viết một lần để mọi notebook gọi lại.

  Benchmark 1 · `chay_phan_bia`: quyết định chọn góc có phụ thuộc phần bịa không
      V0 bình thường · V2 mù phần bịa · V1 không nới khung
  Benchmark 2 · `chay_dap_an`: trên ảnh có đáp án, đề xuất so với các nhánh đối chứng

Mỗi hàm nhận MỘT ảnh vào (dict từ danhgia.cac_anh_vao) và trả (các dòng kết quả, ảnh xem trước).
"""
import numpy as np
from .cauhinh import CH
from . import timgoc as tg
from . import danhgia as dg
from .hinhhoc import render, carry, anh_xem_truoc
from . import ven as _ven

SAI_KIEU = {'rot': 'cen', 'cen': 'rot', 'bal': 'rot'}
NHANH_DAP_AN = ['đề xuất', 'sai kiểu', 'gộp hàm (trục đúng kiểu)', 'không phân loại',
                'Uchida (VEN)', 'đứng yên', 'ngẫu nhiên']
NHANH_PHAN_BIA = ['đề xuất', 'Uchida (VEN)', 'đứng yên']
BIEN_THE = ['V0 bình thường', 'V2 mù phần bịa', 'V1 không nới khung']


# ---------------------------------------------------------------- công cụ cho Benchmark 1
def ven_tren_anh_mu(sc, src):
    """VEN chấm ảnh dựng, vùng không có trong ảnh vào (lỗ + viền bịa) tô màu trung bình phần thật."""
    im = render(sc, src, (0, 0, 0)).astype(np.float32)
    m = (src < 0) | (carry(sc['F'], src) > 0.5)
    im[m] = im[~m].mean(0) if (~m).any() else np.full(3, 127.0)
    return _ven.ven_score(im.astype(np.uint8))


def mu_phan_bia(sc):
    """Bản sao cảnh với saliency trong vùng bịa = 0; điểm 3D, ràng buộc, mốc keep giữ nguyên."""
    s2 = dict(sc); k = (sc['F'] <= 0.5).astype(np.float32)
    s2['U'], s2['W'] = sc['U'] * k, sc['W'] * k
    return s2


def _dong(av, B, L, view, x):
    r = dg.do_goc(view, x, av['s_t'], av['g'])
    return dict(id=av['id'], g=av['g'], mag=av['mag'], huong=av['huong'], bien=B, nhanh=L, **r)


# ---------------------------------------------------------------- Benchmark 1
def chay_phan_bia(av, chay_v1=True):
    sc0 = dg.dung_canh(av['inp'], av['Rin'], noi=True)
    canh = {'V0 bình thường': (tg.View(sc0), None),
            'V2 mù phần bịa': (tg.View(mu_phan_bia(sc0), ven_fn=ven_tren_anh_mu), None)}
    if chay_v1:
        canh['V1 không nới khung'] = (tg.View(dg.dung_canh(av['inp'], av['Rin'], noi=False)),
                                      CH.HOLE_MAX + CH.FAKE_MAX)
    rows, anh = [], {}
    for B, (view, hole_max) in canh.items():
        X = {'đề xuất': tg.de_xuat(view, av['g'], hole_max=hole_max),
             'Uchida (VEN)': tg.uchida(view, av['g'], hole_max=hole_max),
             'đứng yên': np.zeros(4)}
        for L, x in X.items():
            rows.append(_dong(av, B, L, view, x))
            if L != 'đứng yên':
                anh[(B, L)] = anh_xem_truoc(view.sc, view(x)['src']) + (x,)
    return rows, anh


# ---------------------------------------------------------------- Benchmark 2
def chay_dap_an(av, rs):
    g = av['g']
    sc = dg.dung_canh(av['inp'], av['Rin'], noi=True)
    view = tg.View(sc)
    CH.ACTIVE_G['all2'] = CH.ACTIVE_G[g]                 # gộp hàm nhưng đi đúng trục của kiểu
    gw = SAI_KIEU[g]
    X = {'đề xuất': tg.de_xuat(view, g),
         'sai kiểu': tg.search(view, gw, lambda c: tg.gscore(c, gw)),
         'gộp hàm (trục đúng kiểu)': tg.search(view, 'all2', lambda c: tg.gscore(c, 'all2')),
         'không phân loại': tg.khong_phan_loai(view),
         'Uchida (VEN)': tg.uchida(view, g),
         'đứng yên': np.zeros(4),
         'ngẫu nhiên': tg.ngau_nhien(view, g, rs)}
    rows, anh = [], {}
    for L in NHANH_DAP_AN:
        rows.append(_dong(av, '-', L, view, X[L]))
        anh[L] = anh_xem_truoc(sc, view(X[L])['src']) + (X[L],)
    anh['vào'] = anh_xem_truoc(sc, view(np.zeros(4))['src']) + (np.zeros(4),)
    return rows, anh


# ---------------------------------------------------------------- bảng tổng hợp
def them_cot(DF):
    """Cột dẫn xuất: đúng luật ≤3/5%, khớp ảnh gốc ≤5%, tốt hơn ảnh vào, mơ hồ (rot), đổi giao điểm."""
    from .cauhinh import TP
    DF = DF.copy()
    DF['e0_luat'] = [dg.sai_so_luat(r.g, r.px0, r.py0, r.sx, r.sy) for r in DF.itertuples()]
    DF['dung_luat3'] = (DF.e_luat <= 0.03).astype(float)
    DF['dung_luat5'] = (DF.e_luat <= 0.05).astype(float)
    DF['khop5'] = (DF.e <= 0.05).astype(float)
    DF['tot_hon'] = (DF.e_luat < DF.e0_luat - 0.005).astype(float)
    DF['mo_ho'] = [(dg.mo_ho(r.px0, r.py0, r.sx, r.sy) if r.g == 'rot' else False) for r in DF.itertuples()]
    DF['doi_diem'] = [(float(np.argmin(np.hypot(TP[:, 0] - r.px, TP[:, 1] - r.py))
                             != np.argmin(np.hypot(TP[:, 0] - r.sx, TP[:, 1] - r.sy))) if r.g == 'rot' else np.nan)
                      for r in DF.itertuples()]
    return DF


def bang(DF, thu_tu):
    t = DF.groupby('nhanh').agg(el=('e_luat', 'mean'), t3=('dung_luat3', 'mean'), t5=('dung_luat5', 'mean'),
                                ct=('tot_hon', 'mean'), e=('e', 'mean'), k5=('khop5', 'mean'),
                                fake=('fake', 'mean'), hole=('hole', 'mean'), mat=('mat_chu_the', 'mean'))
    t = (100 * t.reindex([l for l in thu_tu if l in t.index])).round(1)
    return t.rename(columns={'el': 'sai số theo luật %', 't3': 'đúng luật ≤3%', 't5': 'đúng luật ≤5%',
                             'ct': 'tốt hơn ảnh vào %', 'e': 'sai số so ảnh gốc %', 'k5': 'khớp ảnh gốc ≤5%',
                             'fake': 'phần bịa %', 'hole': 'lỗ %', 'mat': 'mất chủ thể %'})
