"""Giao thức đánh giá trên ảnh có đáp án biết trước (PICD, dời khung) và các thước đo.

Quy trình một ảnh vào:
  ảnh gốc PICD (đáp án) -> cửa sổ WIN giữ vị trí tương đối của chủ thể -> dời cửa sổ `mag`
  theo một hướng = ảnh vào -> pipeline chỉ thấy ảnh vào -> đo vị trí chủ thể trong ảnh ra.
Vị trí chủ thể tham chiếu = vùng U2Net ≥ 50% đỉnh của ẢNH GỐC, mang qua cùng đám mây điểm.
"""
import os
import numpy as np
import pandas as pd
from .cauhinh import CH, TP
from .anh import load_rgb, resize_long
from .saliency import maps
from .diem import centroid, measure
from .hinhhoc import extend, make_scene, gan_tham_chieu, carry, to_params
from .dosau import moge

DIRV = {'trái': (-1, 0), 'phải': (1, 0), 'lên': (0, -1), 'xuống': (0, 1)}
HUONG_MAC_DINH = {'rot': ['trái', 'phải', 'lên', 'xuống'], 'cen': ['trái', 'phải', 'lên', 'xuống'],
                  'bal': ['trái', 'phải']}
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


# ---------------------------------------------------------------- dữ liệu
def quet_picd(search_in=('/kaggle/input',)):
    """Quét PICD: nhãn kiểu = tên thư mục (CH.PICD_DIRS). Trả DataFrame id, path, ds, g_true."""
    found = {}
    for base in search_in:
        if not os.path.isdir(base):
            continue
        for r_, _, fs in os.walk(base):
            ims = [os.path.join(r_, f) for f in fs if f.lower().endswith(IMG_EXT)]
            if ims:
                found.setdefault(os.path.basename(r_), []).extend(ims)
    _map = {d: g for g, ds in CH.PICD_DIRS.items() for d in ds}
    _map.update({d: CH.G_OTHER for d in CH.PICD_OTHER})
    rows = [{'ds': d, 'id': f'{d}/{os.path.basename(p)}', 'path': p, 'g_true': g}
            for d, g in _map.items() for p in found.get(d, [])]
    assert rows, f'Không thấy ảnh PICD. Thư mục tìm được: {sorted(found)[:30]}'
    return pd.DataFrame(rows).drop_duplicates('path').reset_index(drop=True)


def tham_chieu(rgb, g):
    """(R, điểm đúng kiểu của ảnh). R = U2Net giữ phần ≥ 50% đỉnh (bal: mọi khối chính)."""
    U, W = maps(rgb)
    R = U * (U >= 0.5 * U.max())
    return R.astype(np.float32), measure(CH.GROUP_METRICS[g][0], U, W)


def chon_anh_goc(dfS, nhom, n_img, n_pool, top_q=0.5, long_o=800, seed=None, shard=(0, 1)):
    """Mỗi kiểu: lấy n_pool ảnh ngẫu nhiên, giữ nửa trên theo điểm đúng kiểu, lấy n_img ảnh điểm cao nhất."""
    seed = CH.SEED if seed is None else seed
    out = []
    for g in nhom:
        d = dfS[dfS.g_true == g].sample(min(n_pool, int((dfS.g_true == g).sum())), random_state=seed)
        ung = []
        for _, r in d.iterrows():
            rgb = load_rgb(r.path)
            if rgb is None or min(rgb.shape[:2]) < 300:
                continue
            rgb = resize_long(rgb, long_o); R, diem = tham_chieu(rgb, g); c, t = centroid(R)
            if t <= 0:
                continue
            ung.append({'id': r.id, 'path': r.path, 'g': g, 'diem': diem, 'sx': float(c[0]), 'sy': float(c[1])})
        u = pd.DataFrame(ung)
        u = u[u.diem >= u.diem.quantile(1 - top_q)].sort_values('diem', ascending=False).head(n_img)
        out += u.to_dict('records')
    return out[shard[0]::shard[1]]


def cac_anh_vao(rec, mags, huong, win=0.60, long_o=800, e0_min=0.6):
    """Sinh các ảnh vào từ một ảnh gốc. Yield dict hoặc (None, lý do) khi bỏ.

    Bỏ khi cửa sổ dời ra ngoài ảnh gốc, hoặc chủ thể lệch thật < e0_min × mag
    (chủ thể to bị khung cắt: dời khung mà tâm chủ thể gần như không đổi).
    """
    g = rec['g']; orig = resize_long(load_rgb(rec['path']), long_o); Rmap, _ = tham_chieu(orig, g)
    H0, W0 = orig.shape[:2]; ww, wh = int(win * W0), int(win * H0)
    gx, gy = rec['sx'] * (W0 - ww), rec['sy'] * (H0 - wh)
    s_t = np.array([rec['sx'], rec['sy']])
    for mag in mags:
        for hg in huong:
            dx, dy = DIRV[hg]
            ix, iy = int(round(gx + dx * mag * ww)), int(round(gy + dy * mag * wh))
            if ix < 0 or iy < 0 or ix + ww > W0 or iy + wh > H0:
                yield None, (rec['id'], mag, hg, 'ra ngoài ảnh gốc'); continue
            inp, Rin = orig[iy:iy + wh, ix:ix + ww], Rmap[iy:iy + wh, ix:ix + ww]
            p_, _ = centroid(Rin); e0 = float(np.linalg.norm(p_ - s_t))
            if e0 < e0_min * mag:
                yield None, (rec['id'], mag, hg, f'lệch thật {e0:.3f}'); continue
            yield dict(id=rec['id'], g=g, mag=mag, huong=hg, inp=inp, Rin=Rin, s_t=s_t,
                       gt=orig[int(gy):int(gy) + wh, int(gx):int(gx) + ww]), None


def dung_canh(inp, Rin, noi=True, op=None, seed=None):
    """Ảnh vào -> cảnh 3D để tìm góc. `noi=False` -> không nới khung (MoGe trên ảnh trơn).

    Cảnh mang thêm `R` (chủ thể tham chiếu) — CHỈ để đo, pipeline không đọc nó.
    """
    seed = CH.SEED if seed is None else seed
    rgb = resize_long(inp, CH.CAP_SIDE)
    if noi:
        rgb_e, Fk, px0, py0 = extend(rgb, op=op, seed=seed)
    else:
        rgb_e, Fk, px0, py0 = rgb, np.zeros(rgb.shape[:2], np.float32), 0, 0
    U, Wm = maps(rgb_e); P, mask, Kk = moge(rgb_e)
    sc = make_scene(rgb_e, [U, Wm, Fk], P, mask, Kk, CH.SEARCH_SIDE, pad=(px0, py0))
    return gan_tham_chieu(sc, Rin, (px0, py0), rgb_e.shape, rgb.shape)


# ---------------------------------------------------------------- thước đo
def d13(x, y):
    """Khoảng cách tới giao điểm 1/3 gần nhất."""
    return float(np.min(np.hypot(TP[:, 0] - x, TP[:, 1] - y)))


def sai_so_luat(g, px, py, sx, sy):
    """Thước đo CHÍNH. rot: tới giao điểm 1/3 bất kỳ; kiểu khác: tới vị trí trong ảnh gốc."""
    return d13(px, py) if g == 'rot' else float(np.hypot(px - sx, py - sy))


def mo_ho(px0, py0, sx, sy, bien=0.05):
    """rot: ảnh vào mơ hồ nếu giao điểm của ảnh gốc không gần chủ thể hơn hẳn (≥ bien) giao điểm khác."""
    d_ = np.hypot(TP[:, 0] - px0, TP[:, 1] - py0); o = int(np.argmin(np.hypot(TP[:, 0] - sx, TP[:, 1] - sy)))
    return bool(d_[o] - np.delete(d_, o).min() > -bien)


def do_goc(view, x, s_t, g):
    """Đo một góc đã chọn: vị trí chủ thể tham chiếu, sai số, lỗ, phần bịa, góc thật."""
    sc = view.sc; c = view(x); p, t = centroid(carry(sc['R'], c['src']))
    p0, _ = centroid(carry(sc['R'], view(np.zeros(4))['src']))
    yaw, pitch, tx, roll = to_params(x)
    e = 1.0 if t <= 1e-6 else float(np.linalg.norm(p - s_t))
    return dict(px=float(p[0]), py=float(p[1]), px0=float(p0[0]), py0=float(p0[1]),
                sx=float(s_t[0]), sy=float(s_t[1]), e=e,
                e0=float(np.linalg.norm(p0 - s_t)),
                e_luat=sai_so_luat(g, p[0], p[1], s_t[0], s_t[1]) if t > 1e-6 else 1.0,
                mat_chu_the=float(t <= 1e-6), hole=c['hole'], fake=c['fake'],
                yaw=yaw, pitch=pitch, tx=tx, roll=roll)


def wilcoxon_theo_anh(DF, cot, a, b, nhanh='nhanh', alternative='less'):
    """So nhánh a với b theo từng ảnh gốc (trung bình các ảnh vào của ảnh đó). Trả dict."""
    from scipy.stats import wilcoxon
    P = DF.groupby(['id', nhanh])[cot].mean().unstack()
    d = (P[a] - P[b]).dropna()
    p = wilcoxon(d, alternative=alternative).pvalue if len(d) >= 6 and np.any(d != 0) else np.nan
    return {'so sánh': f'{a} < {b}', 'thước đo': cot, 'n ảnh': len(d),
            'thắng %': float((d < 0).mean()) if len(d) else np.nan,
            'Δ (điểm %)': 100 * float(d.mean()) if len(d) else np.nan, 'p': p}
