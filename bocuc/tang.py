"""Giao thức Bảng 2 của Tang et al. (CVPR 2026, arXiv 2602.20363), mục 4.3, thu nhỏ để chạy trên Kaggle.

  - Cảnh DL3DV nhiều góc. Ảnh vào thưa: 2 khung theo chỉ số đánh giá của DepthSplat
    (assets/dl3dv_start_0_distance_50_ctx_2v_video_0_50.json -> "context": [0, 49]).
  - Phương pháp MỘT ảnh: "treat each sparse input view as an anchor, around which we obtain a candidate
    based on their suggestions. The best of the N candidates is kept."
  - Uchida†: "fixing their crop sizes to the input resolution and mapping their outpainted suggestions
    to real viewpoints".
  - Chấm: VEN và SAMPNet trên ảnh pseudo-GT dựng từ bản tái tạo dày (ở đây 3DGS, bocuc.canh3d).

Module này gom phần dùng lại: chọn cảnh, tải DL3DV, đọc kết quả Uchida, chạy các nhánh của pipeline
mình trên một khung neo, chấm điểm, bảng tổng hợp.
"""
import glob
import json
import os
import zipfile

import numpy as np
import pandas as pd
import cv2

from . import tuthe

URL_CHI_SO = ('https://raw.githubusercontent.com/cvg/depthsplat/main/assets/'
              'dl3dv_start_0_distance_50_ctx_2v_video_0_50.json')
URL_DS_DL3DV = 'https://raw.githubusercontent.com/DL3DV-10K/Dataset/main/cache/DL3DV-valid.csv'
REPO_480P = 'DL3DV/DL3DV-ALL-480P'
REPO_COLMAP = 'DL3DV/DL3DV-ALL-ColmapCache'

NHANH_DE_XUAT = {'đề xuất · không phân loại': 'all', 'đề xuất · rot': 'rot',
                 'đề xuất · cen': 'cen', 'đề xuất · bal': 'bal'}
UCHIDA = 'Uchida†'
DUNG_YEN = 'ảnh vào (đứng yên)'


# ---------------------------------------------------------------- chọn và tải cảnh
def chon_canh(chi_so, ds_csv, n, seed=0):
    """Cảnh có trong cả bộ chỉ số DepthSplat (benchmark DL3DV) và DL3DV-10K (để tải bản 480P).
    Trả DataFrame [hash, batch, context]. Thứ tự ngẫu nhiên cố định theo seed."""
    J = json.load(open(chi_so)) if isinstance(chi_so, str) else chi_so
    D = pd.read_csv(ds_csv) if isinstance(ds_csv, str) else ds_csv
    D = D[D['hash'].isin(J)].copy()
    D['context'] = [J[h]['context'] for h in D['hash']]
    return D.sample(frac=1.0, random_state=seed).head(n)[['hash', 'batch', 'context']].reset_index(drop=True)


def tai_canh(h, batch, thu_muc, token=None, repo=REPO_480P, log=print):
    """Tải {batch}/{hash}.zip từ Hugging Face (bộ cần đồng ý điều khoản) rồi giải nén vào thu_muc/hash."""
    from huggingface_hub import hf_hub_download
    dich = os.path.join(thu_muc, h)
    if os.path.isdir(dich) and glob.glob(os.path.join(dich, '**', '*.png'), recursive=True):
        return dich
    z = hf_hub_download(repo_id=repo, repo_type='dataset', filename=f'{batch}/{h}.zip', token=token,
                        local_dir=os.path.join(thu_muc, '_zip'))
    with zipfile.ZipFile(z) as zf:
        zf.extractall(dich)
    os.remove(z)
    log(f'  tải {h[:10]} ({repo.split("/")[-1]}) -> {dich}')
    return dich


def cay_thu_muc(d, sau=3, toi_da=40):
    """In cấu trúc thư mục để biết bộ zip chứa gì (lần đầu)."""
    out = []
    for r, ds, fs in os.walk(d):
        lv = r[len(d):].count(os.sep)
        if lv > sau:
            continue
        anh = [f for f in fs if f.lower().endswith(('.png', '.jpg'))]
        khac = [f for f in fs if f not in anh]
        out.append('  ' * lv + os.path.basename(r) + f'/  ({len(anh)} ảnh) ' + ' '.join(sorted(khac)[:8]))
        if len(out) >= toi_da:
            break
    return '\n'.join(out)


# ---------------------------------------------------------------- Uchida†: đọc kết quả của repo
def doc_uchida(thu_muc_data, ten, W, H, pad):
    """Đọc log của repo 3DViewOpt cho ảnh `ten` -> đề xuất (bocuc.tuthe) + ảnh repo tự dựng.

    Tư thế tốt nhất = lượt best_id trong logs/json. Thang độ sâu = trung vị độ sâu DPT của repo
    (1 / max(disparity, 0,01), sau lọc trung vị 5×5 như core/data.py) trên vùng ảnh thật của canvas.
    """
    from scipy.ndimage import median_filter
    out = os.path.join(thu_muc_data, 'output')
    kq = {}
    for f in glob.glob(os.path.join(out, 'logs', 'lr-*.json')):
        kq.update(json.load(open(f)))
    if ten not in kq:
        return None
    best = int(kq[ten]['best_id'])
    fs = sorted(glob.glob(os.path.join(out, 'logs', 'json', f'{ten}_*.json')))
    L = json.load(open(fs[-1]))
    r = [v for d in L for k, v in d.items() if k == f'iter{best}'][0]
    p = dict(yaw=r['euler_angles']['yaw'], pitch=r['euler_angles']['pitch'], roll=r['euler_angles']['roll'],
             tx=r['trans']['tx'], ty=r['trans']['ty'], tz=r['trans']['tz'], fov=r['fov'])
    disp = cv2.imread(os.path.join(thu_muc_data, 'dpt_depth', f'{ten}.png'), cv2.IMREAD_UNCHANGED) / 65535.
    dep = 1. / np.maximum(median_filter(disp, size=5), 1e-2)
    Hc, Wc = dep.shape
    z = dep[pad:pad + H, pad:pad + W]
    de = tuthe.tu_uchida(p, W, H, f_c=max(Hc, Wc), z_med=float(np.median(z)))
    anh = lambda d: cv2.cvtColor(cv2.imread(os.path.join(out, d, f'{ten}.png')), cv2.COLOR_BGR2RGB)
    return dict(de=de, p=p, ven_repo=float(kq[ten]['final_score']), ven_repo0=float(kq[ten]['initial_score']),
                e_time=float(kq[ten]['e_time']), so_luot=len(L), xem=anh('optimized'), xem0=anh('init'))


# ---------------------------------------------------------------- pipeline mình trên một khung neo
def chay_de_xuat(rgb, nhanh=None, log=None):
    """Mọi nhánh của pipeline đề xuất trên ảnh neo `rgb`. Trả {nhánh: dict(de, x, xem, va, thoi_gian)}.

    'all' (không phân loại) cần CH.METRIC_SCALE đã tính (timgoc.tinh_thang) trước.
    """
    import time
    from . import danhgia as dg, timgoc as tg
    from .hinhhoc import anh_xem_truoc
    nhanh = nhanh or NHANH_DE_XUAT
    t0 = time.time()
    sc = dg.dung_canh(rgb, np.zeros(rgb.shape[:2], np.float32), noi=True)
    view = tg.View(sc); t_canh = time.time() - t0
    out = {}
    for ten, g in nhanh.items():
        t1 = time.time()
        x = tg.khong_phan_loai(view) if g == 'all' else tg.de_xuat(view, g)
        xem, va = anh_xem_truoc(sc, view(x)['src'])
        out[ten] = dict(de=tuthe.tu_bocuc(x, sc), x=x, xem=xem, va=va, thoi_gian=t_canh + time.time() - t1)
    xem, va = anh_xem_truoc(sc, view(np.zeros(4))['src'])
    out['_canh'] = dict(sc=sc, xem0=xem)
    return out


# ---------------------------------------------------------------- chấm và so khớp
def cham(rgb, ven_fn, samp_fn):
    return dict(ven=float(ven_fn(rgb)), samp=float(samp_fn(rgb)))


def ncc(a, b, m=None, side=96):
    """Tương quan chuẩn hoá ảnh xám (thu nhỏ). Đo ảnh phương pháp tự dựng có giống pseudo-GT ở tư thế đã quy đổi."""
    g = lambda x: cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (side, max(8, round(side * x.shape[0] / x.shape[1]))),
                             interpolation=cv2.INTER_AREA).astype(np.float32)
    A, B = g(a), g(b)
    k = np.ones_like(A, bool) if m is None else cv2.resize(m.astype(np.uint8), A.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    if k.sum() < 20:
        return np.nan
    A, B = A[k] - A[k].mean(), B[k] - B[k].mean()
    return float((A * B).sum() / (np.sqrt((A * A).sum() * (B * B).sum()) + 1e-6))


def bang_tang(DF, nhanh, do='ven', che_do='anh'):
    """Bảng kiểu Tang: mỗi cảnh giữ ứng viên tốt nhất trong các khung neo ("best of N"), rồi trung bình.
    Kèm cột trung bình mọi khung neo (không chọn), và tỉ lệ cảnh thắng Uchida†."""
    d = DF[DF.che_do.isin([che_do, '-'])]
    tot = d.groupby(['canh', 'nhanh'])[do].max().unstack()
    tb = d.groupby(['canh', 'nhanh'])[do].mean().unstack()
    cols = [c for c in nhanh if c in tot]
    t = pd.DataFrame({f'{do} (tốt nhất / cảnh)': tot[cols].mean(), f'{do} (TB khung neo)': tb[cols].mean()})
    if UCHIDA in tot:
        t['thắng Uchida† (% cảnh)'] = [100 * float((tot[c] > tot[UCHIDA]).mean()) if c != UCHIDA else np.nan for c in cols]
    return t.round(3)


def wilcoxon_canh(DF, a, b, do='ven', che_do='anh', alternative='greater'):
    from scipy.stats import wilcoxon
    d = DF[DF.che_do.isin([che_do, '-'])]
    tot = d.groupby(['canh', 'nhanh'])[do].max().unstack()
    if a not in tot or b not in tot:
        return dict(n=0, p=np.nan, delta=np.nan)
    x = (tot[a] - tot[b]).dropna()
    if len(x) < 5 or not np.any(x != 0):
        return dict(n=len(x), p=np.nan, delta=float(x.mean()) if len(x) else np.nan)
    return dict(n=len(x), p=float(wilcoxon(x, alternative=alternative).pvalue), delta=float(x.mean()))
