"""Sinh hai notebook thí nghiệm mỏng, mọi logic gọi từ thư viện `bocuc`.

  bm1_phan_bia.ipynb  — Benchmark 1: quyết định chọn góc có phụ thuộc phần bịa không
  bm2_dap_an.ipynb    — Benchmark 2: ảnh có đáp án biết trước, đề xuất so với các nhánh
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import md, co, ghi, LAY_REPO, PHU_THUOC  # noqa: E402


CAI_DAT = r'''
MODE = 'smoke'                       # 'smoke' | 'full' — luôn chạy smoke trước
''' + LAY_REPO + PHU_THUOC + r'''
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
from bocuc import cauhinh, saliency, dosau, ven, timgoc as tg, danhgia as dg, thinghiem as th, gia
from bocuc.cauhinh import CH, TP
print(MODE, '· mô hình giả' if GIA else '')
'''

NAP_MO_HINH = r'''
if GIA:
    gia.dat_tat_ca()
else:
    saliency.nap_u2net(f'{WORK}/mo_hinh')
    dosau.nap_moge()
    ven.nap_ven()
'''

DU_LIEU = r'''
SEARCH_IN = ['/kaggle/input'] if not GIA else [os.environ.get('BOCUC_PICD', 'picd')]
dfS = dg.quet_picd(SEARCH_IN)
print('ảnh theo kiểu:', dfS.g_true.value_counts().to_dict())
CHON = dg.chon_anh_goc(dfS, NHOM, N_IMG, N_POOL, TOP_Q, LONG_O, shard=SHARD)
pd.DataFrame(CHON).to_csv(f'{OUT}/anh_goc_da_chon.csv', index=False)
print(f'{len(CHON)} ảnh gốc:', {g: sum(r["g"] == g for r in CHON) for g in NHOM})
'''

CHAY = r'''
MA = f'{bocuc.ma_phien_ban()}|{TEN_TN}|{MODE}'          # đổi thư viện hoặc cấu hình -> mã đổi -> chạy lại
if os.path.exists(CSV):
    _o = pd.read_csv(CSV); _o = _o[_o.ma == MA]
    ROWS = _o.to_dict('records'); DONE = set(zip(_o.id, _o.mag, _o.huong))
else:
    ROWS, DONE = [], set()
print(f'mã {MA} · đã có {len(DONE)} ảnh vào')
LUU, BO, t0, rs = [], [], time.time(), np.random.RandomState(CH.SEED + 7)
for rec in CHON:
    for av, bo in dg.cac_anh_vao(rec, MAGS, HUONG[rec['g']], WIN, LONG_O, E0_MIN):
        if av is None: BO.append(bo); continue
        if (av['id'], av['mag'], av['huong']) in DONE: continue
        t1 = time.time()
        rows, anh = CHAY_MOT(av, rs)
        ROWS += [dict(r, ma=MA) for r in rows]
        if sum(v['g'] == av['g'] for v in LUU) < N_VIDU and av['mag'] == max(MAGS):
            LUU.append(dict(id=av['id'], g=av['g'], huong=av['huong'], s_t=av['s_t'], gt=av['gt'], anh=anh))
        pd.DataFrame(ROWS).to_csv(CSV, index=False)
        print(f'  {av["g"]} {av["id"][-22:]:22s} {av["huong"]:5s} {av["mag"]:.0%} · '
              f'{time.time() - t1:.0f}s (tổng {(time.time() - t0) / 60:.1f} phút)')
print(f'{len(ROWS)} dòng · bỏ {len(BO)} ảnh vào:', BO[:12])
'''

ZIP = r'''
import zipfile
from IPython.display import FileLink, display
_z = f'{WORK}/{TEN_TN}_{MODE}_{time.strftime("%Y%m%d_%H%M")}.zip'
with zipfile.ZipFile(_z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for r_, _, fs in os.walk(OUT):
        for f_ in fs:
            if f_.endswith(('.csv', '.png', '.json')):
                zf.write(os.path.join(r_, f_), os.path.relpath(os.path.join(r_, f_), OUT))
print(_z, f'{os.path.getsize(_z) / 1e6:.1f} MB'); display(FileLink(os.path.relpath(_z, os.getcwd())))
'''

SO_KHOP = r'''
# ---- so khớp với CSV của lượt chạy trước (tuỳ chọn) ----
# Đặt đường dẫn CSV cũ (vd pl_full.csv của pipeline_dap_an v5, hoặc A_full.csv của phan_bia_A) để kiểm
# thư viện cho ra cùng số trên cùng ảnh vào. Lệch nhỏ do GPU là bình thường; lệch lớn = có thay đổi hành vi.
CSV_CU = None
if CSV_CU and os.path.exists(CSV_CU):
    cu = pd.read_csv(CSV_CU)
    if 'bien' not in cu: cu['bien'] = '-'
    k = ['id', 'mag', 'huong', 'bien', 'nhanh']
    J = DF.merge(cu[k + ['e', 'yaw', 'pitch']], on=k, suffixes=('', '_cu'))
    J['de'] = (J.e - J.e_cu).abs(); J['dgoc'] = np.hypot(J.yaw - J.yaw_cu, J.pitch - J.pitch_cu)
    print(f'{len(J)} dòng trùng · |Δ sai số| TB {100 * J.de.mean():.2f} điểm % · max {100 * J.de.max():.2f}'
          f' · |Δ góc| TB {J.dgoc.mean():.2f}° · max {J.dgoc.max():.2f}°')
    print(J.groupby('nhanh')[['de', 'dgoc']].mean().round(3))
'''


# ================================================================ Benchmark 2
BM2 = [
    md(r'''
# Benchmark 2 — ảnh có đáp án biết trước

Ảnh gốc PICD đúng kiểu = đáp án. Dời khung 10% / 20% = ảnh vào. Pipeline chỉ thấy ảnh vào.
Đo chủ thể trong ảnh ra nằm đâu.

- **Thước đo chính (đúng luật):** `rot` tới giao điểm 1/3 bất kỳ; `cen`, `bal` tới vị trí trong ảnh gốc.
- **Thước đo phụ:** khớp vị trí trong ảnh gốc.
- **Nhánh:** đề xuất · sai kiểu · gộp hàm (trục đúng kiểu) · không phân loại (3 trục) · Uchida (VEN) · đứng yên · ngẫu nhiên.
- Kiểm định: Wilcoxon một phía theo **ảnh gốc**.

Mọi logic nằm trong thư viện `bocuc` (dataset Kaggle). Notebook này chỉ có cấu hình, vòng chạy và phân tích.
Chạy `MODE = 'smoke'` trước.
'''),
    co(CAI_DAT),
    co(NAP_MO_HINH),
    md('## 1. Cấu hình thí nghiệm — chốt trước khi thấy số'),
    co(r'''
TEN_TN = 'bm2_dap_an'
cauhinh.dat_lai()
if MODE == 'smoke': cauhinh.smoke()
NHOM   = ['rot', 'cen', 'bal']
N_IMG  = 2 if MODE == 'smoke' else 12
N_POOL = 10 if MODE == 'smoke' else 60
TOP_Q, LONG_O, WIN, E0_MIN = 0.5, 800, 0.60, 0.6
MAGS   = [0.15] if MODE == 'smoke' else [0.10, 0.20]
HUONG  = dg.HUONG_MAC_DINH
N_VIDU = 3
SHARD  = (0, 1)                       # chia 2 tài khoản: (0, 2) và (1, 2)
P_NGUONG = 0.05
OUT = f'{WORK}/{TEN_TN}'; os.makedirs(f'{OUT}/hinh', exist_ok=True)
CSV = f'{OUT}/kq_{MODE}' + (f'_phan{SHARD[0]}of{SHARD[1]}' if SHARD[1] > 1 else '') + '.csv'
json.dump(cauhinh.ghi_ra(), open(f'{OUT}/cau_hinh.json', 'w'), ensure_ascii=False, indent=1, default=str)
CHAY_MOT = th.chay_dap_an
'''),
    md('## 2. Dữ liệu, thang đo cho nhánh "không phân loại", chọn ảnh gốc'),
    co(r'''
# Thang (phân vị 90 mỗi hàm) chỉ dùng cho nhánh gộp. Tính một lần, lưu JSON; lượt sau nạp lại cho ổn định.
F_THANG = f'{OUT}/metric_scale_{MODE}.json'
''' + DU_LIEU.replace("dfS = dg.quet_picd(SEARCH_IN)", "dfS = dg.quet_picd(SEARCH_IN)") + r'''
if os.path.exists(F_THANG):
    CH.METRIC_SCALE.update(json.load(open(F_THANG)))
else:
    from bocuc.anh import load_rgb, resize_long
    N_SCALE = 10 if MODE == 'smoke' else 30
    _imgs = []
    for d in sorted(set(sum(CH.PICD_DIRS.values(), []) + CH.PICD_OTHER)):
        sub = dfS[dfS.ds == d]
        for _, r_ in sub.sample(min(len(sub), N_SCALE), random_state=CH.SEED + 5).iterrows():
            im = load_rgb(r_.path)
            if im is not None: _imgs.append(resize_long(im, CH.CAP_SIDE))
    tg.tinh_thang(_imgs, saliency.maps)
    json.dump(CH.METRIC_SCALE, open(F_THANG, 'w'), indent=1)
print({k: round(v, 4) for k, v in CH.METRIC_SCALE.items()})
'''),
    md('## 3. Chạy'),
    co(CHAY),
    md('## 4. Kết quả'),
    co(r'''
GHEP_CSV = []                        # CSV của phần kia nếu chia 2 tài khoản
DF = pd.concat([pd.read_csv(f) for f in [CSV] + GHEP_CSV if os.path.exists(f)], ignore_index=True)
DF = th.them_cot(DF[DF.ma == MA].drop_duplicates(['id', 'mag', 'huong', 'nhanh']))
pd.set_option('display.width', 250)
print(f'{DF.id.nunique()} ảnh gốc · {DF[DF.nhanh == "đề xuất"].shape[0]} ảnh vào')
print('\nCHUNG'); print(th.bang(DF, th.NHANH_DAP_AN).to_string())
for g in NHOM:
    if (DF.g == g).any(): print(f'\n{g.upper()} · {DF[DF.g == g].id.nunique()} ảnh'); print(th.bang(DF[DF.g == g], th.NHANH_DAP_AN).to_string())
for m in sorted(DF.mag.unique()):
    print(f'\nLỆCH {m:.0%}'); print(th.bang(DF[DF.mag == m], th.NHANH_DAP_AN).to_string())
_r = DF[DF.g == 'rot']
if len(_r):
    t = _r.groupby(['mo_ho', 'nhanh']).agg(e=('e', 'mean'), e_luat=('e_luat', 'mean'), ok=('dung_luat5', 'mean'),
                                           doi=('doi_diem', 'mean')).unstack(0)
    print('\nROT tách ảnh vào rõ / mơ hồ (cột True = mơ hồ):'); print((100 * t).round(1).reindex(th.NHANH_DAP_AN).to_string())
'''),
    co(r'''
KQ = pd.DataFrame([dg.wilcoxon_theo_anh(DF, cot, 'đề xuất', b)
                   for cot in ['e_luat', 'e'] for b in th.NHANH_DAP_AN if b != 'đề xuất'])
KQ.to_csv(f'{OUT}/kiem_dinh.csv', index=False); print(KQ.round(4).to_string(index=False))
print('\n' + '=' * 78)
for _, r in KQ[KQ['thước đo'] == 'e_luat'].iterrows():
    if np.isfinite(r.p):
        print(f'{r["so sánh"]:40s}: {"CÓ" if r.p < P_NGUONG else "KHÔNG"} · thắng {r["thắng %"]:.0%} ảnh · '
              f'Δ {r["Δ (điểm %)"]:+.1f} điểm % · p = {r.p:.4f}')
    else:
        print(f'{r["so sánh"]:40s}: chưa đủ ảnh gốc để kiểm định (cần ≥ 6)')
print('=' * 78)
'''),
    co(SO_KHOP),
    md('## 5. Hình'),
    co(r'''
MAU = {'đề xuất': '#1f77b4', 'gộp hàm (trục đúng kiểu)': '#17becf', 'sai kiểu': '#d62728',
       'không phân loại': '#9467bd', 'Uchida (VEN)': '#ff7f0e', 'đứng yên': '#7f7f7f', 'ngẫu nhiên': '#bcbd22'}
gs = [g for g in NHOM if (DF.g == g).any()]
fig, ax = plt.subplots(1, len(gs), figsize=(5 * len(gs), 3.8), sharey=True); ax = np.atleast_1d(ax)
for a_, g in zip(ax, gs):
    d = DF[DF.g == g]
    for L in th.NHANH_DAP_AN:
        c = d[d.nhanh == L].groupby('mag').e_luat.mean()
        a_.plot(100 * c.index, 100 * c.values, marker='o', color=MAU[L], label=L,
                lw=2.6 if L in ('đề xuất', 'Uchida (VEN)') else 1.2, ls='--' if L in ('đứng yên', 'ngẫu nhiên') else '-')
    a_.axhline(5, color='k', lw=.6, ls=':'); a_.set_title(f'{g} · {d.id.nunique()} ảnh'); a_.set_xlabel('độ lệch ban đầu (%)')
ax[0].set_ylabel('sai số theo luật còn lại (%)'); ax[-1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{OUT}/hinh/P1_sai_so.png', dpi=150, bbox_inches='tight'); plt.show()

MAU_H = {'trái': '#1f77b4', 'phải': '#d62728', 'lên': '#2ca02c', 'xuống': '#ff7f0e'}
fig, ax = plt.subplots(2, len(gs), figsize=(4.4 * len(gs), 7.6), squeeze=False)
for c_, g in enumerate(gs):
    ty = 'tx' if g == 'bal' else 'pitch'
    for r_, L in enumerate(['đề xuất', 'Uchida (VEN)']):
        a_ = ax[r_, c_]; d = DF[(DF.g == g) & (DF.nhanh == L)]
        for hg, dd in d.groupby('huong'): a_.scatter(dd.yaw, dd[ty], s=22, color=MAU_H[hg], label=f'lệch {hg}', alpha=.8)
        a_.axhline(0, color='k', lw=.5); a_.axvline(0, color='k', lw=.5)
        a_.set_title(f'{L} · {g}', fontsize=10); a_.set_xlabel('yaw (°)'); a_.set_ylabel(ty)
    ax[0, c_].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OUT}/hinh/P4_goc_da_chon.png', dpi=150, bbox_inches='tight'); plt.show()
'''),
    co(r'''
def _ve(a_, im, t, s_t, va=None):
    a_.imshow(im); a_.set_title(t, fontsize=8.5); a_.axis('off'); h, w = im.shape[:2]
    for f in (1 / 3, 2 / 3): a_.axvline(f * w, color='w', lw=.5, alpha=.6); a_.axhline(f * h, color='w', lw=.5, alpha=.6)
    if va is not None and va.any(): a_.contour(va, [0.5], colors='magenta', linewidths=1.2)
    a_.plot(s_t[0] * w, s_t[1] * h, '+', color='yellow', ms=12, mew=2)
cols = ['vào', 'đề xuất', 'không phân loại', 'Uchida (VEN)', 'gt']
if LUU:
    fig, ax = plt.subplots(len(LUU), len(cols), figsize=(3.0 * len(cols), 2.6 * len(LUU))); ax = np.atleast_2d(ax)
    for r_, v in enumerate(LUU):
        for c_, k in enumerate(cols):
            if k == 'gt': _ve(ax[r_, c_], v['gt'], 'đáp án', v['s_t']); continue
            im, va, x = v['anh'][k]; yw, pt, tx_, _ = bocuc.hinhhoc.to_params(x)
            _ve(ax[r_, c_], im, f'{v["g"]} · {k}' + ('' if k == 'vào' else f'\nyaw {yw:+.1f}° pitch {pt:+.1f}° tx {tx_:+.2f}'),
                v['s_t'], None if k == 'vào' else va)
    plt.tight_layout(); plt.savefig(f'{OUT}/hinh/P3_vi_du.png', dpi=150, bbox_inches='tight'); plt.show()
'''),
    md('## 6. Tải kết quả về'),
    co(ZIP),
]

# ================================================================ Benchmark 1
BM1 = [
    md(r'''
# Benchmark 1 — phần bịa có chen vào quyết định chọn góc không

Trả lời Tang et al. (CVPR 2026): *"rely on hallucinated content"*, *"rendering artifacts … can mislead the aesthetic model"*.
Cùng ảnh vào, ba biến thể:

| biến thể | đề xuất | Uchida (VEN) |
|---|---|---|
| V0 bình thường | như Benchmark 2 | như Benchmark 2 |
| V2 mù phần bịa | saliency vùng bịa = 0 | vùng bịa tô màu trung tính trước khi VEN chấm |
| V1 không nới khung | MoGe trên ảnh trơn, trần lỗ = HOLE_MAX + FAKE_MAX | như vậy |

V0 và V2 dùng cùng đám mây điểm -> so **góc**. V1 dựng khác (FOV khác) -> chỉ so **sai số**.

**Tiêu chí (chốt trước):** đề xuất không phụ thuộc phần bịa nếu trung vị |Δgóc V0→V2| ≤ 1°, |Δ sai số V0→V2| ≤ 1 điểm %,
|Δ sai số V0→V1| ≤ 2 điểm %. Uchida phụ thuộc nhiều hơn nếu |Δgóc| của Uchida > của đề xuất, Wilcoxon p < 0,05.
'''),
    co(CAI_DAT),
    co(NAP_MO_HINH),
    md('## 1. Cấu hình thí nghiệm — chốt trước khi thấy số'),
    co(r'''
TEN_TN = 'bm1_phan_bia'
cauhinh.dat_lai()
if MODE == 'smoke': cauhinh.smoke()
NHOM   = ['rot', 'cen']
N_IMG  = 2 if MODE == 'smoke' else 12
N_POOL = 10 if MODE == 'smoke' else 60
TOP_Q, LONG_O, WIN, E0_MIN = 0.5, 800, 0.60, 0.6
MAGS   = [0.20]
HUONG  = dg.HUONG_MAC_DINH
CHAY_V1 = True
N_VIDU = 3
SHARD  = (0, 1)
DGOC_MAX, DE_MAX_V2, DE_MAX_V1, P_NGUONG = 1.0, 0.01, 0.02, 0.05
OUT = f'{WORK}/{TEN_TN}'; os.makedirs(f'{OUT}/hinh', exist_ok=True)
CSV = f'{OUT}/kq_{MODE}' + (f'_phan{SHARD[0]}of{SHARD[1]}' if SHARD[1] > 1 else '') + '.csv'
json.dump(cauhinh.ghi_ra(), open(f'{OUT}/cau_hinh.json', 'w'), ensure_ascii=False, indent=1, default=str)
CHAY_MOT = lambda av, rs: th.chay_phan_bia(av, CHAY_V1)
'''),
    md('## 2. Dữ liệu và chọn ảnh gốc'),
    co(DU_LIEU),
    md('## 3. Chạy'),
    co(CHAY),
    md('## 4. Kết quả'),
    co(r'''
from scipy.stats import wilcoxon
GHEP_CSV = []
DF = pd.concat([pd.read_csv(f) for f in [CSV] + GHEP_CSV if os.path.exists(f)], ignore_index=True)
DF = th.them_cot(DF[DF.ma == MA].drop_duplicates(['id', 'mag', 'huong', 'bien', 'nhanh']))
pd.set_option('display.width', 250)
BI = [b for b in th.BIEN_THE if b in DF.bien.unique()]
print(f'{DF.id.nunique()} ảnh gốc · {DF.groupby(["id", "huong"]).ngroups} ảnh vào\n')
t = DF.groupby(['nhanh', 'bien']).agg(el=('e_luat', 'mean'), ok=('dung_luat5', 'mean'),
                                      fake=('fake', 'mean'), hole=('hole', 'mean')).unstack('bien')
print('sai số theo luật · đúng luật ≤5% · phần bịa · lỗ (%) theo biến thể')
print((100 * t).round(1).reindex(th.NHANH_PHAN_BIA).to_string())

K = ['id', 'huong', 'nhanh']
a = DF[DF.bien == 'V0 bình thường'].set_index(K); b = DF[DF.bien == 'V2 mù phần bịa'].set_index(K)
J = a[['yaw', 'pitch', 'e_luat', 'g']].join(b[['yaw', 'pitch', 'e_luat']], rsuffix='_2', how='inner').reset_index()
J['dgoc'] = np.hypot(J.yaw - J.yaw_2, J.pitch - J.pitch_2); J['de'] = J.e_luat_2 - J.e_luat
J = J[J.nhanh != 'đứng yên']
print('\nV0 → V2 (mù phần bịa), cùng đám mây điểm:')
for L, d in J.groupby('nhanh', sort=False):
    print(f'  {L:14s} |Δgóc| trung vị {d.dgoc.median():.2f}° · >2° {100 * (d.dgoc > 2).mean():.0f}% · '
          f'>4° {100 * (d.dgoc > 4).mean():.0f}% · Δ sai số {100 * d.de.mean():+.1f} điểm %')
J1 = None
if 'V1 không nới khung' in BI:
    c1 = DF[DF.bien == 'V1 không nới khung'].set_index(K)
    J1 = a[['e_luat']].join(c1[['e_luat']], rsuffix='_1', how='inner').reset_index(); J1['de'] = J1.e_luat_1 - J1.e_luat
    J1 = J1[J1.nhanh != 'đứng yên']
    print('\nV0 → V1 (không nới khung), chỉ so sai số:')
    for L, d in J1.groupby('nhanh', sort=False): print(f'  {L:14s} Δ sai số TB {100 * d.de.mean():+.1f} điểm %')
'''),
    co(r'''
Pg = J.groupby(['id', 'nhanh']).dgoc.mean().unstack()
d = (Pg['đề xuất'] - Pg['Uchida (VEN)']).dropna()
p_goc = wilcoxon(d, alternative='less').pvalue if len(d) >= 6 and np.any(d != 0) else np.nan
dx, du = J[J.nhanh == 'đề xuất'], J[J.nhanh == 'Uchida (VEN)']
ok = dx.dgoc.median() <= DGOC_MAX and abs(dx.de.mean()) <= DE_MAX_V2
if J1 is not None: ok = ok and abs(J1[J1.nhanh == 'đề xuất'].de.mean()) <= DE_MAX_V1
pd.DataFrame([{'n ảnh': len(d), 'đề xuất ổn định hơn %': float((d < 0).mean()), 'p': p_goc}]).to_csv(f'{OUT}/kiem_dinh.csv', index=False)
print('=' * 78)
print(f'Đề xuất: |Δgóc| trung vị {dx.dgoc.median():.2f}° · Δ sai số V2 {100 * dx.de.mean():+.1f} điểm %')
print(f'Uchida : |Δgóc| trung vị {du.dgoc.median():.2f}° · Δ sai số V2 {100 * du.de.mean():+.1f} điểm %')
print(f'→ Đề xuất KHÔNG phụ thuộc phần bịa: {"CÓ" if ok else "KHÔNG"}')
print('→ Uchida phụ thuộc nhiều hơn: ' + ('chưa đủ ảnh gốc (cần ≥ 6)' if not np.isfinite(p_goc)
      else f'{"CÓ" if p_goc < P_NGUONG else "KHÔNG"} · ổn định hơn ở {(d < 0).mean():.0%} ảnh · p = {p_goc:.2g}'))
print('=' * 78)
'''),
    co(SO_KHOP),
    md('## 5. Hình'),
    co(r'''
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
for a_, L, mau in zip(ax, ['đề xuất', 'Uchida (VEN)'], ['#1f77b4', '#ff7f0e']):
    d = J[J.nhanh == L]
    a_.scatter(d.yaw, d.yaw_2, s=18, color=mau, label='yaw', alpha=.8)
    a_.scatter(d.pitch, d.pitch_2, s=18, color=mau, marker='x', label='pitch', alpha=.8)
    lim = [-12.5, 12.5]; a_.plot(lim, lim, 'k:', lw=.8); a_.set_xlim(lim); a_.set_ylim(lim)
    a_.set_title(f'{L} · |Δgóc| trung vị {d.dgoc.median():.2f}°'); a_.set_xlabel('góc ở V0 (°)')
ax[0].set_ylabel('góc ở V2 mù phần bịa (°)'); ax[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f'{OUT}/hinh/A1_goc_V0_V2.png', dpi=150, bbox_inches='tight'); plt.show()

# Ví dụ: các ca (trong số đã lưu ảnh) mà Uchida đổi góc nhiều nhất khi giấu phần bịa
from bocuc.hinhhoc import to_params
VD = sorted(LUU, key=lambda v: -float(J[(J.id == v['id']) & (J.huong == v['huong']) & (J.nhanh == 'Uchida (VEN)')].dgoc.max()
                                   if len(J[(J.id == v['id']) & (J.huong == v['huong'])]) else 0))[:4]
cols = [(b_, l_) for l_ in ['đề xuất', 'Uchida (VEN)'] for b_ in ['V0 bình thường', 'V2 mù phần bịa']]
if VD:
    fig, ax = plt.subplots(len(VD), 4, figsize=(12, 2.7 * len(VD))); ax = np.atleast_2d(ax)
    for i, v in enumerate(VD):
        for j, k in enumerate(cols):
            a_ = ax[i, j]; a_.axis('off')
            if k not in v['anh']: continue
            im, va, x = v['anh'][k]; yw, pt, _, _ = to_params(x); h, w = im.shape[:2]
            a_.imshow(im); a_.set_title(f'{k[1]} · {k[0].split()[0]}\nyaw {yw:+.1f}° pitch {pt:+.1f}°', fontsize=8.5)
            if va.any(): a_.contour(va, [0.5], colors='magenta', linewidths=1.0)
            a_.plot(v['s_t'][0] * w, v['s_t'][1] * h, '+', color='yellow', ms=11, mew=2)
    plt.tight_layout(); plt.savefig(f'{OUT}/hinh/A2_vi_du.png', dpi=150, bbox_inches='tight'); plt.show()
'''),
    md('## 6. Tải kết quả về'),
    co(ZIP),
]

if __name__ == '__main__':
    ghi(BM2, 'bm2_dap_an')
    ghi(BM1, 'bm1_phan_bia')
