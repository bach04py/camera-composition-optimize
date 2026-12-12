"""Sinh notebook Bước 2: pipeline đề xuất, từng bước, trên đúng 4 ảnh demo của repo Uchida.

Mỗi ô một khâu, gọi đúng hàm trong `bocuc`, hiện kết quả trung gian. Ô cuối trả lời câu hỏi của thầy:
đã có hàm cấu trúc thì sao không tính thẳng góc đưa chủ thể tới điểm đích gần nhất?
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import md, co, ghi, LAY_REPO, PHU_THUOC  # noqa: E402

CELLS = [md(r'''
# Bước 2 · Pipeline đề xuất trên 4 ảnh demo của Uchida

**Câu hỏi của notebook:** pipeline của mình làm gì với một ảnh, qua từng bước, và cho ra gì?
Chưa so sánh với ai. Dùng đúng 4 ảnh trong `data/input` của repo Uchida (notebook `uchida_goc`).

| | Uchida et al. (ICASSP 2025) | Pipeline đề xuất |
|---|---|---|
| nới khung | Photoshop, làm tay | cv2 TELEA, tự động |
| độ sâu | DPT + inpaint nhiều lớp (3D Photo) | MoGe, một lớp |
| tham số camera | 9: yaw, pitch, roll, tx, ty, tz, fov, cao/rộng khung | 2 trục theo kiểu: rot/cen = yaw + pitch, bal = yaw + tx |
| hàm chọn góc | VEN (mô hình chấm thẩm mỹ) − 10 × phạt phần trống | điểm cấu trúc của đúng kiểu: chủ thể ở giao điểm 1/3, ở giữa, hay cân trái-phải |
| tìm góc | CMA-ES, tới 2.000 lượt | lưới 9×5 + COBYLA 35 bước, trong ràng buộc lỗ ≤ 15%, phần bịa ≤ 25%, giữ chủ thể ≥ 70% |

**Đầu ra mong đợi của pipeline đề xuất**, cho mỗi ảnh và kiểu bố cục:
1. **Góc**: lời hướng dẫn người chụp, ví dụ "quay phải 4,3° · ngẩng lên 1,2°".
2. **Ảnh xem trước** ở góc đó: phần không có trong ảnh gốc vá bằng TELEA, viền hồng đánh dấu.
3. **Điểm cấu trúc trước và sau**, và vị trí trọng tâm chủ thể trước và sau.

**Thứ tự ô:** 0 ảnh vào → 1 nới khung → 2 chủ thể → 3 độ sâu → 4 dựng cảnh → 5 thử một góc bằng tay →
6 mặt điểm trên lưới góc → 7 tìm góc → 8 câu hỏi của thầy (giải trực tiếp so với tìm kiếm) → 9 kết quả.

Bước phân loại kiểu: bộ phân loại chưa nằm trong thư viện, nên notebook chạy **cả ba kiểu** cho mỗi ảnh.
Điền `KIEU` nếu đã quyết định kiểu cho từng ảnh; hình kết quả sẽ đánh dấu kiểu đó.
'''), co(r'''
MODE = 'full'            # 4 ảnh nhỏ: full chạy nhanh. 'smoke' = lưới 5×3 + COBYLA 15
KIEU = {}                # ví dụ {'255381': 'rot'}; để trống = chưa phân loại, xem cả 3 kiểu
LAP, N_CHIA = 2, 6       # lời giải trực tiếp: số lần sửa theo trọng tâm thật · số lần chia đôi khi co về biên
LUOI_MAT = (25, 17)      # lưới vẽ mặt điểm ở ô 6 (yaw × pitch)
''' + LAY_REPO + PHU_THUOC + r'''
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
from bocuc import cauhinh, saliency, dosau, timgoc as tg, giaitich as gt, gia
from bocuc.cauhinh import CH, TP
from bocuc.anh import resize_long, load_rgb
from bocuc.hinhhoc import extend, make_scene, reproject, carry, anh_xem_truoc, to_params, huong_dan
from bocuc.diem import centroid, at_side
cauhinh.dat_lai()
if MODE == 'smoke': cauhinh.smoke()
OUT = f'{WORK}/buoc2'; os.makedirs(OUT, exist_ok=True)
json.dump(cauhinh.ghi_ra(), open(f'{OUT}/cau_hinh.json', 'w'), indent=1, default=str)
print(MODE, '· lưới', CH.GRID, '· COBYLA', CH.COBYLA_ITERS, '· trần lỗ', CH.HOLE_MAX, '· trần bịa', CH.FAKE_MAX)
'''), co(r'''
# ---- mô hình: U2Net (chủ thể) và MoGe (độ sâu). Pipeline đề xuất KHÔNG dùng VEN. ----
if GIA:
    gia.dat_tat_ca()
else:
    saliency.nap_u2net(f'{WORK}/mo_hinh'); dosau.nap_moge()
'''), md(r'''
## 0. Ảnh vào: 4 ảnh demo của repo Uchida
'''), co(r'''
U_REPO = f'{WORK}/3DViewOpt'
if not os.path.isdir(U_REPO):
    subprocess.run(['git', 'clone', '-q', '--depth', '1', 'https://github.com/tai5863/3DViewOpt.git', U_REPO], check=True)
TEN = sorted(os.path.splitext(f)[0] for f in os.listdir(f'{U_REPO}/data/input'))
ANH = {t: load_rgb(glob.glob(f'{U_REPO}/data/input/{t}.*')[0]) for t in TEN}
fig, ax = plt.subplots(1, len(TEN), figsize=(4.5 * len(TEN), 3.4))
for a, t in zip(ax, TEN):
    a.imshow(ANH[t]); a.set_title(f'{t} · {ANH[t].shape[1]}×{ANH[t].shape[0]}'); a.axis('off')
plt.tight_layout(); plt.show()
'''), md(r'''
## 1. Nới khung — `hinhhoc.extend`

Thu ảnh về cạnh dài `CAP_SIDE`, thêm mỗi bên 0,5 × cạnh dài, vá bằng TELEA. Mặt nạ `F` = phần bịa.
Nới **trước** khi ước lượng độ sâu, đúng thứ tự của Uchida, để khi xoay máy còn nội dung ở mép.
'''), co(r'''
NOI = {}
for t in TEN:
    rgb = resize_long(ANH[t], CH.CAP_SIDE)
    cv_, F, px, py = extend(rgb)
    NOI[t] = dict(rgb=rgb, cv=cv_, F=F, pad=(px, py))
fig, ax = plt.subplots(1, len(TEN), figsize=(4.5 * len(TEN), 3.8))
for a, t in zip(ax, TEN):
    a.imshow(NOI[t]['cv']); a.contour(NOI[t]['F'], [0.5], colors='magenta', linewidths=1)
    a.set_title(f'{t}: canvas · viền hồng = hết ảnh thật'); a.axis('off')
plt.tight_layout(); plt.show()
'''), md(r'''
## 2. Chủ thể — `saliency.maps`

`U` = U2Net (đo vị trí chủ thể, dùng cho kiểu rot và cen). `W` = U2Net trộn spectral residual (dùng cho kiểu bal).
Dấu `+` vàng = trọng tâm của `U` trong khung ảnh thật; lưới trắng = các đường 1/3.
'''), co(r'''
def khung_that(M, t):
    """Cắt bản đồ trên canvas về đúng vùng ảnh thật."""
    px, py = NOI[t]['pad']; h, w = NOI[t]['rgb'].shape[:2]
    return M[py:py + h, px:px + w]

def ve_luoi(a, w, h, c=None):
    for k in (1, 2):
        a.axvline(w * k / 3, color='w', lw=0.6, alpha=0.7); a.axhline(h * k / 3, color='w', lw=0.6, alpha=0.7)
    if c is not None: a.plot(c[0] * w, c[1] * h, '+', color='yellow', ms=14, mew=2.5)

for t in TEN:
    NOI[t]['U'], NOI[t]['W'] = saliency.maps(NOI[t]['cv'])
fig, ax = plt.subplots(3, len(TEN), figsize=(4.5 * len(TEN), 9))
for j, t in enumerate(TEN):
    rgb, U, W = NOI[t]['rgb'], khung_that(NOI[t]['U'], t), khung_that(NOI[t]['W'], t)
    c, _ = centroid(at_side(U)); NOI[t]['c0'] = c; h, w = rgb.shape[:2]
    for i, (im, ti) in enumerate([(rgb, 'ảnh'), (U, 'U · U2Net'), (W, 'W · trộn spectral residual')]):
        ax[i, j].imshow(im, cmap='magma' if i else None); ve_luoi(ax[i, j], w, h, c); ax[i, j].axis('off')
        ax[i, j].set_title(f'{t} · {ti}' + (f'\ntrọng tâm ({c[0]:.2f}, {c[1]:.2f})' if i == 0 else ''), fontsize=9)
plt.tight_layout(); plt.savefig(f'{OUT}/B2_chu_the.png', dpi=90); plt.show()
'''), md(r'''
## 3. Độ sâu — `dosau.moge`

MoGe cho mỗi pixel của canvas một điểm 3D `P` (hệ camera: x phải, y xuống, z tới) và tiêu cự ước lượng.
'''), co(r'''
for t in TEN:
    NOI[t]['P'], NOI[t]['mask'], NOI[t]['K'] = dosau.moge(NOI[t]['cv'])
fig, ax = plt.subplots(1, len(TEN), figsize=(4.5 * len(TEN), 3.8))
for a, t in zip(ax, TEN):
    z = np.where(NOI[t]['mask'], NOI[t]['P'][..., 2], np.nan); fov = 2 * np.degrees(np.arctan(0.5 / NOI[t]['K'][0, 0]))
    m = a.imshow(z, cmap='viridis'); a.contour(NOI[t]['F'], [0.5], colors='w', linewidths=0.8)
    a.set_title(f'{t}: độ sâu z · FOV ngang canvas {fov:.0f}°', fontsize=9); a.axis('off'); plt.colorbar(m, ax=a, fraction=0.03)
plt.tight_layout(); plt.show()
'''), md(r'''
## 4. Dựng cảnh — `hinhhoc.make_scene`

Gói canvas, `U`, `W`, `F` và đám mây điểm thành một **cảnh**, thu về `SEARCH_SIDE` để tìm góc nhanh.
Từ đây mỗi bản đồ là thuộc tính của **điểm 3D**, nên khi xoay máy chủ thể đi theo đúng hình học.

Kiểm tra: dựng tay từng bước phải cho đúng cảnh mà `danhgia.dung_canh` (hàm các thí nghiệm dùng) dựng ra.
'''), co(r'''
from bocuc import danhgia as dg
CANH = {}
for t in TEN:
    n = NOI[t]
    CANH[t] = make_scene(n['cv'], [n['U'], n['W'], n['F']], n['P'], n['mask'], n['K'], CH.SEARCH_SIDE, pad=n['pad'])
    sc2 = dg.dung_canh(ANH[t], np.zeros(n['rgb'].shape[:2], np.float32))
    lech = max(float(np.abs(CANH[t][k] - sc2[k]).max()) for k in ('U', 'W', 'F', 'Pf'))
    print(f'{t}: cảnh {CANH[t]["W_"]}×{CANH[t]["H"]}, khung ra {CANH[t]["Wo"]}×{CANH[t]["Ho"]} · '
          f'lệch so với dung_canh {lech:.2e}' + ('  (khớp)' if lech < 1e-3 else '  <- KHÁC, xem lại'))
'''), md(r'''
## 5. Thử một góc bằng tay — `hinhhoc.reproject`

Một góc = 4 số chuẩn hoá trong [−1, 1] (yaw, pitch, tx, roll; nhân với `YAW_MAX`, `PITCH_MAX`...).
`reproject` chiếu lại đám mây điểm ở camera mới; `carry` mang `U` theo điểm. Theo dõi trọng tâm `+` di chuyển.
'''), co(r'''
t = TEN[0]; sc = CANH[t]; v = tg.View(sc)
thu = [np.array([-0.6, 0, 0, 0]), np.zeros(4), np.array([0.6, 0, 0, 0]), np.array([0, 0.8, 0, 0])]
fig, ax = plt.subplots(1, len(thu), figsize=(4.4 * len(thu), 3.2))
for a, x in zip(ax, thu):
    c = v(x); im, va = anh_xem_truoc(sc, c['src']); h, w = im.shape[:2]
    cen, _ = centroid(at_side(c['Uv']))
    a.imshow(im); a.contour(va, [0.5], colors='magenta', linewidths=1); ve_luoi(a, w, h, cen); a.axis('off')
    a.set_title(f'{huong_dan(x)}\nthirds {c["thirds"]:.2f} · center {c["center"]:.2f} · bịa {c["fake"]:.0%}', fontsize=9)
plt.tight_layout(); plt.show()
'''), md(r'''
## 6. Mặt điểm trên lưới góc

Chấm mọi góc trên lưới yaw × pitch. Vùng xám = vi phạm ràng buộc (lỗ, phần bịa, giữ chủ thể).
Đây là thứ việc tìm góc phải leo lên: **thirds có tới 4 đỉnh** (bốn giao điểm 1/3), **center có 1 đỉnh**,
và đỉnh có thể nằm ngoài vùng được phép.
'''), co(r'''
ys, ps = np.linspace(-1, 1, LUOI_MAT[0]), np.linspace(-1, 1, LUOI_MAT[1])
MAT = {}
for t in TEN:
    v = tg.View(CANH[t])
    M = {m: np.zeros((len(ps), len(ys))) for m in ('thirds', 'center', 'ok')}
    for i, p in enumerate(ps):
        for j, y in enumerate(ys):
            c = v(np.array([y, p, 0, 0]))
            M['thirds'][i, j], M['center'][i, j], M['ok'][i, j] = c['thirds'], c['center'], tg.feasible(c)
    MAT[t] = M
ext = [-CH.YAW_MAX, CH.YAW_MAX, CH.PITCH_MAX, -CH.PITCH_MAX]
fig, ax = plt.subplots(2, len(TEN), figsize=(4.5 * len(TEN), 7))
for j, t in enumerate(TEN):
    for i, m in enumerate(['thirds', 'center']):
        a = ax[i, j]; a.imshow(MAT[t][m], extent=ext, aspect='auto', cmap='viridis', vmin=0, vmax=1)
        a.contourf(np.linspace(-CH.YAW_MAX, CH.YAW_MAX, len(ys)), np.linspace(-CH.PITCH_MAX, CH.PITCH_MAX, len(ps)),
                   1 - MAT[t]['ok'], levels=[0.5, 1.5], colors='0.6', alpha=0.75)
        a.set_title(f'{t} · {m}', fontsize=9); a.set_xlabel('yaw ° (+ = quay phải)'); a.set_ylabel('pitch ° (+ = ngẩng)')
plt.tight_layout(); plt.savefig(f'{OUT}/B6_mat_diem.png', dpi=90); plt.show()
'''), md(r'''
## 7. Tìm góc — `timgoc.de_xuat`

Với mỗi kiểu: lưới thô trên đúng 2 trục của kiểu, rồi COBYLA từ ô tốt nhất, trong ràng buộc.
Đếm số lần chấm (số góc phải dựng lại) và thời gian.
'''), co(r'''
NHOM = ['rot', 'cen', 'bal']; DIEM = {'rot': 'thirds', 'cen': 'center', 'bal': 'balance'}
KQ, XEM = [], {}
for t in TEN:
    for g in NHOM:
        v = tg.View(CANH[t]); t0 = time.time()
        x = tg.de_xuat(v, g); giay = time.time() - t0
        c0, c = v(np.zeros(4)), v(x)
        cen0, _ = centroid(at_side(c0['Uv'])); cen, _ = centroid(at_side(c['Uv']))
        KQ.append(dict(anh=t, kieu=g, cach='tìm kiếm', huong_dan=huong_dan(x), diem_truoc=c0[DIEM[g]], diem_sau=c[DIEM[g]],
                       kha_thi=bool(tg.feasible(c)), bia=c['fake'], lo=c['hole'], giu=c['keep'],
                       so_lan_cham=len(v.cache), giay=giay, tam_truoc=tuple(np.round(cen0, 3)), tam_sau=tuple(np.round(cen, 3)),
                       **dict(zip(['yaw', 'pitch', 'tx', 'roll'], to_params(x)))))
        XEM[(t, g, 'tìm kiếm')] = (*anh_xem_truoc(CANH[t], c['src']), cen)
D = pd.DataFrame(KQ)
pd.set_option('display.width', 220)
print(D[['anh', 'kieu', 'huong_dan', 'diem_truoc', 'diem_sau', 'kha_thi', 'bia', 'so_lan_cham', 'giay']].round(3).to_string(index=False))
'''), md(r'''
## 8. Câu hỏi của thầy: sao không tính thẳng góc đưa chủ thể tới điểm đích gần nhất?

Với phép **xoay** (yaw, pitch), mỗi pixel đi theo phép đồng nhất hình `K·R·K⁻¹`, **không phụ thuộc độ sâu**.
Nên có công thức đóng cho góc đưa trọng tâm tới một điểm (`bocuc/giaitich.py`). Ba mức:

| cách | làm gì | số lần chấm |
|---|---|---|
| giải trực tiếp · thuần | công thức một lần, tới điểm đích gần nhất | 1 |
| + sửa trọng tâm | đo trọng tâm thật ở góc vừa tính, sửa `LAP` lần | 1 + LAP |
| + co về biên | góc vi phạm ràng buộc thì co dọc tia về biên khả thi (chia đôi `N_CHIA` lần) | + tới N_CHIA |

Chỉ áp dụng được cho **rot** và **cen** (một điểm đích). **bal** không có một điểm đích (cân hai khối), và tịnh
tiến `tx` dời ảnh theo độ sâu, nên không có công thức kiểu này.
'''), co(r'''
CACH = {'trực tiếp · thuần': dict(lap=0, co_bien=False),
        'trực tiếp · sửa trọng tâm': dict(lap=LAP, co_bien=False),
        'trực tiếp · sửa + co về biên': dict(lap=LAP, co_bien=True, n_chia=N_CHIA)}
for t in TEN:
    for g in ['rot', 'cen']:
        for ten_c, kw in CACH.items():
            v = tg.View(CANH[t]); t0 = time.time()
            r = gt.giai_tich(v, g, **kw); giay = time.time() - t0
            c0, c = v(np.zeros(4)), v(r['x'])
            cen0, _ = centroid(at_side(c0['Uv'])); cen, _ = centroid(at_side(c['Uv']))
            KQ.append(dict(anh=t, kieu=g, cach=ten_c, huong_dan=huong_dan(r['x']), diem_truoc=c0[DIEM[g]], diem_sau=c[DIEM[g]],
                           kha_thi=bool(r['kha_thi']) and bool(tg.feasible(c)), bia=c['fake'], lo=c['hole'], giu=c['keep'],
                           so_lan_cham=r['so_lan_cham'], giay=giay, tam_truoc=tuple(np.round(cen0, 3)), tam_sau=tuple(np.round(cen, 3)),
                           dich=r['dich'], vuot_mien=r['vuot_mien'], goc_can=float(np.hypot(r['yaw'], r['pitch'])),
                           **dict(zip(['yaw', 'pitch', 'tx', 'roll'], to_params(r['x'])))))
            XEM[(t, g, ten_c)] = (*anh_xem_truoc(CANH[t], c['src']), cen)
D = pd.DataFrame(KQ); D.to_csv(f'{OUT}/ket_qua.csv', index=False)
TT = ['tìm kiếm'] + list(CACH)
S = D[D.kieu.isin(['rot', 'cen'])].groupby(['kieu', 'cach']).agg(
    diem_sau=('diem_sau', 'mean'), kha_thi=('kha_thi', 'mean'), goc_ly_tuong_vuot_mien=('vuot_mien', 'mean'),
    so_lan_cham=('so_lan_cham', 'mean'), giay=('giay', 'mean')).reindex(TT, level=1)
print(S.round(3).to_string())
# so từng cặp: tìm kiếm vs trực tiếp đầy đủ
P = D[D.kieu.isin(['rot', 'cen'])].pivot_table(index=['anh', 'kieu'], columns='cach', values=['diem_sau', 'yaw', 'pitch'])
day_du = 'trực tiếp · sửa + co về biên'
lech_goc = np.hypot(P['yaw']['tìm kiếm'] - P['yaw'][day_du], P['pitch']['tìm kiếm'] - P['pitch'][day_du])
print(f'\nTìm kiếm so với trực tiếp đầy đủ (rot + cen, {len(lech_goc)} ca): '
      f'góc lệch trung vị {lech_goc.median():.2f}° · điểm chênh TB {(P["diem_sau"]["tìm kiếm"] - P["diem_sau"][day_du]).mean():+.3f}')
_t = D[D.cach == 'trực tiếp · thuần']
print(f'Trực tiếp thuần: {int((~_t.kha_thi).sum())}/{len(_t)} ca vi phạm ràng buộc hoặc vượt miền góc '
      f'(góc cần TB {_t.goc_can.mean():.1f}°, miền ±{CH.YAW_MAX:.0f}° yaw, ±{CH.PITCH_MAX:.0f}° pitch)')
'''), md(r'''
## 9. Kết quả: đầu ra của pipeline cho từng ảnh

Mỗi hàng một ảnh. Cột: ảnh vào, rồi ảnh xem trước ở góc tìm được cho từng kiểu, rồi lời giải trực tiếp đầy đủ.
Tiêu đề mỗi ảnh = lời hướng dẫn người chụp và điểm cấu trúc trước → sau. Viền hồng = phần không có trong ảnh gốc.
'''), co(r'''
COT = [(g, 'tìm kiếm') for g in NHOM] + [(g, 'trực tiếp · sửa + co về biên') for g in ['rot', 'cen']]
fig, ax = plt.subplots(len(TEN), 1 + len(COT), figsize=(3.6 * (1 + len(COT)), 2.9 * len(TEN)), squeeze=False)
for i, t in enumerate(TEN):
    rgb = resize_long(NOI[t]['rgb'], CH.SEARCH_SIDE); h, w = rgb.shape[:2]
    ax[i, 0].imshow(rgb); ve_luoi(ax[i, 0], w, h, NOI[t]['c0']); ax[i, 0].set_title(f'{t} · ảnh vào', fontsize=9)
    for j, (g, cach) in enumerate(COT, 1):
        im, va, cen = XEM[(t, g, cach)]; r = D[(D.anh == t) & (D.kieu == g) & (D.cach == cach)].iloc[0]
        a = ax[i, j]; a.imshow(im); a.contour(va, [0.5], colors='magenta', linewidths=0.8); ve_luoi(a, im.shape[1], im.shape[0], cen)
        mau = 'tab:green' if KIEU.get(t) == g else 'k'
        a.set_title(f'{g} · {"tìm" if cach == "tìm kiếm" else "trực tiếp"}{" ✓kiểu" if KIEU.get(t) == g else ""}\n'
                    f'{r.huong_dan}\n{DIEM[g]} {r.diem_truoc:.2f} → {r.diem_sau:.2f}', fontsize=8, color=mau)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/B9_ket_qua.png', dpi=110); plt.show()
'''), co(r'''
import zipfile
_z = f'{WORK}/buoc2_{MODE}_{time.strftime("%Y%m%d_%H%M")}.zip'
with zipfile.ZipFile(_z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob(f'{OUT}/*'): zf.write(f, os.path.basename(f))
print(_z, f'{os.path.getsize(_z) / 1e6:.1f} MB')
''')]

if __name__ == '__main__':
    ghi(CELLS, 'buoc2_pipeline')
