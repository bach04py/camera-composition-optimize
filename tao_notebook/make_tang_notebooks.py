"""Sinh hai notebook làm lại Bảng 2 của Tang et al. (CVPR 2026) ở quy mô Kaggle.

  tang_b1_canh.ipynb   — tải cảnh DL3DV, huấn luyện 3DGS dày (pseudo-GT), đo chất lượng
  tang_b2_bang2.ipynb  — Uchida† (repo gốc) và pipeline đề xuất trên từng khung neo, quy đổi góc
                         sang cảnh thật, dựng pseudo-GT, chấm VEN + SAMP-Net, bảng kiểu Tang
Mọi logic nằm trong `bocuc` (tang, tuthe, canh3d, noikhung, sampnet, caidat).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chung import md, co, ghi, LAY_REPO  # noqa: E402

TIM_LIB = LAY_REPO + r'''
from bocuc import caidat
if not GIA:
    print('torch', *caidat.kiem_torch())
    print(caidat.giu_nguyen(WORK))
print(MODE, '· GIẢ' if GIA else '')
'''

# ======================================================================== B1: cảnh + 3DGS
B1 = [md(r'''
# Tang 2026 · Bảng 2 thu nhỏ — bước 1: cảnh DL3DV và pseudo-GT 3DGS

**Giao thức (Tang et al., CVPR 2026, mục 4.1 và 4.3).** Cảnh DL3DV, ảnh vào thưa là 2 khung theo chỉ số
đánh giá của DepthSplat (`context = [0, 49]`). Phương pháp một ảnh chạy trên từng khung neo; góc nó đề xuất
được dựng thành ảnh từ **bản tái tạo dày của cả cảnh** ("pseudo ground-truths for evaluation only") rồi chấm.

Notebook này làm phần dữ liệu:
1. chọn cảnh có trong cả bộ chỉ số DepthSplat (benchmark DL3DV) và DL3DV-10K;
2. tải bản 480P từ Hugging Face, đọc tư thế camera (COLMAP hoặc `transforms.json`);
3. huấn luyện **3DGS** (gsplat) trên mọi khung trừ 1/8 khung giữ lại để đo **PSNR**: biết pseudo-GT tốt tới đâu;
4. lưu `gs.pt` + `canh.npz` mỗi cảnh vào `tang_canh/` → notebook bước 2 đọc từ đây.

**Chuẩn bị (một lần):**
- Hugging Face: mở https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P, đăng nhập, bấm đồng ý điều khoản.
  Làm tương tự với `DL3DV/DL3DV-ALL-ColmapCache` (dùng khi bản 480P không kèm điểm thưa).
- Tạo token đọc (Settings → Access Tokens), thêm vào **Kaggle Secrets** tên `HF_TOKEN`
  (Colab: Secrets tên `HF_TOKEN`).
- Bật GPU và Internet; Add Data dataset thư viện `bocuc` (bản 1.1.0).

Chạy `MODE = 'smoke'` trước (1 cảnh, 1.500 bước, khoảng 10–20 phút gồm biên dịch gsplat). Sau `full`:
**Save Version**, rồi ở notebook bước 2 Add Data → *Notebook Output* của notebook này.
'''), co(r'''
MODE = 'smoke'            # 'smoke' | 'full'
N_CANH     = 1 if MODE == 'smoke' else 12
N_BUOC     = 1500 if MODE == 'smoke' else 7000      # bước huấn luyện 3DGS mỗi cảnh
RONG       = 448                                     # Tang dùng 256×448 cho DL3DV; khung 16:9 -> 448×252
TAI_COLMAP = True        # bản 480P không có điểm thưa -> tải thêm ColmapCache để khởi tạo 3DGS
SEED       = 0
''' + TIM_LIB + r'''
OUT = f'{WORK}/tang_canh'; os.makedirs(OUT, exist_ok=True)
RAW = '/tmp/dl3dv' if not GIA else f'{WORK}/_raw'
if not GIA:
    caidat.pip('huggingface_hub', 'scipy'); caidat.cai_gsplat()
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt, urllib.request
from bocuc import canh3d, tang, gia
if GIA:
    canh3d.huan_luyen_3dgs, canh3d.dung_3dgs = gia.huan_luyen_gia, gia.dung_3dgs_gia
'''), co(r'''
# ===== token Hugging Face và quyền vào bộ DL3DV (bộ có điều khoản) =====
HF_TOKEN = os.environ.get('HF_TOKEN')
if not HF_TOKEN and not GIA:
    try:
        from kaggle_secrets import UserSecretsClient; HF_TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        try:
            from google.colab import userdata; HF_TOKEN = userdata.get('HF_TOKEN')
        except Exception:
            pass
if not GIA:
    assert HF_TOKEN, 'Thiếu HF_TOKEN: thêm vào Kaggle Secrets (Add-ons -> Secrets) rồi bật cho notebook này.'
    from huggingface_hub import HfApi
    for _r in [tang.REPO_480P] + ([tang.REPO_COLMAP] if TAI_COLMAP else []):
        try:
            HfApi().auth_check(_r, repo_type='dataset', token=HF_TOKEN); print('có quyền:', _r)
        except AttributeError:
            print('huggingface_hub cũ, bỏ qua kiểm quyền:', _r)
        except Exception as e:
            raise RuntimeError(f'Chưa có quyền vào {_r}: mở https://huggingface.co/datasets/{_r} và bấm đồng ý điều khoản.\n{e}')
'''), co(r'''
# ===== chọn cảnh: có trong chỉ số DepthSplat (benchmark DL3DV, 2 khung neo) và trong DL3DV-10K =====
if GIA:
    CHON = pd.DataFrame([dict(hash=f'{i:064x}', batch='gia', context=[0, 49]) for i in range(N_CANH)])
else:
    urllib.request.urlretrieve(tang.URL_CHI_SO, f'{OUT}/chi_so_2v.json')
    urllib.request.urlretrieve(tang.URL_DS_DL3DV, f'{OUT}/DL3DV-valid.csv')
    CHON = tang.chon_canh(f'{OUT}/chi_so_2v.json', f'{OUT}/DL3DV-valid.csv', N_CANH, SEED)
CHON.to_csv(f'{OUT}/canh_da_chon.csv', index=False)
print(CHON.assign(hash=CHON.hash.str[:12]).to_string())
'''), co(r'''
# ===== tải, đọc, huấn luyện 3DGS; cảnh nào đã có gs.pt thì bỏ qua =====
import torch
LOI, t0 = [], time.time()
for i, r in enumerate(CHON.itertuples()):
    d_out = f'{OUT}/{r.hash}'
    if os.path.exists(f'{d_out}/gs.pt'):
        print(f'[{i+1}] {r.hash[:10]} đã có'); continue
    try:
        if GIA:
            canh = gia.canh_gia(60)
        else:
            d = tang.tai_canh(r.hash, r.batch, RAW, HF_TOKEN)
            if i == 0: print(tang.cay_thu_muc(d))
            canh = canh3d.doc_canh(d, RONG)
            if canh['pts'] is None and TAI_COLMAP:
                print('  bản 480P không có điểm thưa -> tải ColmapCache')
                tang.tai_canh(r.hash, r.batch, f'{d}/_colmap', HF_TOKEN, repo=tang.REPO_COLMAP)
                canh = canh3d.doc_canh(d, RONG)
    except Exception as e:
        print(f'[{i+1}] {r.hash[:10]} LỖI đọc/tải: {repr(e)[:300]}'); LOI.append((r.hash, repr(e)[:300])); continue
    ctx = [int(k) for k in r.context if int(k) < len(canh['ten'])]
    print(f'[{i+1}/{len(CHON)}] {r.hash[:10]} · {len(canh["ten"])} khung · tư thế từ {canh["nguon"]} · '
          f'{0 if canh["pts"] is None else len(canh["pts"]):,} điểm thưa · ảnh {canh["anh"].shape[2]}×{canh["anh"].shape[1]} · neo {ctx}')
    t1 = time.time()
    gs, psnr = canh3d.huan_luyen_3dgs(canh, N_BUOC, seed=SEED)
    os.makedirs(d_out, exist_ok=True)
    torch.save(gs, f'{d_out}/gs.pt')
    np.savez_compressed(f'{d_out}/canh.npz', ten=np.array(canh['ten']), K=canh['K'], c2w=canh['c2w'],
                        ctx=np.array(ctx), anh_neo=canh['anh'][ctx], nguon=canh['nguon'])
    p = [x['psnr'] for x in psnr]
    json.dump(dict(hash=r.hash, batch=r.batch, n_khung=len(canh['ten']), nguon=canh['nguon'], buoc=N_BUOC,
                   psnr=psnr, psnr_tb=float(np.mean(p)) if p else None, phut=(time.time() - t1) / 60),
              open(f'{d_out}/chat_luong.json', 'w'), indent=1)
    # ảnh thật | 3DGS ở khung neo, và một khung giữ lại
    kk = ctx + ([4] if len(canh['ten']) > 4 else [])       # khung 4 thuộc phần giữ lại (i % 8 == 4)
    fig, ax = plt.subplots(2, len(kk), figsize=(4.2 * len(kk), 4.6), squeeze=False)
    for j, k in enumerate(kk):
        im = canh3d.dung_3dgs(gs, canh['c2w'][k], canh['K'], canh['anh'].shape[2], canh['anh'].shape[1])[0]
        ax[0, j].imshow(canh['anh'][k]); ax[0, j].set_title(f'thật · khung {k}' + (' (neo)' if k in ctx else ' (giữ lại)'), fontsize=9)
        ax[1, j].imshow(im); ax[1, j].set_title('3DGS', fontsize=9)
        for a in ax[:, j]: a.axis('off')
    plt.suptitle(f'{r.hash[:10]} · PSNR khung giữ lại {np.mean(p) if p else float("nan"):.1f} dB'); plt.tight_layout()
    plt.savefig(f'{d_out}/kiem_3dgs.png', dpi=70); plt.show()
    print(f'  PSNR khung giữ lại {np.mean(p) if p else float("nan"):.2f} dB · {(time.time() - t1) / 60:.1f} phút · tổng {(time.time() - t0) / 60:.1f} phút')
    if not GIA: shutil.rmtree(d, ignore_errors=True)
print('lỗi:', LOI)
'''), co(r'''
# ===== chất lượng pseudo-GT =====
Q = pd.DataFrame([json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/*/chat_luong.json'))])
if len(Q):
    print(Q[['hash', 'n_khung', 'nguon', 'buoc', 'psnr_tb', 'phut']].assign(hash=Q.hash.str[:12]).round(2).to_string(index=False))
    print(f'\nPSNR trung bình {Q.psnr_tb.mean():.2f} dB trên {len(Q)} cảnh.')
    print('Cảnh dưới 20 dB: pseudo-GT kém, điểm chấm trên cảnh đó ít tin cậy -> bước 2 báo riêng.')
print(f'\nXong. Save Version, rồi ở notebook bước 2: Add Data -> Notebook Output của notebook này ({OUT}).')
''')]

# ======================================================================== B2: Bảng 2
B2 = [md(r'''
# Tang 2026 · Bảng 2 thu nhỏ — bước 2: Uchida† và pipeline đề xuất trên cảnh thật

**Câu hỏi.** Trên giao thức Tang et al. dùng để chấm các phương pháp một ảnh (Bảng 2), pipeline đề xuất so với
Uchida† ra sao, khi góc đề xuất được dựng thành ảnh **từ cảnh thật** chứ không từ ảnh phương pháp tự bịa?

**Mỗi khung neo** (2 khung mỗi cảnh, chỉ số DepthSplat):
| nhánh | làm gì |
|---|---|
| `Uchida†` | repo gốc 3DViewOpt, `main.py` nguyên bản, CMA-ES 2.000 lượt; nới khung bằng diffusion thay Photoshop; **khoá h_ratio = w_ratio = 1** như Tang ("fixing their crop sizes to the input resolution") |
| `đề xuất · không phân loại` | pipeline mình, không dùng bước phân loại (trung bình mọi hàm cấu trúc, 3 trục) |
| `đề xuất · rot / cen / bal` | pipeline mình với hàm của từng kiểu |
| `ảnh vào (đứng yên)` | chính khung neo, dựng từ 3DGS — mốc so |

Góc đề xuất được **quy đổi sang camera thật** (`bocuc.tuthe`, đã kiểm thử khớp renderer pytorch3d của repo Uchida),
dựng bằng 3DGS ở cùng cỡ khung, chấm **VEN** và **SAMP-Net**. Mỗi cảnh giữ ứng viên tốt nhất trong 2 khung neo
("best of N", như Tang), kèm cột trung bình không chọn.

**Đọc kết quả cho đúng:**
- VEN chính là hàm mà Uchida tối ưu; pipeline mình không tối ưu VEN. Bảng chấm bằng VEN nghiêng về Uchida.
  SAMP-Net là thước đo độc lập với cả hai.
- Hai cách quy đổi: `anh` (chính) giữ đúng khung mà phương pháp đã chọn — cần vì Uchida giả định tiêu cự bằng
  cạnh dài canvas, khác xa tiêu cự thật; `goc` chép nguyên số độ. Báo cả hai.
- Bộ phân loại kiểu không nằm trong thư viện, nên chưa có nhánh "đề xuất · tự phân loại". Ba nhánh theo kiểu
  cho biết trần/sàn; nhánh "không phân loại" là bản tự động hoàn toàn.

Chạy `MODE = 'smoke'` trước (Uchida 60 lượt).
'''), co(r'''
MODE = 'smoke'             # 'smoke' | 'full'
UCHIDA_LUOT = 60 if MODE == 'smoke' else 2000     # main.sh: --iter 2000 (dừng sớm sau 500 lượt không cải thiện)
N_CANH_MAX  = 1 if MODE == 'smoke' else 99
CHE_DO      = ['anh', 'goc']                     # cách quy đổi góc; 'anh' là chính
DUNG_SAMP   = True
N_VIDU      = 6                                  # khung neo lưu ảnh để vẽ hình
SEED        = 0
''' + TIM_LIB + r'''
OUT = f'{WORK}/tang_bang2'; os.makedirs(OUT, exist_ok=True)
NGOAI = os.path.join(os.path.dirname(bocuc.__file__), 'ngoai')
if not GIA:
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'triton'], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    caidat.pip('diffusers', 'transformers', 'accelerate', 'einops', 'onnxruntime', 'gdown', 'scipy')
    try:
        from moge.model.v1 import MoGeModel
    except ImportError:
        try: from moge.model import MoGeModel
        except ImportError: caidat.pip('git+https://github.com/microsoft/MoGe.git')
    caidat.cai_gsplat(); caidat.cai_pytorch3d(WORK)
    REPO_U = caidat.lay_uchida(WORK, NGOAI)
    sys.modules['triton'] = None
    import torch, torch.utils._triton as _tt
    _tt.has_triton_package = lambda: False; _tt.has_triton = lambda: False
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt
from bocuc import cauhinh, saliency, dosau, ven, timgoc as tg, hinhhoc, canh3d, tuthe, tang, noikhung, sampnet, gia
from bocuc.cauhinh import CH
from bocuc.anh import resize_long
cauhinh.dat_lai()
if MODE == 'smoke': cauhinh.smoke()
if GIA:
    canh3d.dung_3dgs = gia.dung_3dgs_gia
TEN_TN = 'tang_bang2'
MA = f'{bocuc.ma_phien_ban()}|{TEN_TN}|{MODE}|{UCHIDA_LUOT}'
json.dump(cauhinh.ghi_ra(), open(f'{OUT}/cau_hinh.json', 'w'), indent=1, default=str)
print('mã', MA)
'''), co(r'''
# ===== cảnh từ bước 1 (Notebook Output đã Add Data, hoặc chạy cùng phiên) =====
CANH = sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/tang_canh/*/gs.pt', recursive=True)
               + glob.glob(f'{WORK}/tang_canh/*/gs.pt')})[:N_CANH_MAX]
assert CANH, 'Không thấy cảnh: chạy tang_b1_canh rồi Add Data -> Notebook Output của nó.'
NEO, QL = [], []
for d in CANH:
    z = np.load(f'{d}/canh.npz', allow_pickle=True); h = os.path.basename(d)
    q = json.load(open(f'{d}/chat_luong.json')) if os.path.exists(f'{d}/chat_luong.json') else {}
    QL.append(dict(canh=h[:10], psnr=q.get('psnr_tb'), n_khung=q.get('n_khung')))
    for j, k in enumerate(z['ctx']):
        rgb = z['anh_neo'][j]
        NEO.append(dict(canh=h[:10], dir=d, khung=int(k), ten=f'{h[:8]}_k{int(k):03d}', rgb=rgb,
                        K=z['K'], c2w=z['c2w'][int(k)], W=rgb.shape[1], H=rgb.shape[0]))
print(f'{len(CANH)} cảnh · {len(NEO)} khung neo')
print(pd.DataFrame(QL).round(2).to_string(index=False))
'''), md(r'''
## A. Uchida†: nới khung bằng diffusion (thay Photoshop), rồi chạy repo gốc

Canvas có đúng hình học của ảnh demo trong repo: ảnh gốc ở giữa, nới mỗi bên 0,5 × cạnh dài (512 → 1024).
Mỗi khung neo một thư mục `data/` riêng để chạy tiếp được khi phiên bị ngắt.
'''), co(r'''
U_DIR = f'{OUT}/uchida'
def _dd(n): return f'{U_DIR}/{n["ten"]}/data'
can = [n for n in NEO if not os.path.exists(f'{_dd(n)}/outpainted/{n["ten"]}.png')]
if can:
    op = None
    if not GIA:
        assert noikhung.nap_sd(), 'Không nạp được mô hình inpainting nào (xem lỗi phía trên; cần Internet).'
        op = noikhung.op_sd()
    for n in can:
        cv_, fk, p, _ = hinhhoc.extend(n['rgb'], pad=0.5, op=op, seed=SEED + zlib.crc32(n['ten'].encode()) % 10**6)
        for sub, im in (('input', n['rgb']), ('outpainted', cv_)):
            os.makedirs(f'{_dd(n)}/{sub}', exist_ok=True)
            cv2.imwrite(f'{_dd(n)}/{sub}/{n["ten"]}.png', cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        json.dump(dict(pad=int(p), sd=str(noikhung.ID)), open(f'{U_DIR}/{n["ten"]}/noi.json', 'w'))
    noikhung.dat_sd(None, None)
    if not GIA:
        import gc; gc.collect(); torch.cuda.empty_cache()
print(f'nới khung: {len(can)} mới · mô hình {noikhung.ID if can else "(đã có)"}')
_n = NEO[0]; _c = cv2.cvtColor(cv2.imread(f'{_dd(_n)}/outpainted/{_n["ten"]}.png'), cv2.COLOR_BGR2RGB)
plt.figure(figsize=(7, 5)); plt.imshow(_c); plt.title(f'{_n["ten"]}: canvas nới khung cho Uchida†'); plt.axis('off'); plt.show()
'''), co(r'''
UCH, t0 = {}, time.time()
for i, n in enumerate(NEO):
    dd = _dd(n); pad = json.load(open(f'{U_DIR}/{n["ten"]}/noi.json'))['pad']
    r = tang.doc_uchida(dd, n['ten'], n['W'], n['H'], pad)
    if r is None:
        print(f'[{i+1}/{len(NEO)}] {n["ten"]}: chạy repo Uchida, {UCHIDA_LUOT} lượt')
        rc = gia.uchida_gia(dd, n['ten']) if GIA else caidat.chay_uchida(REPO_U, dd, UCHIDA_LUOT, log=lambda s: None)
        r = tang.doc_uchida(dd, n['ten'], n['W'], n['H'], pad)
        if r is None:
            print('  LỖI — 30 dòng cuối log:'); print(''.join(open(f'{dd}/uchida.log').readlines()[-30:]) if os.path.exists(f'{dd}/uchida.log') else rc)
            continue
    UCH[n['ten']] = r
    g = tuthe.tach_goc(r['de']['R'])
    print(f'  {n["ten"]}: VEN (repo) {r["ven_repo0"]:.2f} -> {r["ven_repo"]:.2f} · {r["so_luot"]} lượt · {r["e_time"]:.0f} s · '
          f'góc ({g[0]:+.1f}, {g[1]:+.1f}, {g[2]:+.1f})° · zoom {r["de"]["zoom"]:.2f} · tổng {(time.time() - t0) / 60:.1f} phút')
print(f'Uchida† xong {len(UCH)}/{len(NEO)} khung neo')
'''), md(r'''
## B. Pipeline đề xuất trên cùng khung neo
'''), co(r'''
if GIA:
    gia.dat_tat_ca()
else:
    saliency.nap_u2net(f'{WORK}/mo_hinh'); dosau.nap_moge(); ven.nap_ven()
F_THANG = f'{OUT}/metric_scale_{MODE}.json'
if os.path.exists(F_THANG):
    CH.METRIC_SCALE.update(json.load(open(F_THANG)))
else:
    tg.tinh_thang([resize_long(n['rgb'], CH.CAP_SIDE) for n in NEO], saliency.maps)
    json.dump(CH.METRIC_SCALE, open(F_THANG, 'w'), indent=1)
F_DX = f'{OUT}/de_xuat_{MODE}.pkl'
DX = pickle.load(open(F_DX, 'rb')) if os.path.exists(F_DX) else {}
DX = {k: v for k, v in DX.items() if v.get('ma') == MA}
t0 = time.time()
for i, n in enumerate(NEO):
    if n['ten'] in DX: continue
    t1 = time.time()
    res = tang.chay_de_xuat(n['rgb'])
    DX[n['ten']] = dict(ma=MA, xem0=res['_canh']['xem0'], **{k: {kk: vv for kk, vv in v.items()} for k, v in res.items() if k != '_canh'})
    pickle.dump(DX, open(F_DX, 'wb'))
    print(f'[{i+1}/{len(NEO)}] {n["ten"]} · {time.time() - t1:.0f} s · ' +
          ' · '.join(f'{k.split("· ")[-1]} ({tuthe.tach_goc(v["de"]["R"])[0]:+.1f}°, {tuthe.tach_goc(v["de"]["R"])[1]:+.1f}°)'
                     for k, v in res.items() if k != '_canh'))
print(f'đề xuất xong {len(DX)}/{len(NEO)} · {(time.time() - t0) / 60:.1f} phút')
'''), md(r'''
## C. Quy đổi sang cảnh thật, dựng pseudo-GT bằng 3DGS, chấm VEN + SAMP-Net
'''), co(r'''
SAMP_OK = False
if GIA:
    sampnet.dat_sampnet(gia.samp_gia); SAMP_OK = True
elif DUNG_SAMP:
    SAMP_OK = sampnet.nap_sampnet(f'{WORK}/sampnet')
print('SAMP-Net:', 'dùng' if SAMP_OK else 'KHÔNG (bảng chỉ có VEN)')
NHANH = [tang.DUNG_YEN, tang.UCHIDA] + list(tang.NHANH_DE_XUAT)
F_CSV = f'{OUT}/bang2_{MODE}.csv'
ROWS = pd.read_csv(F_CSV).query('ma == @MA').to_dict('records') if os.path.exists(F_CSV) else []
XONG = {r['ten'] for r in ROWS}
VIDU, t0 = {}, time.time()
_gs_cache = {}
for i, n in enumerate(NEO):
    if n['ten'] in XONG or n['ten'] not in UCH or n['ten'] not in DX: continue
    if n['dir'] not in _gs_cache:
        _gs_cache.clear(); _gs_cache[n['dir']] = (torch.load(f'{n["dir"]}/gs.pt', map_location='cpu', weights_only=False)
                                                   if not GIA else gia.huan_luyen_gia(gia.canh_gia(60))[0])
    gs = _gs_cache[n['dir']]; W, H, K, c2w = n['W'], n['H'], n['K'], n['c2w']
    im0, dep0, al0 = canh3d.dung_3dgs(gs, c2w, K, W, H)
    z_r = float(np.median(dep0[al0 > 0.5])) if (al0 > 0.5).any() else float(np.median(dep0))
    goc = dict(ma=MA, canh=n['canh'], khung=n['khung'], ten=n['ten'])
    cham = lambda im: dict(ven=ven.ven_score(im), samp=sampnet.sampnet_score(im) if SAMP_OK else np.nan)
    ROWS.append(dict(goc, nhanh='khung thật', che_do='-', **cham(n['rgb'])))
    ROWS.append(dict(goc, nhanh=tang.DUNG_YEN, che_do='-', **cham(im0), trong=float((al0 < 0.5).mean()), goc_that=0.0, doi=0.0))
    ung = {tang.UCHIDA: (UCH[n['ten']]['de'], UCH[n['ten']]['xem'], None)}
    ung.update({k: (DX[n['ten']][k]['de'], DX[n['ten']][k]['xem'], ~DX[n['ten']][k]['va']) for k in tang.NHANH_DE_XUAT})
    vd = dict(rgb=n['rgb'], im0=im0) if len(VIDU) < N_VIDU else None
    for nh, (de, xem, m) in ung.items():
        for cd in CHE_DO:
            c2, K2 = tuthe.sang_canh(de, c2w, K, W, z_r, cd)
            im, dp, al = canh3d.dung_3dgs(gs, c2, K2, W, H)
            ag, dv = tuthe.goc_that(c2w, c2)
            ROWS.append(dict(goc, nhanh=nh, che_do=cd, **cham(im), trong=float((al < 0.5).mean()), goc_that=ag, doi=dv / z_r,
                             zoom=de['zoom'], ncc_dung=tang.ncc(xem, im, m), ncc_neo=tang.ncc(xem, im0, m)))
            if vd is not None and cd == 'anh': vd[nh] = (xem, im)
    if vd is not None: VIDU[n['ten']] = vd
    pd.DataFrame(ROWS).to_csv(F_CSV, index=False)
    print(f'[{i+1}/{len(NEO)}] {n["ten"]} · {(time.time() - t0) / 60:.1f} phút')
DF = pd.DataFrame(ROWS); DF = DF[DF.ma == MA]
pickle.dump(VIDU, open(f'{OUT}/vidu_{MODE}.pkl', 'wb'))
print(f'{len(DF)} dòng · {DF.canh.nunique()} cảnh · {DF.ten.nunique()} khung neo')
'''), md(r'''
## D. Kiểm tra quy đổi trước khi đọc bảng

Ảnh mỗi phương pháp **tự dựng** ra phải giống pseudo-GT ở tư thế đã quy đổi hơn là giống khung neo
(khi góc đủ lớn). `ncc_dung` > `ncc_neo` ở phần lớn ca = quy đổi đúng chiều, đúng cỡ.
'''), co(r'''
_s = DF[DF.che_do.isin(CHE_DO) & (DF.goc_that > 2)]
if len(_s):
    t = _s.groupby(['nhanh', 'che_do']).apply(lambda d: pd.Series(dict(
        n=len(d), ncc_dung=d.ncc_dung.median(), ncc_neo=d.ncc_neo.median(),
        dung_hon=float((d.ncc_dung > d.ncc_neo).mean())))).round(3)
    print(t.to_string())
    print('\n(chỉ tính ca góc thật > 2°; dung_hon = tỉ lệ ca ảnh phương pháp giống pseudo-GT ở góc đã quy đổi hơn khung neo)')
else:
    print('mọi góc đề xuất < 2°: không kiểm được chiều quy đổi')
print('\nGóc thật, độ dời (theo độ sâu trung vị), phần khung 3DGS không phủ:')
print(DF[DF.che_do.isin(CHE_DO)].groupby(['che_do', 'nhanh'])[['goc_that', 'doi', 'trong', 'zoom']].mean().round(3).to_string())
'''), md(r'''
## E. Bảng kiểu Tang
'''), co(r'''
for cd in CHE_DO:
    print(f'\n================ quy đổi "{cd}"' + (' (CHÍNH)' if cd == 'anh' else ' (độ nhạy)'))
    for do in ['ven'] + (['samp'] if SAMP_OK else []):
        print(f'\n--- {do.upper()} ---')
        print(tang.bang_tang(DF, NHANH, do, cd).to_string())
        for nh in tang.NHANH_DE_XUAT:
            w = tang.wilcoxon_canh(DF, nh, tang.UCHIDA, do, cd)
            print(f'   {nh} > Uchida†: Δ {w["delta"]:+.3f} · p = {w["p"]:.3g} · n = {w["n"]} cảnh')
    _kt = DF[DF.nhanh == 'khung thật'].groupby('canh')[['ven', 'samp']].max().mean()
    print(f'\n(tham chiếu: khung thật, tốt nhất mỗi cảnh: VEN {_kt.ven:.3f}' + (f' · SAMP {_kt.samp:.3f}' if SAMP_OK else '') + ')')
print('\nThời gian mỗi khung neo: Uchida† (repo, chỉ phần tối ưu) '
      f'{np.mean([v["e_time"] for v in UCH.values()]):.0f} s · đề xuất · không phân loại '
      f'{np.mean([v[list(tang.NHANH_DE_XUAT)[0]]["thoi_gian"] for v in DX.values()]):.1f} s (gồm dựng cảnh)')
_ps = pd.DataFrame(QL); print(f'PSNR pseudo-GT trung bình {_ps.psnr.mean():.2f} dB')
'''), co(r'''
# ===== hình: khung neo | Uchida† tự dựng | Uchida† ở cảnh thật | đề xuất tự dựng | đề xuất ở cảnh thật =====
NH_VE = [tang.UCHIDA, 'đề xuất · không phân loại', 'đề xuất · rot']
for ten, vd in list(VIDU.items())[:N_VIDU]:
    cot = [('khung neo (thật)', vd['rgb'])]
    for nh in NH_VE:
        if nh in vd:
            cot += [(f'{nh}\ntự dựng', vd[nh][0]), (f'{nh}\nở cảnh thật', vd[nh][1])]
    r = DF[(DF.ten == ten) & DF.che_do.isin(['anh', '-'])].set_index('nhanh')
    fig, ax = plt.subplots(1, len(cot), figsize=(3.3 * len(cot), 2.6))
    for a, (t, im) in zip(ax, cot):
        a.imshow(im); a.axis('off')
        k = 'khung thật' if t.startswith('khung neo') else t.split('\n')[0]
        s = f'\nVEN {r.loc[k, "ven"]:.2f}' if ('cảnh thật' in t or k == 'khung thật') and k in r.index else ''
        a.set_title(t + s, fontsize=8)
    plt.suptitle(ten, fontsize=9); plt.tight_layout(); plt.savefig(f'{OUT}/vidu_{ten}_{MODE}.png', dpi=80); plt.show()
'''), co(r'''
import zipfile
from IPython.display import FileLink, display
_z = f'{WORK}/{TEN_TN}_{MODE}_{time.strftime("%Y%m%d_%H%M")}.zip'
with zipfile.ZipFile(_z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for r_, _, fs in os.walk(OUT):
        for f_ in fs:
            if f_.endswith(('.csv', '.png', '.json', '.log')) and '/data/' not in r_ + '/':
                zf.write(os.path.join(r_, f_), os.path.relpath(os.path.join(r_, f_), OUT))
print(_z, f'{os.path.getsize(_z) / 1e6:.1f} MB'); display(FileLink(os.path.relpath(_z, os.getcwd())))
''')]


if __name__ == '__main__':
    ghi(B1, 'tang_b1_canh')
    ghi(B2, 'tang_b2_bang2')
