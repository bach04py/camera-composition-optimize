"""Sinh notebook chạy NGUYÊN BẢN repo Uchida et al. (ICASSP 2025) trên Kaggle hoặc Colab.

Không sửa logic của repo. Chỉ thay phần môi trường: không dùng conda, cài pytorch3d bằng wheel dựng sẵn
(hoặc tự dựng), tải trọng số với link dự phòng, bỏ CUDA_VISIBLE_DEVICES=2 trong main.sh.
Tuỳ chọn GHI_THAM_SO bật ghi log từng lượt thử (chỉ thêm ghi file, không đổi thuật toán) để xem góc đã chọn.
"""
import json
import os
import sys

COMMIT = '67aed061e8df4b1ca25f6be56b436d2ad408e50e'

cells = []
md = lambda s: cells.append(('markdown', s.strip('\n')))
code = lambda s: cells.append(('code', s.strip('\n')))

md(r'''
# Chạy lại nguyên bản 3DViewOpt (Uchida, Kanamori, Endo, ICASSP 2025)

Repo: https://github.com/tai5863/3DViewOpt (commit `67aed06`). Paper: https://arxiv.org/abs/2405.16443

Notebook này chạy **đúng `main.py` của tác giả** với tham số trong `main.sh`:
`--iaa_model VEN --optimization cmaes --lr 0.01 --iter 2000 --w_mask 10 --max_image_num 10 --adaptive_pts_radius --dpt_depth`.

Khác bản gốc **chỉ ở môi trường**:
- không dùng conda; pytorch3d cài từ wheel dựng sẵn khớp torch/CUDA của máy, không có thì tự dựng;
- trọng số 3D Photo tải từ link gốc của tác giả, hỏng thì lấy bản sao trên Hugging Face;
- bỏ `CUDA_VISIBLE_DEVICES=2` (máy Kaggle/Colab chỉ có GPU số 0).

Tuỳ chọn `GHI_THAM_SO = True`: bật ghi log từng lượt thử của Optuna để biết góc tốt nhất (yaw, pitch, roll, tx, ty, tz, fov, h_ratio, w_ratio).
Chỉ đổi một chữ `False` → `True` ở `saving_option` trong `main.py`; ô cài đặt in `git diff` để kiểm tra.

**Bật GPU** (Kaggle: Accelerator = GPU T4/P100; Colab: Runtime → GPU) và **Internet**. Chạy `MODE='smoke'` trước.
''')

code(r'''
# ===== cấu hình =====
MODE = 'smoke'            # 'smoke': 4 ảnh demo, 60 lượt thử  |  'full': đúng main.sh (2000 lượt, tối đa 10 ảnh)
GHI_THAM_SO = True        # ghi log từng lượt để lấy tham số camera tốt nhất (không đổi thuật toán)

THAM_SO = dict(smoke=dict(iter=60, max_image_num=4), full=dict(iter=2000, max_image_num=10))[MODE]
LENH = ['--data_dir', './data', '--output_dir', './output', '--iaa_model', 'VEN', '--optimization', 'cmaes',
        '--lr', '0.01', '--iter', str(THAM_SO['iter']), '--w_mask', '10',
        '--max_image_num', str(THAM_SO['max_image_num']), '--adaptive_pts_radius', '--dpt_depth']

import os, sys, glob, subprocess, shutil, time, json, re
KAGGLE = os.path.exists('/kaggle/working')
WORK = '/kaggle/working' if KAGGLE else '/content'
REPO = f'{WORK}/3DViewOpt'
COMMIT = '67aed061e8df4b1ca25f6be56b436d2ad408e50e'
print('Môi trường:', 'Kaggle' if KAGGLE else 'Colab/khác', '| WORK =', WORK, '| MODE =', MODE)

def sh(cmd, cwd=None, check=True):
    print('$', cmd)
    r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    out = (r.stdout + r.stderr).strip()
    if out: print(out[-3000:])
    if check and r.returncode: raise RuntimeError(f'Lệnh lỗi ({r.returncode}): {cmd}')
    return r

# Kiểm tra torch trong tiến trình riêng trước: torch hỏng thì in chẩn đoán thay vì làm sập kernel
from importlib import metadata
r = subprocess.run([sys.executable, '-c', 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'],
                   capture_output=True, text=True)
if r.returncode:
    print('python', sys.version, '\n', sys.executable)
    for p in ['torch', 'torchvision', 'numpy', 'triton']:
        try: print(p, metadata.version(p), metadata.distribution(p).locate_file(''))
        except metadata.PackageNotFoundError: print(p, 'chưa cài')
    raise RuntimeError('import torch lỗi ngay trong tiến trình mới:\n' + r.stderr[-1500:] +
                       '\n→ Restart session rồi chạy lại ô này. Còn lỗi: gửi toàn bộ đầu ra ô này.')
import torch
assert torch.cuda.is_available(), 'Chưa bật GPU: repo gốc chỉ chạy trên CUDA.'
print('torch', torch.__version__, '| CUDA', torch.version.cuda, '|', torch.cuda.get_device_name(0),
      '| python', sys.version.split()[0])
# Giữ nguyên torch/torchvision/numpy của máy: mọi lệnh pip về sau đều bị ràng buộc bởi file này
with open(f'{WORK}/giu_nguyen.txt', 'w') as f:
    for p in ['torch', 'torchvision', 'numpy']:
        try: f.write(f'{p}=={metadata.version(p)}\n')
        except metadata.PackageNotFoundError: pass
print(open(f'{WORK}/giu_nguyen.txt').read())
''')

code(r'''
# ===== lấy repo đúng commit =====
if not os.path.exists(REPO):
    sh(f'git clone https://github.com/tai5863/3DViewOpt.git {REPO}')
sh(f'git checkout -q {COMMIT}', cwd=REPO)
sh('git log -1 --format="%H %ci %s"', cwd=REPO)

if GHI_THAM_SO:
    p = f'{REPO}/main.py'; s = open(p).read()
    cu = "saver = ResultManager(args, data, out_folder, optimization, saving_option={'gif': False, 'video': False, 'tensorboard': False, 'logs': False})\n            optimize_optuna("
    moi = cu.replace("'logs': False", "'logs': True")
    if cu in s:
        open(p, 'w').write(s.replace(cu, moi))
else:
    sh('git checkout -q main.py', cwd=REPO)
sh('git diff --stat; git diff', cwd=REPO, check=False)
''')

code(r'''
# ===== thư viện (bản theo environment.yml của tác giả, trừ torch dùng sẵn của máy) =====
sh(f'pip install -q -c {WORK}/giu_nguyen.txt configargparse==1.7 optuna==4.2.1 cmaes==0.11.1 kornia==0.8.0 '
   'timm==1.0.15 gdown==5.2.0 imageio tensorboard')

def co_pytorch3d():
    r = subprocess.run([sys.executable, '-c', 'import torch, pytorch3d, pytorch3d._C; print(pytorch3d.__version__)'],
                       capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]

ok, msg = co_pytorch3d()
if not ok:
    # (1) wheel đã lưu từ lượt trước (Add Data dataset chứa file .whl)
    whl = sorted(glob.glob('/kaggle/input/**/pytorch3d-*.whl', recursive=True) + glob.glob(f'{WORK}/wheels/pytorch3d-*.whl'))
    if whl:
        sh(f'pip install -q --no-deps "{whl[-1]}"', check=False); ok, msg = co_pytorch3d()
if not ok:
    # (2) wheel dựng sẵn khớp torch/CUDA/python (github.com/MiroPsota/torch_packages_builder)
    import urllib.request, urllib.parse
    tv = torch.__version__.split('+')[0]; cu = 'cu' + torch.version.cuda.replace('.', '')
    py = f'cp{sys.version_info.major}{sys.version_info.minor}'
    try:
        html = urllib.request.urlopen('https://miropsota.github.io/torch_packages_builder/pytorch3d/', timeout=60).read().decode()
        links = [urllib.parse.unquote(h) for h in re.findall(r'href="([^"]+\.whl)"', html)]
        hop = [l for l in links if f'pt{tv}{cu}' in l and f'-{py}-' in l and 'linux_x86_64' in l]
        print('wheel khớp:', [os.path.basename(h) for h in hop][-3:])
        if hop:
            url = hop[-1] if hop[-1].startswith('http') else urllib.parse.urljoin('https://miropsota.github.io/torch_packages_builder/pytorch3d/', hop[-1])
            sh(f'pip install -q --no-deps "{url}"', check=False); ok, msg = co_pytorch3d()
    except Exception as e:
        print('Không lấy được danh sách wheel dựng sẵn:', e)
if not ok:
    # (3) tự dựng (20–40 phút). Wheel lưu vào WORK/wheels: tải về, tạo dataset, lần sau không phải dựng lại.
    print('Tự dựng pytorch3d từ mã nguồn (lâu)...')
    os.environ['FORCE_CUDA'] = '1'; os.environ.setdefault('MAX_JOBS', '4')
    sh(f'pip wheel --no-build-isolation --no-deps -w {WORK}/wheels "git+https://github.com/facebookresearch/pytorch3d.git@stable"')
    sh(f'pip install -q --no-deps {WORK}/wheels/pytorch3d-*.whl'); ok, msg = co_pytorch3d()
assert ok, 'Không cài được pytorch3d: ' + msg
print('pytorch3d', msg)
''')

code(r'''
# ===== trọng số (theo download.sh, có link dự phòng) =====
import urllib.request
def tai(urls, dich, min_mb):
    if os.path.exists(dich) and os.path.getsize(dich) > min_mb * 1e6:
        return print('có sẵn', dich)
    os.makedirs(os.path.dirname(dich), exist_ok=True)
    for u in urls:
        try:
            print('tải', u); urllib.request.urlretrieve(u, dich + '.part')
            if os.path.getsize(dich + '.part') > min_mb * 1e6:
                return os.replace(dich + '.part', dich)
            print('  file quá nhỏ, bỏ')
        except Exception as e:
            print('  lỗi:', e)
    raise RuntimeError('Không tải được ' + dich)

tai(['https://github.com/intel-isl/DPT/releases/download/1_0/dpt_hybrid-midas-501f0c75.pt'],
    f'{REPO}/third_party/DPT/weights/dpt_hybrid-midas-501f0c75.pt', 400)
for ten, mb in [('color-model.pth', 150), ('depth-model.pth', 150), ('edge-model.pth', 30)]:
    tai([f'https://filebox.ece.vt.edu/~jbhuang/project/3DPhoto/model/{ten}',
         f'https://huggingface.co/camenduru/3d-photo-inpainting/resolve/main/{ten}'],
        f'{REPO}/third_party/_3d_moments/inpainting_ckpts/{ten}', mb)

# VEN: ưu tiên checkpoint đã có trong /kaggle/input (cùng file Google Drive id trong download.sh)
ven_dich = f'{REPO}/third_party/VEN/weights/EvaluationNet.pth.tar'
if not os.path.exists(ven_dich):
    os.makedirs(os.path.dirname(ven_dich), exist_ok=True)
    co = [f for f in glob.glob('/kaggle/input/**/EvaluationNet.pth.tar', recursive=True) if os.path.getsize(f) > 50e6]
    if co:
        shutil.copy(co[0], ven_dich); print('VEN lấy từ', co[0])
    else:
        d = f'{REPO}/third_party/VEN/weights'
        sh(f'gdown https://drive.google.com/uc?id=1IXBtvwn8fMCmDRczQExIR3ZSDhinoqbi -O {d}/model_params.tar.gz')
        sh(f'tar -xzf {d}/model_params.tar.gz -C {d} && mv {d}/model_params/EvaluationNet.pth.tar {d}/ '
           f'&& rm -r {d}/model_params.tar.gz {d}/model_params')
assert os.path.getsize(ven_dich) > 50e6
sh(f'ls -la {REPO}/third_party/DPT/weights {REPO}/third_party/_3d_moments/inpainting_ckpts {REPO}/third_party/VEN/weights')
''')

md(r'''
## Chạy `main.py`

Ảnh vào: 4 ảnh GAICD tác giả để trong `data/input`, bản đã nới khung bằng Photoshop trong `data/outpainted`.
Kết quả nằm ở `data/output/`: `init/` (ảnh dựng ở góc ban đầu), `optimized/` (góc tốt nhất), `mask/`, `logs/*.json` (điểm VEN, thời gian).
''')

code(r'''
OUT = f'{REPO}/data/output'
if os.path.exists(OUT): shutil.rmtree(OUT)
os.makedirs(f'{OUT}/logs/json', exist_ok=True)      # repo không tự tạo thư mục này khi bật log
env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', PYTHONUNBUFFERED='1')
t0 = time.time()
with open(f'{WORK}/uchida_{MODE}.log', 'w') as lg:
    p = subprocess.Popen([sys.executable, 'main.py'] + LENH, cwd=REPO, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        lg.write(line)
        if not line.startswith('[I '):            # bỏ dòng log từng trial của Optuna cho gọn
            print(line, end='')
    p.wait()
print(f'\nmã thoát {p.returncode} | tổng {time.time() - t0:.0f} s (gồm nạp mô hình và DPT)')
assert p.returncode == 0, f'Lỗi, xem {WORK}/uchida_{MODE}.log'
''')

code(r'''
# ===== kết quả: điểm VEN, thời gian, tham số camera tốt nhất =====
import pandas as pd, numpy as np
kq = {}
for f in glob.glob(f'{OUT}/logs/lr-*.json'):
    kq.update(json.load(open(f)))
DF = pd.DataFrame(kq).T.drop(columns=['original_score'])   # repo không bao giờ gán trường này (luôn 0)
DF['tăng VEN'] = DF.final_score - DF.initial_score

if GHI_THAM_SO:
    for ten in DF.index:
        fs = sorted(glob.glob(f'{OUT}/logs/json/{ten}_*.json'))
        if not fs: continue
        L = json.load(open(fs[-1])); best = int(DF.loc[ten, 'best_id'])
        r = [v for d in L for k, v in d.items() if k == f'iter{best}'][0]
        DF.loc[ten, 'yaw°'] = np.degrees(r['euler_angles']['yaw']); DF.loc[ten, 'pitch°'] = np.degrees(r['euler_angles']['pitch'])
        DF.loc[ten, 'roll°'] = np.degrees(r['euler_angles']['roll'])
        for k in ['tx', 'ty', 'tz']: DF.loc[ten, k] = r['trans'][k]
        DF.loc[ten, 'fov°'] = np.degrees(r['fov']); DF.loc[ten, 'h_ratio'] = r['h_ratio']; DF.loc[ten, 'w_ratio'] = r['w_ratio']
        DF.loc[ten, 'mask_loss'] = r['mask_loss']; DF.loc[ten, 'số lượt'] = len(L)
pd.set_option('display.width', 200)
print(DF.round(3).to_string())
print(f"\nthời gian tối ưu trung bình: {DF.e_time.mean():.1f} s/ảnh ({MODE}, {THAM_SO['iter']} lượt tối đa, dừng sớm sau 500 lượt không cải thiện)")
DF.to_csv(f'{WORK}/uchida_goc_{MODE}.csv')
''')

code(r'''
# ===== xem ảnh: gốc | đã nới khung (Photoshop) | dựng ở góc ban đầu | góc tốt nhất | mặt nạ phủ =====
import matplotlib.pyplot as plt, imageio.v2 as iio
for ten in DF.index:
    cot = [('ảnh gốc', glob.glob(f'{REPO}/data/input/{ten}.*')[0]),
           ('nới khung', glob.glob(f'{REPO}/data/outpainted/{ten}.*')[0]),
           (f"góc ban đầu  VEN {DF.loc[ten, 'initial_score']:.2f}", f'{OUT}/init/{ten}.png'),
           (f"góc tốt nhất  VEN {DF.loc[ten, 'final_score']:.2f}", f'{OUT}/optimized/{ten}.png'),
           ('mặt nạ phủ', f'{OUT}/mask/{ten}.png')]
    fig, ax = plt.subplots(1, 5, figsize=(22, 4.2))
    for a, (t, f) in zip(ax, cot):
        a.imshow(iio.imread(f), cmap='gray', vmin=0, vmax=255)   # vmin/vmax: mặt nạ phủ kín (toàn 255) hiện trắng, không đen
        a.set_title(t, fontsize=10); a.axis('off')
    fig.suptitle(ten); plt.tight_layout(); plt.savefig(f'{WORK}/uchida_{ten}_{MODE}.png', dpi=80); plt.show()
''')

md(r'''
## Nhiều ví dụ cùng lúc

Mỗi hàng một ảnh: ảnh gốc, góc ban đầu, góc tốt nhất (kèm tham số camera đã chọn), và điểm VEN của từng lượt thử CMA-ES.
Dải tối dưới/trên ảnh ở góc tốt nhất là phần **nới khung** (Photoshop bịa ra), không có trong ảnh gốc.
''')

code(r'''
# ===== lưới ví dụ: gốc | góc ban đầu | góc tốt nhất | VEN theo lượt =====
def nhan_tham_so(ten):
    if not GHI_THAM_SO or 'yaw°' not in DF or pd.isna(DF.loc[ten, 'yaw°']):
        return ''
    r = DF.loc[ten]
    return (f"\nyaw {r['yaw°']:+.1f}° pitch {r['pitch°']:+.1f}° roll {r['roll°']:+.1f}° fov {r['fov°']:.1f}°"
            f"\nt=({r.tx:+.2f},{r.ty:+.2f},{r.tz:+.2f})  khung h×{r.h_ratio:.2f} w×{r.w_ratio:.2f}")

n = len(DF)
fig, ax = plt.subplots(n, 4, figsize=(20, 4.3 * n), squeeze=False,
                       gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
for i, ten in enumerate(DF.index):
    r = DF.loc[ten]
    anh = [('ảnh gốc', glob.glob(f'{REPO}/data/input/{ten}.*')[0]),
           (f'góc ban đầu  VEN {r.initial_score:.2f}', f'{OUT}/init/{ten}.png'),
           (f'góc tốt nhất  VEN {r.final_score:.2f}' + nhan_tham_so(ten), f'{OUT}/optimized/{ten}.png')]
    for a, (t, f) in zip(ax[i, :3], anh):
        a.imshow(iio.imread(f)); a.set_title(t, fontsize=9); a.axis('off')
    ax[i, 0].set_ylabel(ten)
    a = ax[i, 3]
    fs = sorted(glob.glob(f'{OUT}/logs/json/{ten}_*.json')) if GHI_THAM_SO else []
    if fs:
        L = [v for d in json.load(open(fs[-1])) for v in d.values()]
        ven = np.array([v['pred_score'] for v in L]); tong = np.array([v['total_loss'] for v in L])
        a.plot(ven, '.', ms=3, color='0.6', label='VEN từng lượt')
        a.plot(np.maximum.accumulate(tong), color='C3', lw=1.5, label='mục tiêu tốt nhất (VEN − 10·phạt)')
        a.axvline(int(r.best_id), color='C0', ls='--', lw=1, label=f'lượt chọn #{int(r.best_id)}')
        a.set_xlabel('lượt thử'); a.legend(fontsize=8, loc='lower right'); a.set_title(f'{ten}: {len(L)} lượt', fontsize=9)
    else:
        a.axis('off')
plt.tight_layout(); plt.savefig(f'{WORK}/uchida_vidu_{MODE}.png', dpi=70); plt.show()
''')

code(r'''
sh(f'cd {WORK} && rm -f uchida_goc_{MODE}.zip && zip -qr uchida_goc_{MODE}.zip 3DViewOpt/data/output '
   f'uchida_{MODE}.log uchida_goc_{MODE}.csv uchida_*_{MODE}.png')
print('Tải về:', f'{WORK}/uchida_goc_{MODE}.zip')
if glob.glob(f'{WORK}/wheels/pytorch3d-*.whl'):
    print('Có wheel pytorch3d tự dựng trong', f'{WORK}/wheels', '→ tải về và tạo dataset để lần sau khỏi dựng lại.')
''')


def build(path):
    nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(
        kernelspec=dict(name='python3', display_name='Python 3', language='python'),
        language_info=dict(name='python'), accelerator='GPU'), cells=[])
    for i, (t, s) in enumerate(cells):
        c = dict(cell_type=t, metadata={}, source=s.splitlines(keepends=True), id=f'c{i:02d}')
        if t == 'code':
            c.update(outputs=[], execution_count=None)
        nb['cells'].append(c)
    json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print('ghi', path, len(cells), 'ô')


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from chung import NOTEBOOKS
    build(sys.argv[1] if len(sys.argv) > 1 else os.path.join(NOTEBOOKS, 'uchida_goc.ipynb'))
