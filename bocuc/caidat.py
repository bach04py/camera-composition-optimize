"""Cài đặt môi trường dùng chung cho các notebook (Kaggle / Colab, có GPU).

- `kiem_torch()`: thử import torch trong tiến trình riêng; hỏng thì in chẩn đoán thay vì làm sập kernel.
- `giu_nguyen()`: ghi phiên bản torch/torchvision/numpy của máy ra file ràng buộc; mọi lệnh pip sau đó
  đi qua `pip()` nên không gói nào được đổi ba thư viện này.
- `cai_pytorch3d()`, `cai_gsplat()`: wheel dựng sẵn khớp torch/CUDA nếu có, không thì tự dựng/biên dịch.
- `lay_uchida()`: repo 3DViewOpt đúng commit + thư viện + trọng số (DPT, 3D Photo, VEN) + script uchida_tang.py.
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from importlib import metadata

UCHIDA_REPO = 'https://github.com/tai5863/3DViewOpt.git'
UCHIDA_COMMIT = '67aed061e8df4b1ca25f6be56b436d2ad408e50e'
_RANG_BUOC = None


def sh(cmd, cwd=None, check=True, log=print):
    r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    out = (r.stdout + r.stderr).strip()
    if out:
        log(out[-2500:])
    if check and r.returncode:
        raise RuntimeError(f'Lệnh lỗi ({r.returncode}): {cmd}')
    return r


def kiem_torch():
    r = subprocess.run([sys.executable, '-c', 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'],
                       capture_output=True, text=True)
    if r.returncode:
        print('python', sys.version, sys.executable)
        for p in ['torch', 'torchvision', 'numpy', 'triton']:
            try:
                print(p, metadata.version(p), metadata.distribution(p).locate_file(''))
            except metadata.PackageNotFoundError:
                print(p, 'chưa cài')
        raise RuntimeError('import torch lỗi ngay trong tiến trình mới:\n' + r.stderr[-1500:] +
                           '\n-> Restart session rồi chạy lại. Còn lỗi: gửi toàn bộ đầu ra ô này.')
    v, cu, ok = r.stdout.split()
    if ok != 'True':
        raise RuntimeError('Chưa bật GPU (Kaggle: Accelerator = GPU; Colab: Runtime -> GPU).')
    return v, cu


def giu_nguyen(work):
    global _RANG_BUOC
    _RANG_BUOC = os.path.join(work, 'giu_nguyen.txt')
    with open(_RANG_BUOC, 'w') as f:
        for p in ['torch', 'torchvision', 'numpy']:
            try:
                f.write(f'{p}=={metadata.version(p)}\n')
            except metadata.PackageNotFoundError:
                pass
    return open(_RANG_BUOC).read()


def pip(*goi, log=print):
    rb = ['-c', _RANG_BUOC] if _RANG_BUOC else []
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *rb, *goi], capture_output=True, text=True)
    if r.returncode:
        log((r.stdout + r.stderr)[-1500:])
    return r.returncode == 0


def _thu(code):
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()[-400:]


def _phien_ban():
    import torch
    return (torch.__version__.split('+')[0], 'cu' + (torch.version.cuda or '').replace('.', ''),
            f'cp{sys.version_info.major}{sys.version_info.minor}')


# ---------------------------------------------------------------- pytorch3d
def cai_pytorch3d(work, log=print):
    kiem = 'import torch, pytorch3d, pytorch3d._C; print(pytorch3d.__version__)'
    ok, msg = _thu(kiem)
    if not ok:
        whl = sorted(glob.glob('/kaggle/input/**/pytorch3d-*.whl', recursive=True) + glob.glob(f'{work}/wheels/pytorch3d-*.whl'))
        if whl:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', whl[-1]]); ok, msg = _thu(kiem)
    if not ok:
        tv, cu, py = _phien_ban(); base = 'https://miropsota.github.io/torch_packages_builder/pytorch3d/'
        try:
            html = urllib.request.urlopen(base, timeout=60).read().decode()
            links = [urllib.parse.unquote(h) for h in re.findall(r'href="([^"]+\.whl)"', html)]
            hop = [l for l in links if f'pt{tv}{cu}' in l and f'-{py}-' in l and 'linux_x86_64' in l]
            log(f'pytorch3d wheel khớp pt{tv}{cu} {py}: {[os.path.basename(h) for h in hop][-2:]}')
            if hop:
                url = hop[-1] if hop[-1].startswith('http') else urllib.parse.urljoin(base, hop[-1])
                subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', url]); ok, msg = _thu(kiem)
        except Exception as e:
            log(f'không lấy được danh sách wheel pytorch3d: {e}')
    if not ok:
        log('tự dựng pytorch3d (20–40 phút); wheel lưu ở WORK/wheels để lần sau dùng lại')
        os.environ['FORCE_CUDA'] = '1'; os.environ.setdefault('MAX_JOBS', '4')
        sh(f'{sys.executable} -m pip wheel --no-build-isolation --no-deps -w {work}/wheels '
           f'"git+https://github.com/facebookresearch/pytorch3d.git@stable"', log=log)
        sh(f'{sys.executable} -m pip install -q --no-deps {work}/wheels/pytorch3d-*.whl', log=log); ok, msg = _thu(kiem)
    if not ok:
        raise RuntimeError('Không cài được pytorch3d: ' + msg)
    log(f'pytorch3d {msg}')


# ---------------------------------------------------------------- gsplat
def cai_gsplat(log=print):
    """gsplat: wheel dựng sẵn (docs.gsplat.studio/whl) nếu có cho torch/CUDA này, không thì PyPI
    (biên dịch CUDA ở lần gọi đầu, 5–15 phút). Gọi thử một lần rasterization để biên dịch ngay ở đây."""
    kiem = ('import torch; from gsplat import rasterization; '
            'm=torch.randn(64,3,device="cuda")*0.1+torch.tensor([0,0,2.],device="cuda"); '
            'q=torch.nn.functional.normalize(torch.randn(64,4,device="cuda"),dim=-1); '
            's=torch.full((64,3),0.02,device="cuda"); o=torch.full((64,),0.8,device="cuda"); c=torch.rand(64,3,device="cuda"); '
            'K=torch.tensor([[[50.,0,32],[0,50,24],[0,0,1]]],device="cuda"); '
            'r,a,_=rasterization(m,q,s,o,c,torch.eye(4,device="cuda")[None],K,64,48); print(r.shape, float(a.mean()))')
    ok, msg = _thu('import gsplat')
    if not ok:
        tv, cu, _ = _phien_ban(); tag = 'pt' + ''.join(tv.split('.')[:2]) + cu
        if not pip('gsplat', '--index-url', f'https://docs.gsplat.studio/whl/{tag}', '--extra-index-url',
                   'https://pypi.org/simple', log=lambda *_: None):
            pip('gsplat', log=log)
        pip('ninja', 'jaxtyping', 'rich', log=log)
    import time
    t0 = time.time(); ok, msg = _thu(kiem)
    if not ok:
        raise RuntimeError('gsplat không chạy được (biên dịch CUDA hỏng?):\n' + msg)
    log(f'gsplat OK ({time.time() - t0:.0f} s, gồm biên dịch nếu có) · {msg}')


# ---------------------------------------------------------------- repo Uchida
def _tai(urls, dich, min_mb, log=print):
    if os.path.exists(dich) and os.path.getsize(dich) > min_mb * 1e6:
        return
    os.makedirs(os.path.dirname(dich), exist_ok=True)
    for u in urls:
        try:
            log(f'tải {u}'); urllib.request.urlretrieve(u, dich + '.part')
            if os.path.getsize(dich + '.part') > min_mb * 1e6:
                os.replace(dich + '.part', dich); return
            log('  file quá nhỏ, bỏ')
        except Exception as e:
            log(f'  lỗi: {e}')
    raise RuntimeError('Không tải được ' + dich)


def lay_uchida(work, thu_muc_ngoai, ven_ckpt=None, log=print):
    """Repo 3DViewOpt đúng commit, thư viện theo environment.yml (giữ torch của máy), trọng số, script bọc."""
    repo = os.path.join(work, '3DViewOpt')
    if not os.path.isdir(repo):
        sh(f'git clone -q {UCHIDA_REPO} {repo}', log=log)
    sh(f'git checkout -q {UCHIDA_COMMIT} && git checkout -q -- .', cwd=repo, log=log)
    pip('configargparse==1.7', 'optuna==4.2.1', 'cmaes==0.11.1', 'kornia==0.8.0', 'timm==1.0.15', 'gdown',
        'imageio', 'tensorboard', 'scikit-learn', log=log)
    _tai(['https://github.com/intel-isl/DPT/releases/download/1_0/dpt_hybrid-midas-501f0c75.pt'],
         f'{repo}/third_party/DPT/weights/dpt_hybrid-midas-501f0c75.pt', 400, log)
    for ten, mb in [('color-model.pth', 150), ('depth-model.pth', 150), ('edge-model.pth', 30)]:
        _tai([f'https://filebox.ece.vt.edu/~jbhuang/project/3DPhoto/model/{ten}',
              f'https://huggingface.co/camenduru/3d-photo-inpainting/resolve/main/{ten}'],
             f'{repo}/third_party/_3d_moments/inpainting_ckpts/{ten}', mb, log)
    vd = f'{repo}/third_party/VEN/weights/EvaluationNet.pth.tar'
    if not os.path.exists(vd):
        os.makedirs(os.path.dirname(vd), exist_ok=True)
        co = [ven_ckpt] if ven_ckpt else [f for f in glob.glob('/kaggle/input/**/EvaluationNet.pth.tar', recursive=True)
                                          if os.path.getsize(f) > 50e6]
        if co:
            shutil.copy(co[0], vd)
        else:
            d = os.path.dirname(vd)
            sh(f'gdown https://drive.google.com/uc?id=1IXBtvwn8fMCmDRczQExIR3ZSDhinoqbi -O {d}/model_params.tar.gz', log=log)
            sh(f'tar -xzf {d}/model_params.tar.gz -C {d} && mv {d}/model_params/EvaluationNet.pth.tar {d}/ '
               f'&& rm -r {d}/model_params.tar.gz {d}/model_params', log=log)
    shutil.copy(os.path.join(thu_muc_ngoai, 'uchida_tang.py'), repo)
    return repo


def chay_uchida(repo, data_dir, so_luot, log=print, loc_optuna=True):
    """Chạy main.py gốc qua uchida_tang.py (khoá h/w ratio = 1, bật log) trên một thư mục data."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', PYTHONUNBUFFERED='1')
    lenh = [sys.executable, 'uchida_tang.py', '--data_dir', data_dir, '--output_dir', './output', '--iaa_model', 'VEN',
            '--optimization', 'cmaes', '--lr', '0.01', '--iter', str(so_luot), '--w_mask', '10',
            '--max_image_num', '1000', '--adaptive_pts_radius', '--dpt_depth']
    p = subprocess.Popen(lenh, cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    nk = []
    for line in p.stdout:
        nk.append(line)
        if not (loc_optuna and line.startswith('[I ')):
            log(line.rstrip())
    p.wait()
    open(os.path.join(data_dir, 'uchida.log'), 'w').write(''.join(nk))
    return p.returncode
