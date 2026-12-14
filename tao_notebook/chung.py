"""Phần chung của các bộ sinh notebook: khuôn ô, và đoạn lấy thư viện bocuc từ GitHub.

Mọi notebook bắt đầu bằng LAY_REPO: clone repo (hoặc pull nếu đã có), cài requirements.txt, thêm vào sys.path.
Chạy thử cục bộ: đặt biến môi trường BOCUC_LIB = thư mục repo, notebook dùng thẳng thư mục đó.
"""
import io
import json
import os

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # thư mục gốc của repo
NOTEBOOKS = os.path.join(GOC, 'notebooks')

# Địa chỉ repo: sửa MỘT chỗ này khi đổi tài khoản/fork, rồi chạy lại các bộ sinh.
REPO_URL = os.environ.get('BOCUC_REPO_URL', 'https://github.com/bach04py/camera-composition-optimize.git')
NHANH = 'main'


def nb(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"}, "language_info": {"name": "python"},
                                         "accelerator": "GPU"},
            "nbformat": 4, "nbformat_minor": 5}


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip('\n').splitlines(True)}


def co(s):
    return {"cell_type": "code", "metadata": {}, "source": s.strip('\n').splitlines(True),
            "execution_count": None, "outputs": []}


def ghi(cells, ten):
    os.makedirs(NOTEBOOKS, exist_ok=True)
    p = os.path.join(NOTEBOOKS, f'{ten}.ipynb')
    io.open(p, 'w', encoding='utf-8').write(json.dumps(nb(cells), ensure_ascii=False, indent=1))
    print('ghi', os.path.relpath(p, GOC), len(cells), 'ô')
    return p


LAY_REPO = r'''
# ---- thư viện bocuc: clone từ GitHub (lần sau chỉ pull) ----
REPO_URL, NHANH_GIT = '%(url)s', '%(nhanh)s'
import os, sys, glob, json, time, shutil, subprocess
WORK = '/kaggle/working' if os.path.isdir('/kaggle/working') else ('/content' if os.path.isdir('/content') else os.path.abspath('.'))
GIA = bool(os.environ.get('BOCUC_GIA'))          # chạy thử không GPU: mô hình giả
if os.environ.get('BOCUC_LIB'):                  # chạy thử cục bộ: dùng thẳng thư mục repo
    REPO_DIR = os.environ['BOCUC_LIB']
else:
    assert 'TEN_TAI_KHOAN' not in REPO_URL, 'Sửa REPO_URL thành địa chỉ repo GitHub của anh.'
    REPO_DIR = f'{WORK}/bocuc_repo'
    if os.path.isdir(f'{REPO_DIR}/.git'):
        subprocess.run(['git', '-C', REPO_DIR, 'pull', '-q', '--ff-only'], check=False)
    else:
        subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', NHANH_GIT, REPO_URL, REPO_DIR], check=True)
    _r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{REPO_DIR}/requirements.txt'],
                        capture_output=True, text=True)
    if _r.returncode: print(_r.stdout[-1500:], _r.stderr[-1500:])
sys.path.insert(0, REPO_DIR)
_c = subprocess.run(['git', '-C', REPO_DIR, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
import bocuc
print('bocuc', bocuc.ma_phien_ban(), '· commit', _c or '(không phải git)', '·', REPO_DIR)
''' % dict(url=REPO_URL, nhanh=NHANH)

# Phụ thuộc chạy thật (Kaggle đã có torch, cv2, pandas): U2Net qua onnxruntime, MoGe, tắt triton như các lượt trước.
PHU_THUOC = r'''
if not GIA:
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'triton'], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sys.modules['triton'] = None
    import torch, torch.utils._triton as _tt
    _tt.has_triton_package = lambda: False; _tt.has_triton = lambda: False
    print('torch', torch.__version__, '· GPU' if torch.cuda.is_available() else '· CPU (chậm)')
import scipy
assert scipy.__version__.startswith('1.15'), f'scipy {scipy.__version__}: cần 1.15.x (COBYLA đổi từ 1.16) -> Restart kernel rồi chạy lại ô này'
'''
