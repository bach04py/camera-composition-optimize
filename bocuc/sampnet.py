"""SAMP-Net (Zhang, Niu, Zhang, BMVC 2021) — mô hình chấm BỐ CỤC thứ hai trong Bảng 2 của Tang et al.

Dựng mạng bằng mã gốc trong repo bcmi/Image-Composition-Assessment-Dataset-CADB (thư mục SAMPNet/),
trọng số phát hành samp_net.pth (~180 MB). Điểm = kỳ vọng của phân bố 5 mức (thang 1–5), đúng
`dist2ave` trong test.py. Bản đồ saliency = `detect_saliency` của cadb_dataset.py (spectral residual).

Các lượt trước gặp lệch tên khoá giữa checkpoint và mã: `_nap_trong_so` thử nạp thẳng, rồi ghép lại
theo hình dạng tensor và thứ tự; chỉ nhận khi KHÔNG còn khoá nào thiếu.
"""
import glob
import os
import subprocess
import sys

import numpy as np
import cv2

REPO = 'https://github.com/bcmi/Image-Composition-Assessment-Dataset-CADB.git'
URL_DROPBOX = ('https://www.dropbox.com/scl/fi/k1yuyhotuk9ky3m41iobg/samp_net.pth'
               '?rlkey=aoqqxv27wd5qqj3pytxki6vi3&st=0ffubx5d&dl=1')
GDRIVE_ID = '1sIcYr5cQGbxm--tCGaASmN0xtE_r-QUg'
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
_NET, _DEV = None, 'cpu'


def detect_saliency(img, scale=6, q_value=0.95, target_size=(224, 224)):
    """Nguyên văn cadb_dataset.detect_saliency (img: RGB uint8)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY); W, H = g.shape
    g = cv2.resize(g, (H // scale, W // scale), interpolation=cv2.INTER_AREA)
    F = np.fft.fft2(g); ph = np.angle(F); la = np.log(np.abs(F) + 1e-6)
    m = np.exp(la - cv2.blur(la, (3, 3))) * (np.cos(ph) + 1j * np.sin(ph))
    S = cv2.GaussianBlur(np.abs(np.fft.ifft2(m)) ** 2, (9, 9), 2.5)
    S = cv2.resize(S, target_size, interpolation=cv2.INTER_LINEAR)
    t = np.quantile(S.reshape(-1), q_value)
    if t > 0:
        S[S > t] = t; S = (S - S.min()) / t
    return S.astype(np.float32)


def _ma_nguon(thu_muc):
    rp = os.path.join(thu_muc, 'CADB_repo')
    if not os.path.isdir(rp):
        subprocess.run(['git', 'clone', '-q', '--depth', '1', REPO, rp], check=True)
    sp = os.path.join(rp, 'SAMPNet'); cf = os.path.join(sp, 'config.py'); s = open(cf).read()
    if 'assert os.path.exists(dataset_path)' in s:            # config.py đòi có bộ CADB ngay lúc import
        open(cf, 'w').write(s.replace('assert os.path.exists(dataset_path)', 'pass  # assert os.path.exists(dataset_path)'))
    if sp not in sys.path:
        sys.path.insert(0, sp)
    try:
        import einops  # noqa: F401  (samp_module.py cần)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'einops'], check=False)
    from config import Config
    from samp_net import SAMPNet
    return Config, SAMPNet


def tim_trong_so(thu_muc):
    """File samp_net.pth: ưu tiên bản đã Add Data, rồi Dropbox, rồi Google Drive."""
    for root in ['/kaggle/input', thu_muc]:
        for p in sorted(glob.glob(os.path.join(root, '**', '*.pth'), recursive=True)):
            if 'samp' in p.lower() and os.path.getsize(p) > 50e6:
                return p
    dich = os.path.join(thu_muc, 'samp_net.pth')
    try:
        import urllib.request
        urllib.request.urlretrieve(URL_DROPBOX, dich)
        if os.path.getsize(dich) > 50e6:
            return dich
    except Exception as e:
        print('  Dropbox lỗi:', repr(e)[:120])
    try:
        import gdown
        gdown.download(id=GDRIVE_ID, output=dich, quiet=True)
        if os.path.exists(dich) and os.path.getsize(dich) > 50e6:
            return dich
    except Exception as e:
        print('  Google Drive lỗi:', repr(e)[:120])
    return None


def _nap_trong_so(net, sd):
    """Nạp thẳng; lệch tên thì ghép theo (thứ tự, hình dạng). Trả số khoá còn thiếu."""
    mi, un = net.load_state_dict(sd, strict=False)
    mi, un = list(mi), list(un)
    if not mi:
        return 0
    msd = net.state_dict()
    if len(mi) == len(un):
        a, b = sorted(mi), sorted(un)
        if all(tuple(msd[x].shape) == tuple(sd[y].shape) for x, y in zip(a, b)):
            sd2 = {k: v for k, v in sd.items() if k not in un}
            sd2.update({x: sd[y] for x, y in zip(a, b)})
            mi, _ = net.load_state_dict(sd2, strict=False)
            return len(mi)
    return len(mi)


def nap_sampnet(thu_muc, device='cuda', log=print):
    """Dựng SAMP-Net và nạp trọng số. Trả True nếu dùng được (mọi khoá khớp, điểm trong thang 1–5)."""
    global _NET, _DEV
    import torch
    os.makedirs(thu_muc, exist_ok=True)
    Config, SAMPNet = _ma_nguon(thu_muc)
    wp = tim_trong_so(thu_muc)
    if wp is None:
        log('SAMP-Net: không tải được trọng số'); return False
    sd = torch.load(wp, map_location='cpu', weights_only=False)
    sd = sd.get('state_dict', sd) if isinstance(sd, dict) else sd
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    net = SAMPNet(Config(), pretrained=False)
    thieu = _nap_trong_so(net, sd)
    if thieu:
        log(f'SAMP-Net: còn thiếu {thieu} khoá sau khi ghép -> KHÔNG dùng'); return False
    _NET, _DEV = net.to(device).eval(), device
    a = np.zeros((120, 160, 3), np.uint8); a[30:90, 40:120] = 200
    b = np.tile(np.linspace(0, 255, 160, dtype=np.uint8)[None, :, None], (120, 1, 3))
    sa, sb = sampnet_score(a), sampnet_score(b)
    if not (1 <= sa <= 5 and 1 <= sb <= 5) or abs(sa - sb) < 1e-5:
        log(f'SAMP-Net: điểm thử bất thường ({sa:.3f}, {sb:.3f}) -> KHÔNG dùng'); _NET = None; return False
    log(f'SAMP-Net OK · {os.path.basename(wp)} · điểm thử {sa:.3f} / {sb:.3f}')
    return True


def dat_sampnet(fn):
    """Thay bằng hàm giả (kiểm thử)."""
    global sampnet_score
    sampnet_score = fn


def sampnet_score(rgb):
    if _NET is None:
        return np.nan
    import torch
    x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    s = detect_saliency(rgb)[None, None]
    with torch.no_grad():
        _, _, p = _NET(torch.from_numpy(np.ascontiguousarray(x)).to(_DEV), torch.from_numpy(s).to(_DEV))
    p = p.float().reshape(-1, 5)[0]
    return float((p * torch.arange(1, 6, dtype=torch.float32, device=p.device)).sum())
