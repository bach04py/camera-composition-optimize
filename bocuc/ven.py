"""VEN (View Evaluation Net, Wei et al. CVPR 2018) — giám khảo của baseline Uchida."""
import os
import glob
import gzip
import io
import tarfile
import numpy as np
import cv2

_VEN = None
_DEV = 'cpu'
MEAN_NP = np.array([0.485, 0.456, 0.406], np.float32)
STD_NP = np.array([0.229, 0.224, 0.225], np.float32)

VEN_GLOBS = ['/kaggle/input/**/EvaluationNet.pth.tar', '/kaggle/input/**/*VGG*.pth.tar*',
             '/kaggle/input/**/*ven*.pth.tar*', '/kaggle/input/**/*VEN*.pth*',
             '/kaggle/input/**/best-*.pth.tar*', '/kaggle/working/ven/**/*.pth.tar*']
VEN_GDRIVE_ID = '1IXBtvwn8fMCmDRczQExIR3ZSDhinoqbi'
VEN_MIN_MB = 50


def _lop():
    import torch.nn as nn
    import torchvision

    class VENNet(nn.Module):
        def __init__(self, l1=1024, l2=512):
            super().__init__()
            self.features = torchvision.models.vgg16(weights=None).features
            self.classifier = nn.Sequential(nn.Linear(512 * 7 * 7, l1), nn.ReLU(True), nn.Dropout(),
                                            nn.Linear(l1, l2), nn.ReLU(True), nn.Dropout(), nn.Linear(l2, 1))

        def forward(self, x):
            return self.classifier(self.features(x).flatten(1))
    return VENNet


def tim_checkpoint(path=None, thu_muc_tai='/kaggle/working/ven'):
    if path:
        return path
    for pat in VEN_GLOBS:
        c = [f for f in sorted(glob.glob(pat, recursive=True)) if os.path.getsize(f) > VEN_MIN_MB * 1e6]
        if c:
            return c[0]
    try:
        import gdown
        os.makedirs(thu_muc_tai, exist_ok=True)
        gdown.download_folder(id=VEN_GDRIVE_ID, output=thu_muc_tai, quiet=True, use_cookies=False)
        c = [f for f in glob.glob(f'{thu_muc_tai}/**/*', recursive=True)
             if os.path.isfile(f) and os.path.getsize(f) > VEN_MIN_MB * 1e6]
        if c:
            return sorted(c)[0]
    except Exception as e:
        print('gdown lỗi:', repr(e)[:200])
    return None


def _stream(path):
    data = open(path, 'rb').read()
    if data[:2] == b'\x1f\x8b':
        data = gzip.decompress(data)
    try:
        tf = tarfile.open(fileobj=io.BytesIO(data))
        mem = sorted([m for m in tf.getmembers() if m.isfile()], key=lambda m: -m.size)
        if mem:
            return io.BytesIO(tf.extractfile(mem[0]).read())
    except tarfile.TarError:
        pass
    return io.BytesIO(data)


def nap_ven(path=None, device=None):
    global _VEN, _DEV
    import torch
    _DEV = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    ck = tim_checkpoint(path)
    assert ck, 'Không tìm thấy checkpoint VEN'
    obj, err = None, None
    for kw in [dict(weights_only=False), dict(weights_only=False, encoding='latin1')]:
        try:
            obj = torch.load(_stream(ck), map_location='cpu', **kw); break
        except Exception as e:
            err = e
    assert obj is not None, f'không đọc được VEN: {repr(err)[:300]}'
    sd = obj.get('state_dict', obj) if isinstance(obj, dict) else obj
    sd = {k.replace('single_pass_net.', '').replace('module.', ''): v for k, v in sd.items()}
    net = _lop()(); miss, _ = net.load_state_dict(sd, strict=False)
    assert len(miss) == 0, f'kiến trúc không khớp · thiếu {miss[:5]}'
    _VEN = net.to(_DEV).eval()
    print('VEN OK ·', ck)
    return _VEN


def dat_ven(fn):
    """Thay VEN bằng hàm rgb -> điểm (dùng cho kiểm thử)."""
    global _VEN
    _VEN = fn


def ven_score(rgb):
    if _VEN is None:
        raise RuntimeError('Chưa nạp VEN: gọi ven.nap_ven() trước.')
    if callable(_VEN) and not hasattr(_VEN, 'features'):
        return float(_VEN(rgb))
    import torch
    x = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.
    x = ((x - MEAN_NP) / STD_NP).transpose(2, 0, 1)[None]
    with torch.no_grad():
        return float(_VEN(torch.from_numpy(np.ascontiguousarray(x)).to(_DEV)))
