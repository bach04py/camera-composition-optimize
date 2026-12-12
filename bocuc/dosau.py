"""Độ sâu một ảnh: MoGe -> đám mây điểm theo từng pixel + nội tại camera."""
import numpy as np
from .cauhinh import CH

_MOGE = None
_DEV = 'cpu'


def nap_moge(device=None, model_id=None):
    global _MOGE, _DEV
    import torch
    try:
        from moge.model.v1 import MoGeModel
    except ImportError:
        from moge.model import MoGeModel
    _DEV = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    _MOGE = MoGeModel.from_pretrained(model_id or CH.MOGE_ID).to(_DEV).eval()
    return _MOGE


def dat_moge(fn):
    """Thay MoGe bằng hàm rgb -> (P HxWx3, mask HxW, K 3x3 chuẩn hoá) (dùng cho kiểm thử)."""
    global _MOGE
    _MOGE = fn


def moge(rgb):
    """Trả (P, mask, K). P: điểm 3D mỗi pixel; K: nội tại chuẩn hoá theo cạnh ảnh."""
    if _MOGE is None:
        raise RuntimeError('Chưa nạp MoGe: gọi dosau.nap_moge() trước.')
    if callable(_MOGE) and not hasattr(_MOGE, 'infer'):
        return _MOGE(rgb)
    import torch
    with torch.no_grad():
        o = _MOGE.infer(torch.tensor(rgb / 255., dtype=torch.float32, device=_DEV).permute(2, 0, 1))
    return (o['points'].cpu().numpy().astype(np.float32), o['mask'].cpu().numpy().astype(bool),
            o['intrinsics'].cpu().numpy())
