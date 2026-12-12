"""Saliency: U2Net (ONNX) + spectral residual.

`U` = U2Net thuần, dùng cho thirds/center và cho vị trí chủ thể tham chiếu.
`W` = trộn U2Net và spectral residual (trọng số CH.W_SR), dùng cho balance/symmetry.
"""
import os
import urllib.request
import numpy as np
import cv2
from .cauhinh import CH

_U2 = None
_URL = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/{}.onnx'


def nap_u2net(thu_muc, ten=None):
    """Tải (nếu chưa có) và nạp U2Net. Gọi một lần ở đầu notebook."""
    global _U2
    import onnxruntime as ort
    ten = ten or CH.SAL_MODEL
    os.makedirs(thu_muc, exist_ok=True)
    p = os.path.join(thu_muc, f'{ten}.onnx')
    if not os.path.exists(p):
        urllib.request.urlretrieve(_URL.format(ten), p)
    _U2 = ort.InferenceSession(p, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    return _U2


def dat_u2net(fn):
    """Thay U2Net bằng một hàm rgb -> bản đồ [0,1] (dùng cho kiểm thử)."""
    global _U2
    _U2 = fn


def sal_u2(rgb):
    if _U2 is None:
        raise RuntimeError('Chưa nạp U2Net: gọi saliency.nap_u2net(thu_muc) trước.')
    if callable(_U2) and not hasattr(_U2, 'run'):
        return _U2(rgb)
    h, w = rgb.shape[:2]
    x = cv2.resize(rgb, (320, 320)).astype(np.float32) / 255.
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    y = _U2.run(None, {_U2.get_inputs()[0].name: x})[0][0, 0]
    y = (y - y.min()) / (y.max() - y.min() + 1e-8)
    return cv2.resize(y, (w, h)).astype(np.float32)


def sal_sr(rgb, n=64):
    h, w = rgb.shape[:2]
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (n, n)).astype(np.float32)
    Ff = np.fft.fft2(g); A = np.log(np.abs(Ff) + 1e-8); P = np.angle(Ff)
    S = np.abs(np.fft.ifft2(np.exp((A - cv2.blur(A, (3, 3))) + 1j * P))) ** 2
    S = cv2.GaussianBlur(S, (9, 9), 2.5); S = (S - S.min()) / (S.max() - S.min() + 1e-8)
    return cv2.resize(S.astype(np.float32), (w, h))


def maps(rgb):
    """Trả (U, W)."""
    U = sal_u2(rgb); R = sal_sr(rgb); W = (1 - CH.W_SR) * U + CH.W_SR * R
    return U, (W / (W.max() + 1e-8)).astype(np.float32)
