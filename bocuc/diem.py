"""Hàm điểm cấu trúc theo vị trí chủ thể (thirds, center, balance, symmetry).

Đầu vào là bản đồ saliency của KHUNG đang xét (đã chiếu lại), không phải ảnh RGB.
Mọi toạ độ chuẩn hoá về [0, 1] theo cạnh khung.
"""
import numpy as np
import cv2
from .cauhinh import CH, TP


def centroid(S):
    """Trọng tâm (x, y) của bản đồ S và tổng khối lượng."""
    H, W = S.shape; t = S.sum()
    if t < 1e-6:
        return np.array([0.5, 0.5]), 0.0
    ys, xs = np.mgrid[0:H, 0:W]; p = S / t
    return np.array([((xs + 0.5) / W * p).sum(), ((ys + 0.5) / H * p).sum()]), float(t)


def components(Wm):
    """Các khối nổi bật: ngưỡng CH.COMP_THR × đỉnh, giữ khối ≥ CH.COMP_MIN tổng khối lượng.
    Trả list (khối lượng, toạ độ x trọng tâm)."""
    H, W = Wm.shape
    n, lab = cv2.connectedComponents((Wm > CH.COMP_THR * (Wm.max() + 1e-8)).astype(np.uint8))
    tot = Wm.sum() + 1e-8; out = []
    for k in range(1, n):
        m = lab == k; mass = Wm[m].sum()
        if mass / tot >= CH.COMP_MIN:
            xs = np.nonzero(m)[1]; out.append((mass, float(((xs + 0.5) / W * Wm[m]).sum() / mass)))
    return out


def m_thirds(U, Wm=None):
    """rot: exp(-(d/σ)²), d = trọng tâm U tới giao điểm 1/3 gần nhất, σ = CH.SIG_THIRDS."""
    c, t = centroid(U)
    return 0.0 if t < 1e-6 else float(np.exp(-(np.min(np.linalg.norm(TP - c, axis=1)) / CH.SIG_THIRDS) ** 2))


def m_center(U, Wm=None):
    """cen: exp(-(d/σ)²), d = trọng tâm U tới tâm khung, σ = CH.SIG_CENTER."""
    c, t = centroid(U)
    if t < 1e-6:
        return 0.0
    return float(np.exp(-(float(np.linalg.norm(c - np.array([0.5, 0.5]))) / CH.SIG_CENTER) ** 2))


def m_balance(U, Wm):
    """bal: 1 - |momen trái-phải quanh trục giữa| / (0,5 × tổng khối lượng); chỉ 1 khối thì × 0,5."""
    comp = components(Wm)
    if not comp:
        return 0.0
    M = sum(m for m, _ in comp); b = 1 - abs(sum(m * (x - 0.5) for m, x in comp)) / (0.5 * M)
    return float(max(0.0, b) * (1.0 if len(comp) >= 2 else 0.5))


def m_symmetry(U, Wm):
    Fm = Wm[:, ::-1]; d = (Wm + Fm).sum()
    return 0.0 if d < 1e-6 else float(1 - np.abs(Wm - Fm).sum() / d)


METRIC = {'thirds': m_thirds, 'center': m_center, 'balance': m_balance, 'symmetry': m_symmetry}


def at_side(M, side=None):
    side = CH.METRIC_SIDE if side is None else side
    h, w = M.shape; s = side / max(h, w)
    return M if abs(s - 1) < 1e-6 else cv2.resize(M, (max(4, round(w * s)), max(4, round(h * s))),
                                                  interpolation=cv2.INTER_AREA)


def measure(t, U, Wm):
    """Điểm của hàm `t` trên (U, W), sau khi thu về cạnh dài CH.METRIC_SIDE."""
    return METRIC[t](at_side(U), at_side(Wm))
