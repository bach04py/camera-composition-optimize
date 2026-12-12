"""Tìm góc: lưới thô + COBYLA, dưới ràng buộc lỗ / phần bịa / giữ chủ thể.

`View(sc)` chiếu và chấm một góc, có bộ nhớ đệm. `search(view, g, f)` trả góc có điểm cao nhất.
Đề xuất: f = gscore(c, g) (hàm cấu trúc của kiểu g). Uchida: f = VEN đã chuẩn hoá (xem `ham_ven`).
"""
import numpy as np
from scipy.optimize import minimize
from .cauhinh import CH, TP, TYPES, POS_MET, ALL_MET, LINE_MET
from .hinhhoc import reproject, carry, render, inpaint, to_params
from .diem import centroid, at_side, measure
from .duong import line_metrics
from . import ven as _ven


class View:
    """Chấm một góc x (4 số chuẩn hoá) trên cảnh sc. Kết quả lưu trong self.cache theo khoá đã làm tròn."""

    def __init__(self, sc, ven_fn=None):
        self.sc, self.cache, self.rw = sc, {}, {}
        self.ven_fn = ven_fn          # None -> VEN trên ảnh dựng đã vá TELEA (như các lượt luận văn)

    def key(self, x):
        return tuple(np.round(np.clip(np.asarray(x, float), -1, 1), 4))

    def __call__(self, x, need_ven=False):
        k = self.key(x); sc = self.sc
        if k not in self.cache:
            src = reproject(sc, *to_params(np.array(k))); Uv, Wv = carry(sc['U'], src), carry(sc['W'], src)
            cen, _ = centroid(at_side(Uv))
            self.cache[k] = dict(src=src, Uv=Uv, Wv=Wv, hole=float(np.mean(src < 0)),
                                 fake=float(carry(sc['F'], src).mean()),
                                 keep=float(Uv.sum() / (sc['Usum0'] + 1e-8)),
                                 d3=float(np.min(np.linalg.norm(TP - cen, axis=1))),
                                 **line_metrics(sc, *to_params(np.array(k))),
                                 **{m: measure(m, Uv, Wv) for m in POS_MET})
        c = self.cache[k]
        if need_ven and k not in self.rw:
            if self.ven_fn is None:
                self.rw[k] = _ven.ven_score(inpaint(render(sc, c['src'], (0, 0, 0)), c['src']))
            else:
                self.rw[k] = self.ven_fn(sc, c['src'])
        return dict(c, ven=self.rw.get(k, np.nan), _k=k)


def full_x(z, g):
    x = np.zeros(4); x[list(CH.ACTIVE_G[g])] = np.clip(z, -1, 1)
    return x


def grid_points(g):
    """Lưới thô trên các trục của kiểu g: GRID[0] × GRID[1] (2 trục) hoặc n³ (3 trục)."""
    ax = CH.ACTIVE_G[g]
    if len(ax) == 2:
        return [full_x(np.array([a, b]), g) for a in np.linspace(-1, 1, CH.GRID[0])
                for b in np.linspace(-1, 1, CH.GRID[1])]
    n = max(3, int(round((CH.GRID[0] * CH.GRID[1]) ** (1 / 3))))
    r = np.linspace(-1, 1, n)
    return [full_x(np.array([a, b, c]), g) for a in r for b in r for c in r]


def gscore(c, g):
    """Điểm cấu trúc của kiểu g. 'all'/'all2' = trung bình các hàm sau khi chia CH.METRIC_SCALE."""
    if g in ('all', 'all2'):
        v = [c[m] / CH.METRIC_SCALE[m] for m in TYPES]
    else:
        v = [c[m] for m in CH.GROUP_METRICS[g]]
    v = [x for x in v if np.isfinite(x)]
    return float(np.mean(v)) if v else 0.0


def feasible(c, hole_max=None, fake_max=None):
    hole_max = CH.HOLE_MAX if hole_max is None else hole_max
    fake_max = CH.FAKE_MAX if fake_max is None else fake_max
    return c['hole'] <= hole_max and c['keep'] >= CH.KEEP_MIN and c['fake'] <= fake_max


def search(view, g, f, need_ven=False, hole_max=None, fake_max=None, nhat_ky=None):
    """Giai đoạn 1: thử hết lưới. Giai đoạn 2: COBYLA từ góc tốt nhất, tối đa CH.COBYLA_ITERS lần gọi.

    Góc vượt trần lỗ/bịa bị gán -1e6 (loại). Thiếu chủ thể (< KEEP_MIN) bị phạt mềm.
    Trả góc có giá trị cao nhất đã gặp. `nhat_ky` (list) nếu truyền vào sẽ ghi (x, giá trị) mọi lần thử.
    """
    hole_max = CH.HOLE_MAX if hole_max is None else hole_max
    fake_max = CH.FAKE_MAX if fake_max is None else fake_max
    best = {'obj': -1e18, 'x': np.zeros(4)}
    ax = list(CH.ACTIVE_G[g])

    def obj(z):
        x = full_x(z, g); c = view(x, need_ven)
        pen = CH.LAMBDA_KEEP * max(0.0, CH.KEEP_MIN - c['keep'])
        viol = max(0.0, c['hole'] - hole_max) + max(0.0, c['fake'] - fake_max)
        val = (-1e6 - 100.0 * viol - pen) if viol > 0 else f(c) - pen
        if val > best['obj']:
            best.update(obj=val, x=x.copy())
        if nhat_ky is not None:
            nhat_ky.append((x.copy(), val))
        return val

    for x in grid_points(g):
        obj(x[ax])
    cons = [{'type': 'ineq', 'fun': (lambda z, i=i: 1 - abs(z[i]))} for i in range(len(ax))]
    minimize(lambda z: -obj(z), best['x'][ax], method='COBYLA', constraints=cons,
             options={'rhobeg': CH.COBYLA_RHOBEG, 'maxiter': CH.COBYLA_ITERS})
    return best['x']


def ham_ven(view, g):
    """Hàm điểm của baseline Uchida: VEN chuẩn hoá theo trung bình/độ lệch trên lưới của chính ảnh đó."""
    Gv = [view(x_, True)['ven'] for x_ in grid_points(g)]
    mu, sg = float(np.mean(Gv)), float(np.std(Gv) + 1e-6)
    return lambda c: (c['ven'] - mu) / sg


def de_xuat(view, g, **kw):
    """Pipeline đề xuất: tìm góc theo hàm cấu trúc của kiểu g."""
    return search(view, g, lambda c: gscore(c, g), False, **kw)


def uchida(view, g, **kw):
    """Baseline Uchida (rút gọn): tìm góc theo VEN, cùng trục, cùng ràng buộc, cùng vòng tìm."""
    return search(view, g, ham_ven(view, g), True, **kw)


def khong_phan_loai(view, **kw):
    """Không dùng gì từ bước phân loại: trung bình mọi hàm, 3 trục yaw + pitch + tx."""
    return search(view, 'all', lambda c: gscore(c, 'all'), False, **kw)


def ngau_nhien(view, g, rs, n=60):
    ax = list(CH.ACTIVE_G[g])
    for _ in range(n):
        x = np.zeros(4); x[ax] = rs.uniform(-1, 1, len(ax))
        if feasible(view(x)):
            return x
    return np.zeros(4)


def tinh_thang(cac_anh, maps_fn, detect_lines_fn=None, line_parts=None):
    """Đặt CH.METRIC_SCALE = phân vị 90 của mỗi hàm trên `cac_anh` (list ảnh RGB đã thu cỡ).

    Chỉ ảnh hưởng nhánh 'all'/'all2'. Lưu kết quả lại để các lượt sau dùng đúng thang.
    """
    from .duong import detect_lines, LINE_PARTS
    detect_lines_fn = detect_lines_fn or detect_lines
    line_parts = line_parts or LINE_PARTS
    sv = {m: [] for m in ALL_MET}
    for rgb in cac_anh:
        U, W = maps_fn(rgb); L = detect_lines_fn(rgb)
        for m in POS_MET:
            sv[m].append(measure(m, U, W))
        for m in LINE_MET:
            sv[m].append(line_parts[m](L)['full'] if len(L['w']) else np.nan)
    for m in ALL_MET:
        a = np.array([x for x in sv[m] if np.isfinite(x)], float)
        CH.METRIC_SCALE[m] = float(max(np.percentile(a, 90), 1e-4)) if len(a) else 1.0
    return dict(CH.METRIC_SCALE)
