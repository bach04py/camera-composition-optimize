"""Dò đường thẳng và các hàm điểm đường kẻ (ngang 1/3, ngang giữa, chéo, hội tụ).

Nguyên văn thesis_ba_kieu_duong / thesis_7kieu; tham số đọc từ CH lúc gọi.
Các thí nghiệm rot/cen/bal hiện tại không dùng (cảnh có `LP = []` nên các hàm này trả NaN).
"""
import numpy as np
import cv2
from .cauhinh import CH, LINE_MET
from .anh import resize_long
from .hinhhoc import rot

EPS = 1e-8
def empty_L(): return {k: np.zeros(0, np.float32) for k in ['ang','cx','cy','x1','y1','x2','y2','w']}
def mk_L(segs):
    if not len(segs): return empty_L()
    a = np.asarray(segs, np.float32); dx, dy = a[:,2]-a[:,0], a[:,3]-a[:,1]
    return {'ang': np.mod(np.arctan2(dy, dx), np.pi), 'cx': (a[:,0]+a[:,2])/2, 'cy': (a[:,1]+a[:,3])/2,
            'x1': a[:,0], 'y1': a[:,1], 'x2': a[:,2], 'y2': a[:,3], 'w': a[:,4]}
def rho_of(ang, cx, cy): return -cx*np.sin(ang) + cy*np.cos(ang)
def clip_t(c, u, lo=0.0, hi=1.0):
    tmin, tmax = -1e9, 1e9
    for i in (0, 1):
        if abs(u[i]) < 1e-9:
            if c[i] < lo-1e-6 or c[i] > hi+1e-6: return None
        else:
            t1, t2 = (lo-c[i])/u[i], (hi-c[i])/u[i]
            if t1 > t2: t1, t2 = t2, t1
            tmin, tmax = max(tmin, t1), min(tmax, t2)
    return (tmin, tmax) if tmax > tmin else None
def merge_L(L, d_ang=None, d_rho=None, cap=None):
    d_ang = CH.MERGE_ANG if d_ang is None else d_ang; d_rho = CH.MERGE_RHO if d_rho is None else d_rho
    cap = CH.MAX_LINES if cap is None else cap
    n = len(L['w'])
    if n == 0: return L
    da = np.deg2rad(d_ang); order = np.argsort(-L['w']); groups = []
    rho = rho_of(L['ang'], L['cx'], L['cy'])
    for i in order:
        put = False
        for g in groups:
            dd = abs(L['ang'][i]-g['ang']); dd = min(dd, np.pi-dd)
            if dd < da and abs(rho[i]-g['rho']) < d_rho: g['idx'].append(i); put = True; break
        if not put: groups.append({'ang': L['ang'][i], 'rho': rho[i], 'idx': [i]})
    segs = []
    for g in groups:
        idx = np.array(g['idx']); w = L['w'][idx]; tot = w.sum()
        a = 0.5*np.arctan2((w*np.sin(2*L['ang'][idx])).sum(), (w*np.cos(2*L['ang'][idx])).sum()) % np.pi
        u = np.array([np.cos(a), np.sin(a)], np.float32)
        pts = np.concatenate([np.stack([L['x1'][idx], L['y1'][idx]], 1), np.stack([L['x2'][idx], L['y2'][idx]], 1)])
        c = np.array([(w*L['cx'][idx]).sum()/(tot+EPS), (w*L['cy'][idx]).sum()/(tot+EPS)], np.float32)
        t = (pts-c) @ u; t0_, t1_ = float(t.min()), float(t.max())
        cl = clip_t(c, u)
        if cl is not None: t0_, t1_ = max(t0_, cl[0]), min(t1_, cl[1])
        if t1_ <= t0_: continue
        p1, p2 = c+t0_*u, c+t1_*u
        segs.append((p1[0], p1[1], p2[0], p2[1], float(tot)))
    segs.sort(key=lambda z: -z[4]); return mk_L(segs[:cap])
def detect_lines(rgb, side=-1):
    side = CH.LINE_SIDE if side == -1 else side
    img = resize_long(rgb, side) if side else rgb
    H, W = img.shape[:2]; diag = float(np.hypot(H, W))
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 1.2)
    v = float(np.median(g)); e = cv2.Canny(g, int(max(0, .66*v)), int(min(255, 1.33*v)))
    sg = cv2.HoughLinesP(e, 1, np.pi/360, threshold=CH.HOUGH_THR,
                         minLineLength=int(CH.MIN_LEN_FRAC*min(H, W)), maxLineGap=int(CH.MAX_GAP_FRAC*min(H, W)))
    if sg is None: return empty_L()
    sg = np.asarray(sg, np.float32).reshape(-1, 4)
    ln = np.hypot(sg[:,2]-sg[:,0], sg[:,3]-sg[:,1]) / diag
    return merge_L(mk_L([(sg[i,0]/W, sg[i,1]/H, sg[i,2]/W, sg[i,3]/H, float(ln[i])) for i in range(len(sg))]))

NAN3 = {'gate': np.nan, 'ctrl': np.nan, 'full': np.nan}

def _ngang(L, anchors):
    # anchors = các vạch ngang mà đường NÊN nằm sát. [1/3, 2/3] cho HORI3, [1/2] cho HORI2.
    w = L['w']
    if not len(w): return dict(NAN3)
    tilt = np.minimum(L['ang'], np.pi-L['ang']); h = np.exp(-(np.rad2deg(tilt)/CH.SIG_TILT)**2)
    gate = float((w*h).sum()/(w.sum()+EPS)); k = int(np.argmax(w*h)); level = float(h[k])
    d = min(abs(float(L['cy'][k]) - a) for a in anchors)
    place = float(np.exp(-(d/CH.SIG_POS)**2))
    return {'gate': gate, 'ctrl': level*place, 'full': gate*level*place}

def parts_ngang3(L): return _ngang(L, [1/3, 2/3])   # đường đặt ở vạch chia ba
def parts_ngang2(L): return _ngang(L, [1/2])        # đường chia đôi khung
parts_ngang = parts_ngang3                          # tên cũ, giữ cho code cũ còn chạy

CORNERS = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]], np.float32)

def parts_dia(L):
    # 1. chấm mỗi đường theo độ nghiêng: 45 độ cao nhất, nằm ngang / dựng đứng = 0
    # 2. cộng chiều dài đã nhân điểm đó, chia tổng chiều dài -> ảnh CÓ đường chéo hay không
    # 3. đường chéo mạnh nhất: hai đầu mút càng sát góc khung càng cao
    w = L['w']
    if not len(w): return dict(NAN3)
    h = np.abs(np.sin(2 * L['ang']))                      # 1 ở 45 và 135 độ, 0 ở 0 và 90
    gate = float((w*h).sum()/(w.sum()+EPS)); k = int(np.argmax(w*h))
    p1 = np.array([L['x1'][k], L['y1'][k]], np.float32)
    p2 = np.array([L['x2'][k], L['y2'][k]], np.float32)
    d1 = float(np.min(np.linalg.norm(CORNERS - p1, axis=1)))
    d2 = float(np.min(np.linalg.norm(CORNERS - p2, axis=1)))
    reach = float(np.exp(-(((d1 + d2) / 2) / CH.SIG_CORNER) ** 2))
    return {'gate': gate, 'ctrl': reach, 'full': gate * float(h[k]) * reach}

def parts_tri(L):
    # 1. tìm điểm gần mọi đường nhất (bình phương tối thiểu, trọng số theo chiều dài)
    # 2. các đường có THẬT SỰ chụm vào đó không — gần song song thì không có giao điểm
    # 3. điểm hội tụ nằm trong khung thì cao, ra ngoài thì bị phạt
    w = L['w']
    if len(w) < CH.MIN_LINES_TRI: return dict(NAN3)
    u = np.stack([np.cos(L['ang']), np.sin(L['ang'])], 1).astype(np.float64)
    c = np.stack([L['cx'], L['cy']], 1).astype(np.float64)
    M = np.zeros((2, 2)); b = np.zeros(2)
    for i in range(len(w)):
        Pi = np.eye(2) - np.outer(u[i], u[i])
        M += w[i] * Pi; b += w[i] * (Pi @ c[i])
    ev = np.linalg.eigvalsh(M)
    spread = float(ev.min() / (ev.max() + EPS))           # 0 khi mọi đường song song
    if ev.min() < 1e-9: return {'gate': 0.0, 'ctrl': 0.0, 'full': 0.0}
    try: p = np.linalg.solve(M, b)
    except np.linalg.LinAlgError: return {'gate': 0.0, 'ctrl': 0.0, 'full': 0.0}
    r2 = sum(w[i] * float(np.sum(((np.eye(2) - np.outer(u[i], u[i])) @ (p - c[i])) ** 2))
             for i in range(len(w))) / (float(w.sum()) + EPS)
    conv = float(np.exp(-((np.sqrt(max(r2, 0.0))) / CH.SIG_CONV) ** 2))
    gate = float(min(1.0, spread / CH.SPREAD_REF))
    d_out = float(np.linalg.norm(np.maximum(0.0, np.abs(p - 0.5) - 0.5)))   # 0 nếu trong khung
    place = float(np.exp(-(d_out / CH.SIG_VP) ** 2))
    return {'gate': gate, 'ctrl': conv * place, 'full': gate * conv * place}

LINE_PARTS = {'ngang3': parts_ngang3, 'ngang2': parts_ngang2,
              'diagonal': parts_dia, 'hoitu': parts_tri}

def line_points(sc, rgb_src):
    # Trả danh sách chỉ số điểm 3D nằm dọc mỗi đường dò được trên ảnh gốc.
    L = detect_lines(rgb_src)
    H, W = sc['H'], sc['W_']; out = []
    for i in range(len(L['w'])):
        t = np.linspace(0, 1, CH.N_SAMP)
        xs = L['x1'][i] + t * (L['x2'][i] - L['x1'][i])
        ys = L['y1'][i] + t * (L['y2'][i] - L['y1'][i])
        u = np.clip((xs * W).astype(int), 0, W - 1); v = np.clip((ys * H).astype(int), 0, H - 1)
        idx = np.unique(v * W + u)
        if len(idx) >= CH.MIN_PTS: out.append(idx)
    return out

def lines_at(sc, yaw, pitch, tx, roll):
    # Khớp lại TẤT CẢ các đường trong khung mới MỘT LẦN, rồi bốn hàm đường cùng đọc kết quả đó.
    # Gọi riêng cho từng hàm thì phải chiếu lại điểm 3D bốn lượt, mà đó mới là phần đắt.
    LP = sc.get('LP') or []
    if not LP: return None
    R = rot(yaw, pitch, roll); H, W = sc['Ho'], sc['Wo']; segs = []
    for idx in LP:
        Q = (sc['Pf'][idx] - np.array([tx * sc['dmed'], 0, 0])) @ R
        z = Q[:, 2]; m = z > 1e-4
        if m.sum() < CH.MIN_PTS: continue
        uu = (sc['fx'] * Q[m, 0] / z[m] + sc['cxo']) / W
        vv = (sc['fy'] * Q[m, 1] / z[m] + sc['cyo']) / H
        ins = (uu >= -.05) & (uu <= 1.05) & (vv >= -.05) & (vv <= 1.05)
        if ins.sum() < CH.MIN_PTS: continue
        pts = np.stack([uu[ins], vv[ins]], 1).astype(np.float32)
        c = pts.mean(0); d = pts - c
        dv = np.linalg.svd(d, full_matrices=False)[2][0]        # hướng chính
        t = d @ dv; p1, p2 = c + t.min() * dv, c + t.max() * dv
        ln = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if ln > 1e-3: segs.append((p1[0], p1[1], p2[0], p2[1], ln))
    return mk_L(segs) if segs else None

def line_metrics(sc, yaw, pitch, tx, roll):
    L = lines_at(sc, yaw, pitch, tx, roll)
    if L is None: return {m: np.nan for m in LINE_MET}
    return {m: LINE_PARTS[m](L)['full'] for m in LINE_MET}

