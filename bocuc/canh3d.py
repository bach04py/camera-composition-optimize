"""Cảnh nhiều góc (DL3DV) -> bản tái tạo 3DGS dày -> ảnh pseudo-GT ở góc bất kỳ.

Theo Tang et al. (CVPR 2026) mục 4.3: "we reconstruct the scenes with dense inputs to obtain pseudo
ground-truths for evaluation only". Ở đây: 3DGS (thư viện gsplat) huấn luyện trên mọi khung của cảnh,
giữ lại 1/8 số khung để đo chất lượng (PSNR) — biết pseudo-GT tốt tới đâu trước khi tin điểm chấm.

Quy ước camera: OpenCV, c2w 4×4 (camera -> thế giới), K 3×3 theo pixel của ảnh đã thu nhỏ.
Phần đọc dữ liệu chạy không cần GPU; huấn luyện và dựng cần CUDA + gsplat.
"""
import glob
import json
import os
import struct

import numpy as np
import cv2

# ---------------------------------------------------------------- COLMAP nhị phân
_SO_THAM_SO = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def _doc(f, n, fmt):
    return struct.unpack('<' + fmt, f.read(n))


def doc_cameras_bin(p):
    out = {}
    with open(p, 'rb') as f:
        for _ in range(_doc(f, 8, 'Q')[0]):
            cid, model, w, h = _doc(f, 24, 'iiQQ')
            prm = _doc(f, 8 * _SO_THAM_SO[model], 'd' * _SO_THAM_SO[model])
            out[cid] = dict(model=model, w=int(w), h=int(h), params=np.array(prm))
    return out


def doc_images_bin(p):
    out = {}
    with open(p, 'rb') as f:
        for _ in range(_doc(f, 8, 'Q')[0]):
            iid = _doc(f, 4, 'i')[0]
            q = np.array(_doc(f, 32, 'dddd')); t = np.array(_doc(f, 24, 'ddd')); cid = _doc(f, 4, 'i')[0]
            name = b''
            while True:
                c = f.read(1)
                if c == b'\x00':
                    break
                name += c
            n2 = _doc(f, 8, 'Q')[0]; f.seek(24 * n2, 1)
            out[iid] = dict(q=q, t=t, cam=cid, name=name.decode())
    return out


def doc_points3d_bin(p):
    xyz, rgb = [], []
    with open(p, 'rb') as f:
        for _ in range(_doc(f, 8, 'Q')[0]):
            v = _doc(f, 43, 'QdddBBBd')
            xyz.append(v[1:4]); rgb.append(v[4:7])
            f.seek(8 * _doc(f, 8, 'Q')[0], 1)
    return np.array(xyz, np.float64).reshape(-1, 3), np.array(rgb, np.uint8).reshape(-1, 3)


def qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def _K_colmap(cam):
    m, p = cam['model'], cam['params']
    if m in (0, 2, 3, 8, 9):                 # SIMPLE_*: f, cx, cy, ...
        fx = fy = p[0]; cx, cy = p[1], p[2]
    else:                                    # PINHOLE, OPENCV, ...: fx, fy, cx, cy, ...
        fx, fy, cx, cy = p[:4]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def doc_ply(p):
    """PLY nhị phân hoặc ascii, lấy x y z (+ red green blue nếu có)."""
    with open(p, 'rb') as f:
        hdr = []
        while True:
            ln = f.readline().decode('ascii', 'ignore').strip(); hdr.append(ln)
            if ln == 'end_header':
                break
        n = int(next(l.split()[-1] for l in hdr if l.startswith('element vertex')))
        props = [l.split() for l in hdr if l.startswith('property')]
        names = [pp[-1] for pp in props]
        tmap = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'uchar': 'u1', 'uint8': 'u1',
                'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'short': 'i2', 'ushort': 'u2'}
        if any('binary_little_endian' in l for l in hdr):
            dt = np.dtype([(nm, '<' + tmap[pp[1]]) for nm, pp in zip(names, props)])
            a = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
            col = lambda k: a[k].astype(np.float64)
        else:
            a = np.loadtxt(f, max_rows=n).reshape(n, -1)
            col = lambda k: a[:, names.index(k)]
    xyz = np.stack([col('x'), col('y'), col('z')], 1)
    rgb = (np.stack([col('red'), col('green'), col('blue')], 1).astype(np.uint8)
           if 'red' in names else np.full((n, 3), 128, np.uint8))
    return xyz, rgb


# ---------------------------------------------------------------- tìm ảnh, đọc cảnh
def _tim(thu_muc, mau):
    c = sorted(glob.glob(os.path.join(thu_muc, '**', mau), recursive=True), key=len)
    return c[0] if c else None


def _thu_muc_anh(thu_muc, ten_dau, rong):
    """Thư mục ảnh độ phân giải thấp nhất mà vẫn rộng >= `rong`, chứa file `ten_dau`."""
    ung = []
    for d in sorted({os.path.dirname(p) for p in glob.glob(os.path.join(thu_muc, '**', ten_dau), recursive=True)}):
        im = cv2.imread(os.path.join(d, ten_dau))
        if im is not None:
            ung.append((im.shape[1], d))
    if not ung:
        return None, None
    du = [u for u in ung if u[0] >= rong]
    w, d = min(du) if du else max(ung)
    return d, w


def doc_canh(thu_muc, rong=448, toi_da=None):
    """Đọc một cảnh DL3DV (đã giải nén). Ưu tiên COLMAP (tư thế + điểm thưa cùng một hệ),
    lùi về transforms.json (nerfstudio, OpenGL) nếu không có COLMAP.

    Trả dict: ten (tên khung, đã sắp), anh (N×H×W×3 uint8, rộng `rong`), K (3×3), c2w (N×4×4, OpenCV),
    pts, cols (điểm thưa để khởi tạo 3DGS, có thể None), nguon, w_goc.
    `toi_da`: giữ tối đa bấy nhiêu khung, lấy đều (luôn giữ khung đầu).
    """
    cam_b, img_b, pts_b = (_tim(thu_muc, x) for x in ('cameras.bin', 'images.bin', 'points3D.bin'))
    pts = cols = None
    if cam_b and img_b:
        cams, imgs = doc_cameras_bin(cam_b), doc_images_bin(img_b)
        ds = sorted(imgs.values(), key=lambda r: r['name'])
        ten = [os.path.basename(r['name']) for r in ds]
        c2w, Ks = [], []
        for r in ds:
            Rw = qvec2rot(r['q']); M = np.eye(4); M[:3, :3] = Rw.T; M[:3, 3] = -Rw.T @ r['t']
            c2w.append(M); cam = cams[r['cam']]; Ks.append((_K_colmap(cam), cam['w'], cam['h']))
        if pts_b:
            pts, cols = doc_points3d_bin(pts_b)
        nguon = 'colmap'
    else:
        tj = _tim(thu_muc, 'transforms.json')
        if tj is None:
            raise FileNotFoundError(f'{thu_muc}: không có COLMAP (cameras.bin/images.bin) hay transforms.json')
        J = json.load(open(tj))
        fr = sorted(J['frames'], key=lambda r: r['file_path'])
        ten = [os.path.basename(r['file_path']) for r in fr]
        c2w, Ks = [], []
        for r in fr:
            M = np.array(r['transform_matrix'], float)
            if M.shape == (3, 4):
                M = np.vstack([M, [0, 0, 0, 1]])
            M[:3, 1:3] *= -1                        # OpenGL -> OpenCV
            c2w.append(M)
            g = lambda k: r.get(k, J.get(k))
            Ks.append((np.array([[g('fl_x'), 0, g('cx')], [0, g('fl_y'), g('cy')], [0, 0, 1.0]]), g('w'), g('h')))
        if J.get('ply_file_path') and os.path.exists(os.path.join(os.path.dirname(tj), J['ply_file_path'])):
            pts, cols = doc_ply(os.path.join(os.path.dirname(tj), J['ply_file_path']))
        nguon = 'transforms'
    d_anh, w_file = _thu_muc_anh(thu_muc, ten[0], rong)
    if d_anh is None:
        raise FileNotFoundError(f'{thu_muc}: không thấy file ảnh {ten[0]}')
    chon = np.arange(len(ten))
    if toi_da and len(ten) > toi_da:
        chon = np.unique(np.round(np.linspace(0, len(ten) - 1, toi_da)).astype(int))
    anh, K = [], None
    for i in chon:
        im = cv2.imread(os.path.join(d_anh, ten[i]))
        if im is None:
            raise FileNotFoundError(os.path.join(d_anh, ten[i]))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h0, w0 = im.shape[:2]; H = int(round(h0 * rong / w0 / 2)) * 2
        anh.append(cv2.resize(im, (rong, H), interpolation=cv2.INTER_AREA))
        if K is None:
            K0, wk, hk = Ks[i]
            K = K0.copy(); K[0] *= rong / wk; K[1] *= H / hk      # nội tham số khai báo ở cỡ (wk, hk)
    return dict(ten=[ten[i] for i in chon], chi_so_goc=chon, anh=np.stack(anh), K=K,
                c2w=np.stack([c2w[i] for i in chon]), pts=pts, cols=cols, nguon=nguon, w_goc=w_file,
                thu_muc_anh=d_anh)


def khoi_tao_ngau_nhien(c2w, n=100_000, seed=0):
    """Không có điểm thưa: rải điểm đều trong hộp bao tâm camera nới ×3 (cách 3DGS gốc làm với cảnh tổng hợp)."""
    rs = np.random.RandomState(seed)
    c = c2w[:, :3, 3]; m = c.mean(0); r = 3 * np.abs(c - m).max(0) + 1e-3
    return m + rs.uniform(-1, 1, (n, 3)) * r, rs.randint(0, 255, (n, 3)).astype(np.uint8)


# ---------------------------------------------------------------- 3DGS (gsplat)
def _ssim(a, b):
    import torch.nn.functional as Fn
    import torch
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] @ g[None, :])[None, None].repeat(3, 1, 1, 1)
    f = lambda x: Fn.conv2d(x, w, padding=5, groups=3)
    mu1, mu2 = f(a), f(b)
    s1, s2, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    return (((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))).mean()


def huan_luyen_3dgs(canh, n_iter=7000, sh_degree=3, giu_lai_moi=8, device='cuda', seed=0, log=print):
    """3DGS trên mọi khung trừ 1/`giu_lai_moi` khung để đo. Trả (params dict trên CPU, bảng PSNR)."""
    import math
    import torch
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from scipy.spatial import cKDTree

    torch.manual_seed(seed); rs = np.random.RandomState(seed)
    N = len(canh['anh']); H, W = canh['anh'].shape[1:3]
    kiem = np.arange(N)[(np.arange(N) % giu_lai_moi) == giu_lai_moi // 2] if giu_lai_moi else np.array([], int)
    hoc = np.setdiff1d(np.arange(N), kiem)
    gt = torch.tensor(canh['anh'], device=device)                       # uint8 trên GPU
    vm = torch.tensor(np.linalg.inv(canh['c2w']), dtype=torch.float32, device=device)
    K = torch.tensor(canh['K'], dtype=torch.float32, device=device)

    pts, cols = canh.get('pts'), canh.get('cols')
    if pts is None or len(pts) < 100:
        log('  không có điểm thưa -> khởi tạo ngẫu nhiên (chất lượng kém hơn)'); pts, cols = khoi_tao_ngau_nhien(canh['c2w'])
    d = cKDTree(pts).query(pts, k=4)[0][:, 1:].mean(1)
    d = np.clip(d, np.percentile(d, 1) + 1e-7, np.percentile(d, 99))
    c = canh['c2w'][:, :3, 3]; ti_le = float(1.1 * np.linalg.norm(c - c.mean(0), axis=1).max()) or 1.0
    n = len(pts); kSH = (sh_degree + 1) ** 2
    P = torch.nn.ParameterDict({
        'means': torch.nn.Parameter(torch.tensor(pts, dtype=torch.float32)),
        'scales': torch.nn.Parameter(torch.log(torch.tensor(d, dtype=torch.float32))[:, None].repeat(1, 3)),
        'quats': torch.nn.Parameter(torch.nn.functional.normalize(torch.randn(n, 4), dim=-1)),
        'opacities': torch.nn.Parameter(torch.logit(torch.full((n,), 0.1))),
        'sh0': torch.nn.Parameter(((torch.tensor(cols, dtype=torch.float32) / 255. - 0.5) / 0.28209479177387814)[:, None, :]),
        'shN': torch.nn.Parameter(torch.zeros(n, kSH - 1, 3)),
    }).to(device)
    lr = dict(means=1.6e-4 * ti_le, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20)
    opt = {k: torch.optim.Adam([{'params': P[k], 'lr': lr[k], 'name': k}], eps=1e-15) for k in P}
    sched = torch.optim.lr_scheduler.ExponentialLR(opt['means'], gamma=0.01 ** (1.0 / n_iter))
    st = DefaultStrategy(verbose=False, refine_start_iter=500, refine_stop_iter=int(0.6 * n_iter),
                         reset_every=3000, refine_every=100)
    st.check_sanity(P, opt); state = st.initialize_state(scene_scale=ti_le)

    for step in range(n_iter):
        i = int(hoc[rs.randint(len(hoc))])
        out, _, info = rasterization(
            means=P['means'], quats=P['quats'], scales=torch.exp(P['scales']),
            opacities=torch.sigmoid(P['opacities']), colors=torch.cat([P['sh0'], P['shN']], 1),
            viewmats=vm[i:i + 1], Ks=K[None], width=W, height=H,
            sh_degree=min(step // 1000, sh_degree), packed=False, absgrad=st.absgrad)
        img = out[0].clamp(0, 1); g = gt[i].float() / 255.
        st.step_pre_backward(P, opt, state, step, info)
        loss = 0.8 * (img - g).abs().mean() + 0.2 * (1 - _ssim(img.permute(2, 0, 1)[None], g.permute(2, 0, 1)[None]))
        loss.backward()
        for o in opt.values():
            o.step(); o.zero_grad(set_to_none=True)
        sched.step()
        st.step_post_backward(P, opt, state, step, info, packed=False)
        if step % 1000 == 0 or step == n_iter - 1:
            log(f'  bước {step:5d} · loss {loss.item():.4f} · {len(P["means"]):,} gauss')

    params = {k: v.detach() for k, v in P.items()}
    psnr = []
    with torch.no_grad():
        for i in kiem:
            r = dung_3dgs(params, canh['c2w'][i], canh['K'], W, H, sh_degree)[0]
            mse = float(np.mean((r.astype(np.float32) - canh['anh'][i].astype(np.float32)) ** 2))
            psnr.append(dict(khung=canh['ten'][i], psnr=10 * np.log10(255 ** 2 / max(mse, 1e-9))))
    return {k: v.cpu() for k, v in params.items()} | {'sh_degree': sh_degree}, psnr


def dung_3dgs(params, c2w, K, W, H, sh_degree=None):
    """Dựng ảnh RGB (H×W×3 uint8) và độ sâu kỳ vọng (H×W, theo trục z camera) ở camera (c2w, K)."""
    import torch
    from gsplat import rasterization
    sh = params.get('sh_degree', 3) if sh_degree is None else sh_degree
    dev = 'cuda'
    P = {k: (v.to(dev) if hasattr(v, 'to') else v) for k, v in params.items()}
    vm = torch.tensor(np.linalg.inv(np.asarray(c2w, float)), dtype=torch.float32, device=dev)[None]
    Kt = torch.tensor(np.asarray(K, float), dtype=torch.float32, device=dev)[None]
    with torch.no_grad():
        out, alpha, _ = rasterization(
            means=P['means'], quats=P['quats'], scales=torch.exp(P['scales']),
            opacities=torch.sigmoid(P['opacities']), colors=torch.cat([P['sh0'], P['shN']], 1),
            viewmats=vm, Ks=Kt, width=int(W), height=int(H), sh_degree=sh, render_mode='RGB+ED', packed=False)
    rgb = (out[0, ..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy()
    return rgb, out[0, ..., 3].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()
