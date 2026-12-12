"""Đọc cảnh: COLMAP nhị phân và transforms.json phải cho cùng camera OpenCV, nội tham số theo cỡ ảnh mới."""
import json
import os
import struct

import numpy as np
import cv2
from bocuc import canh3d as c3
from bocuc.hinhhoc import rot


def _rot2q(R):
    w = np.sqrt(max(1e-12, 1 + np.trace(R))) / 2
    return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])


def _ghi_colmap(d, cams_c2w, K, w, h, pts):
    os.makedirs(d, exist_ok=True)
    with open(f'{d}/cameras.bin', 'wb') as f:
        f.write(struct.pack('<Q', 1)); f.write(struct.pack('<iiQQ', 1, 1, w, h))
        f.write(struct.pack('<4d', K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    with open(f'{d}/images.bin', 'wb') as f:
        f.write(struct.pack('<Q', len(cams_c2w)))
        for i, M in enumerate(cams_c2w):
            Rw = M[:3, :3].T; t = -Rw @ M[:3, 3]
            f.write(struct.pack('<i', i + 1)); f.write(struct.pack('<4d', *_rot2q(Rw))); f.write(struct.pack('<3d', *t))
            f.write(struct.pack('<i', 1)); f.write(f'frame_{i + 1:05d}.png'.encode() + b'\x00')
            f.write(struct.pack('<Q', 1)); f.write(struct.pack('<ddq', 1.0, 2.0, -1))
    with open(f'{d}/points3D.bin', 'wb') as f:
        f.write(struct.pack('<Q', len(pts)))
        for j, p in enumerate(pts):
            f.write(struct.pack('<QdddBBBd', j + 1, *p, 10, 20, 30, 0.5)); f.write(struct.pack('<Q', 2))
            f.write(struct.pack('<iiii', 1, 0, 2, 0))


def _cam(n=3):
    out = []
    for i in range(n):
        M = np.eye(4); M[:3, :3] = rot(10 * i, -5 * i, 2 * i); M[:3, 3] = [i, -0.5 * i, 2.0]
        out.append(M)
    return out


def _anh(d, n, w, h):
    os.makedirs(d, exist_ok=True)
    for i in range(n):
        cv2.imwrite(f'{d}/frame_{i + 1:05d}.png', np.full((h, w, 3), (25 * i) % 256, np.uint8))


def test_doc_colmap(tmp_path):
    cams = _cam(); K = np.array([[1800., 0, 1920], [0, 1800, 1080], [0, 0, 1]])
    pts = np.random.RandomState(0).randn(5, 3)
    _ghi_colmap(f'{tmp_path}/s/colmap/sparse/0', cams, K, 3840, 2160, pts)
    _anh(f'{tmp_path}/s/images_8', 3, 480, 270); _anh(f'{tmp_path}/s/images_4', 3, 960, 540)
    c = c3.doc_canh(f'{tmp_path}/s', rong=448)
    assert c['nguon'] == 'colmap' and c['anh'].shape == (3, 252, 448, 3)
    assert c['w_goc'] == 480                                           # thư mục nhỏ nhất vẫn >= 448
    assert np.allclose(c['K'][0], K[0] * 448 / 3840) and np.allclose(c['K'][1], K[1] * 252 / 2160)
    for a, b in zip(c['c2w'], cams):
        assert np.allclose(a, b, atol=1e-9)
    assert np.allclose(c['pts'], pts) and (c['cols'] == [10, 20, 30]).all()


def test_doc_transforms_opengl(tmp_path):
    cams = _cam(); s = f'{tmp_path}/s'
    _anh(f'{s}/images_8', 3, 480, 270)
    fr = []
    for i, M in enumerate(cams):
        G = M.copy(); G[:3, 1:3] *= -1                                  # OpenCV -> OpenGL như nerfstudio
        fr.append(dict(file_path=f'images/frame_{i + 1:05d}.png', transform_matrix=G.tolist()))
    json.dump(dict(fl_x=1800, fl_y=1800, cx=1920, cy=1080, w=3840, h=2160, frames=fr), open(f'{s}/transforms.json', 'w'))
    c = c3.doc_canh(s, rong=448)
    assert c['nguon'] == 'transforms' and c['pts'] is None
    for a, b in zip(c['c2w'], cams):
        assert np.allclose(a, b)
    assert np.isclose(c['K'][0, 0], 1800 * 448 / 3840)


def test_toi_da_lay_deu(tmp_path):
    cams = _cam(9); K = np.array([[500., 0, 240], [0, 500, 135], [0, 0, 1]])
    _ghi_colmap(f'{tmp_path}/s/sparse/0', cams, K, 480, 270, np.zeros((3, 3)))
    _anh(f'{tmp_path}/s/images', 9, 480, 270)
    c = c3.doc_canh(f'{tmp_path}/s', rong=448, toi_da=5)
    assert list(c['chi_so_goc']) == [0, 2, 4, 6, 8] and c['ten'][0] == 'frame_00001.png'
