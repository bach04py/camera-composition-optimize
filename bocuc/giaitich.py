"""Lời giải TRỰC TIẾP cho kiểu rot / cen: tính góc xoay đưa trọng tâm chủ thể tới điểm đích, không tìm kiếm.

Câu hỏi của thầy: đã biết hàm cấu trúc thì sao không dời thẳng chủ thể tới điểm đích gần nhất?

Với phép XOAY thuần (yaw, pitch), mỗi pixel đi theo phép đồng nhất hình H = K·R·K⁻¹, không phụ thuộc độ sâu.
Nên góc đưa một pixel c tới pixel t có nghiệm đóng:
  d = K⁻¹[c,1], t = K⁻¹[t,1]  (hướng tia trong camera neo).
  Camera mới R = Ry(yaw)·Rx(pitch) nhìn thấy d tại t  ⟺  R·t ∥ d.
  Rx giữ thành phần x, Ry giữ thành phần y và độ dài trong mặt xz, nên:
    pitch = φ − asin(|t|·sin e_d / ρ),  với t_y = ρ sin φ, t_z = ρ cos φ, e_d = góc ngẩng của d
    yaw   = atan2(d_x, d_z) − atan2(t'_x, t'_z),  t' = Rx(pitch)·t

Vì sao pipeline vẫn tìm kiếm (notebook bước 2 đo từng ý):
  1. Trọng tâm là TRUNG BÌNH có trọng số; khi xoay, phần chủ thể ra khỏi khung hoặc bị che làm trọng tâm
     lệch khỏi chỗ phép đồng nhất hình dự đoán.
  2. Ràng buộc lỗ / phần bịa / giữ chủ thể: điểm đích gần nhất có thể đòi góc vượt trần phần bịa.
  3. rot có 4 điểm đích; gần nhất chưa chắc khả thi.
  4. bal (nhiều khối) và các kiểu đường kẻ không có MỘT điểm đích; tịnh tiến tx phụ thuộc độ sâu.
"""
import time

import numpy as np

from .cauhinh import CH, TP
from .diem import centroid, at_side
from .hinhhoc import rot

DICH = {'cen': np.array([[0.5, 0.5]]), 'rot': TP}


def tia(sc, p):
    """Điểm p (toạ độ [0,1] trong khung ra) -> hướng tia trong camera neo."""
    u = p[0] * sc['Wo']; v = p[1] * sc['Ho']
    return np.array([(u - sc['cxo']) / sc['fx'], (v - sc['cyo']) / sc['fy'], 1.0])


def goc_dua_diem(sc, c, t):
    """(yaw, pitch) độ để pixel c (khung ra, [0,1]) hiện ra tại t. None nếu không có nghiệm."""
    d, tv = tia(sc, c), tia(sc, t)
    e_d = np.arctan2(d[1], np.hypot(d[0], d[2]))
    rho, phi = np.hypot(tv[1], tv[2]), np.arctan2(tv[1], tv[2])
    s = np.linalg.norm(tv) * np.sin(e_d) / rho
    if abs(s) > 1:
        return None
    b = phi - np.arcsin(s)
    t2 = np.array([tv[0], np.cos(b) * tv[1] - np.sin(b) * tv[2], np.sin(b) * tv[1] + np.cos(b) * tv[2]])
    a = np.arctan2(d[0], d[2]) - np.arctan2(t2[0], t2[2])
    return float(np.rad2deg(a)), float(np.rad2deg(b))


def chieu_diem(sc, c, yaw, pitch):
    """Pixel c (khung ra) sau khi xoay (yaw, pitch): toạ độ [0,1] mới — kiểm tra lời giải."""
    q = rot(yaw, pitch).T @ tia(sc, c)
    return np.array([(q[0] / q[2] * sc['fx'] + sc['cxo']) / sc['Wo'], (q[1] / q[2] * sc['fy'] + sc['cyo']) / sc['Ho']])


def giai_tich(view, kieu, lap=0, co_bien=False, n_chia=6):
    """Góc trực tiếp cho kiểu 'rot' / 'cen', tới điểm đích GẦN NHẤT (góc xoay nhỏ nhất) — đúng ý câu hỏi.

    lap: số lần sửa theo trọng tâm THẬT đo ở góc vừa tính (0 = công thức thuần). Mỗi lần = 1 lần chấm.
    co_bien: góc vi phạm ràng buộc (ngoài miền, lỗ, phần bịa, giữ chủ thể) thì co dọc tia từ góc 0
             về biên khả thi bằng chia đôi `n_chia` lần. Không co = có thể trả góc không khả thi.
    Trả dict(x, yaw, pitch, dich, vuot_mien, kha_thi, he_so_co, so_lan_cham, giay).
    """
    from .timgoc import feasible
    if kieu not in DICH:
        raise ValueError(f'kiểu {kieu!r} không có một điểm đích: không có lời giải trực tiếp')
    t0 = time.time(); dem = [0]

    def cham(x):
        dem[0] += 1
        return view(x)

    def ra_x(yaw, pitch):
        return np.array([np.clip(yaw / CH.YAW_MAX, -1, 1), np.clip(pitch / CH.PITCH_MAX, -1, 1), 0.0, 0.0])

    sc = view.sc
    c0, _ = centroid(at_side(cham(np.zeros(4))['Uv']))
    ung = []
    for t in DICH[kieu]:
        g = goc_dua_diem(sc, c0, t)
        if g is not None:
            ung.append((float(np.hypot(*g)), g, np.asarray(t, float)))
    if not ung:
        return None
    _, (yaw, pitch), t = min(ung, key=lambda r: r[0])
    for _ in range(lap):                                   # sửa theo trọng tâm đo thật ở góc vừa tính
        c_that, _ = centroid(at_side(cham(ra_x(yaw, pitch))['Uv']))
        g2 = goc_dua_diem(sc, c0, t + (chieu_diem(sc, c0, yaw, pitch) - c_that))
        if g2 is None:
            break
        yaw, pitch = g2
    vuot = abs(yaw) > CH.YAW_MAX or abs(pitch) > CH.PITCH_MAX
    x = ra_x(yaw, pitch); he_so = 1.0
    ok = (not vuot) and bool(feasible(cham(x)))
    if co_bien and not ok:                                  # co dọc tia về biên khả thi
        lo, hi = 0.0, 1.0
        for _ in range(n_chia):
            m = (lo + hi) / 2
            if feasible(cham(x * m)):
                lo = m
            else:
                hi = m
        he_so, x, ok = lo, x * lo, True
    return dict(x=x, yaw=yaw, pitch=pitch, dich=tuple(np.round(t, 3)), vuot_mien=vuot, kha_thi=ok,
                he_so_co=he_so, so_lan_cham=dem[0], giay=time.time() - t0)
