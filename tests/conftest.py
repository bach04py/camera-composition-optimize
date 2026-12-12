"""Mô hình giả cho kiểm thử: không cần GPU, không tải trọng số.

- U2Net giả: độ khác màu so với nền (trung vị), làm mờ rồi lũy thừa 3.
- MoGe giả: mặt phẳng nghiêng nhẹ có gợn, tiêu cự 0,8 × chiều rộng.
- VEN giả: hàm màu đơn giản, có phụ thuộc vào nội dung ảnh dựng.
"""
import os
import sys
import numpy as np
import cv2
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from bocuc.gia import u2_gia, moge_gia, ven_gia   # noqa: E402,F401


def anh_chu_the(H=240, W=320, cx=0.52, cy=0.35, r=0.09, mau=(220, 40, 40)):
    """Nền xám có gradient + một đĩa màu (chủ thể) tâm (cx, cy) theo tỉ lệ khung."""
    img = np.zeros((H, W, 3), np.uint8)
    img[...] = np.linspace(90, 130, W, dtype=np.uint8)[None, :, None]
    cv2.circle(img, (int(cx * W), int(cy * H)), int(r * W), mau, -1)
    return img


@pytest.fixture(autouse=True)
def mo_hinh_gia():
    from bocuc import cauhinh, saliency, dosau, ven
    cauhinh.dat_lai(); cauhinh.smoke()
    saliency.dat_u2net(u2_gia); dosau.dat_moge(moge_gia); ven.dat_ven(ven_gia)
    yield
    cauhinh.dat_lai()
