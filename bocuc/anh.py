"""Đọc và đổi cỡ ảnh."""
import numpy as np
import cv2
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


def resize_long(rgb, side):
    h, w = rgb.shape[:2]; s = side / max(h, w)
    return cv2.resize(rgb, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA)


def load_rgb(path):
    try:
        im = Image.open(path); im.load(); return np.asarray(im.convert('RGB'))
    except Exception:
        a = cv2.imread(path)
        return None if a is None else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)
