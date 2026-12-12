"""bocuc — thư viện dùng chung cho các thí nghiệm gợi ý góc chụp theo kiểu bố cục.

Module:
  cauhinh   CH (tham số), TP, danh sách hàm
  anh       đọc / đổi cỡ ảnh
  saliency  U2Net + spectral residual -> (U, W)
  dosau     MoGe -> đám mây điểm
  hinhhoc   nới khung, dựng cảnh, chiếu lại, ảnh xem trước
  diem      hàm điểm cấu trúc: thirds, center, balance, symmetry
  duong     dò đường + hàm điểm đường kẻ
  timgoc    View, search, đề xuất / Uchida / không phân loại
  ven       VEN (giám khảo của baseline)
  danhgia   giao thức ảnh có đáp án + thước đo + kiểm định
  thinghiem Benchmark 1 (phần bịa), Benchmark 2 (đáp án)
  giaitich  lời giải trực tiếp cho rot/cen (góc đưa trọng tâm tới điểm đích), so với tìm kiếm
  tuthe     quy đổi góc đề xuất (của mình / của Uchida) sang tư thế camera thật
  canh3d    đọc cảnh DL3DV (COLMAP / transforms.json), huấn luyện và dựng 3DGS (gsplat)
  tang      giao thức Bảng 2 của Tang et al. (CVPR 2026): chọn cảnh, đọc log Uchida, chạy nhánh, bảng
  noikhung  nới khung bằng diffusion (thay Photoshop cho baseline Uchida†)
  sampnet   SAMP-Net (thước đo bố cục thứ hai của Tang)
  caidat    cài pytorch3d, gsplat, repo Uchida + trọng số; chạy Uchida qua ngoai/uchida_tang.py

`ma_phien_ban()` = băm nội dung mọi file .py của gói. Ghi nó vào mỗi dòng CSV:
sửa logic là mã tự đổi, CSV cũ tự bị loại, không cần nhớ tăng số phiên bản bằng tay.
"""
import hashlib
import os

__version__ = '1.2.0'


def ma_phien_ban():
    d = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha1()
    for r, _, fs in sorted(os.walk(d)):
        for f in sorted(fs):
            if f.endswith('.py'):
                p = os.path.join(r, f)
                h.update(os.path.relpath(p, d).encode()); h.update(open(p, 'rb').read())
    return f'{__version__}+{h.hexdigest()[:10]}'
