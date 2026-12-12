"""Cấu hình dùng chung cho mọi thí nghiệm.

Mọi hàm trong gói đọc tham số từ đối tượng `CH` NGAY LÚC GỌI, không chép giá trị lúc import.
Muốn đổi cho một thí nghiệm thì gán trước khi chạy, ví dụ `CH.GRID = (5, 3)`, hoặc dùng `smoke()`.
Giá trị mặc định = bản 'full' của các notebook luận văn (pipeline_dap_an v5, phan_bia_A v1).
"""
import numpy as np
from types import SimpleNamespace

_MAC_DINH = dict(
    # ---- miền tìm góc ----
    YAW_MAX=12.0, PITCH_MAX=8.0, TX_MAX=0.15, ROLL_MAX=6.0,   # độ, độ, × độ sâu trung vị, độ
    GRID=(9, 5),                 # lưới thử thô (trục 1 × trục 2)
    COBYLA_ITERS=35,             # số lần gọi hàm điểm tối đa của bước tinh chỉnh
    COBYLA_RHOBEG=0.25,          # bước đầu của COBYLA, trên thang chuẩn hoá [-1, 1]
    # ---- ràng buộc ----
    KEEP_MIN=0.70, LAMBDA_KEEP=5.0,   # giữ ≥ 70% saliency của ảnh vào; phạt mềm khi thiếu
    HOLE_MAX=0.15,               # lỗ trong khung tối đa
    FAKE_MAX=0.25,               # phần bịa (viền nới khung) trong khung tối đa
    # ---- nới khung trước khi dựng 3D ----
    OUTPAINT_PAD=0.5,            # thêm mỗi bên, theo cạnh dài (tỉ lệ 256/512 của Uchida)
    # ---- kích thước ----
    CAP_SIDE=384, SEARCH_SIDE=256, SPLAT_RADIUS=1, METRIC_SIDE=256,
    # ---- hàm điểm vị trí chủ thể ----
    SIG_THIRDS=0.12, SIG_CENTER=0.12, W_SR=0.5, COMP_THR=0.40, COMP_MIN=0.10,
    # ---- dò đường + hàm điểm đường kẻ ----
    LINE_SIDE=512, MIN_LEN_FRAC=0.18, HOUGH_THR=50, MAX_GAP_FRAC=0.02,
    MERGE_ANG=5.0, MERGE_RHO=0.030, MAX_LINES=40, SIG_TILT=10.0, SIG_POS=0.12,
    N_SAMP=24, MIN_PTS=6, SIG_CORNER=0.22, SIG_CONV=0.09, SIG_VP=0.25,
    MIN_LINES_TRI=3, SPREAD_REF=0.25,
    # ---- mô hình ----
    SAL_MODEL='u2net', MOGE_ID='Ruicheng/moge-vitl', SEED=0,
    # ---- kiểu bố cục: trục được xoay và hàm điểm ----
    # chỉ số trục: 0 yaw · 1 pitch · 2 tx · 3 roll
    ACTIVE_G={'rot': (0, 1), 'cen': (0, 1), 'bal': (0, 2), 'ho3': (3, 1), 'ho2': (3, 1),
              'dia': (0, 3), 'all': (0, 1, 2), 'all2': (0, 1)},
    GROUP_METRICS={'rot': ['thirds'], 'cen': ['center'], 'bal': ['balance'],
                   'ho3': ['ngang3'], 'ho2': ['ngang2'], 'dia': ['diagonal']},
    # ---- PICD: nhãn = tên thư mục ----
    PICD_DIRS={'rot': ['POINT_1_ROT'], 'cen': ['POINT_SHAPE_CENT', 'SHAPE_VERTI_MID'],
               'bal': ['SHAPE_VERTI_AVERAGE', 'POINT_MULTI_HORI'], 'ho3': ['HORI3'],
               'ho2': ['HORI2'], 'dia': ['DIA']},
    PICD_OTHER=['PERSPECTIVE', 'DENSE', 'DIFFUSE', 'PATTERN', 'SCATTER', 'LINE_VERTI2', 'LINE_VERTI3',
                'LINE_VERTI_MANY', 'POINT_MULTI_DIA', 'POINT_MULTI_TRI', 'POINT_MULTI_VERTI',
                'SHAPE_VERTI_ONESIDE', 'SPECIAL_C', 'SPECIAL_O', 'SPECIAL_S', 'SPECIAL_TRIANGLE'],
    G_OTHER='kha',
)

TYPES = ['thirds', 'center', 'balance', 'ngang3', 'ngang2', 'diagonal']
ALL_MET = TYPES + ['hoitu', 'symmetry']
LINE_MET = ['ngang3', 'ngang2', 'diagonal', 'hoitu']
POS_MET = ['thirds', 'center', 'balance', 'symmetry']
TP = np.array([[1 / 3, 1 / 3], [2 / 3, 1 / 3], [1 / 3, 2 / 3], [2 / 3, 2 / 3]])   # 4 giao điểm 1/3

CH = SimpleNamespace()


def dat_lai():
    """Đưa CH về mặc định (bản full)."""
    CH.__dict__.clear()
    for k, v in _MAC_DINH.items():
        CH.__dict__[k] = (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
    CH.METRIC_SCALE = {m: 1.0 for m in ALL_MET}      # tính lại bằng timgoc.tinh_thang()


def smoke():
    """Thu nhỏ vòng tìm góc cho lượt chạy thử: lưới 5×3, COBYLA 15."""
    CH.GRID, CH.COBYLA_ITERS = (5, 3), 15


def ghi_ra():
    """Dict các giá trị hiện tại, để lưu cạnh CSV kết quả."""
    return {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in CH.__dict__.items()}


dat_lai()
