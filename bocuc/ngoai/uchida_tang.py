"""Chạy main.py GỐC của repo 3DViewOpt (Uchida et al., ICASSP 2025) theo cách Tang et al. (CVPR 2026) chỉnh:

  "fixing their crop sizes to the input resolution" -> khoá h_ratio = w_ratio = 1.

Không sửa file nào của repo. Script này chỉ:
  1. bọc optuna Trial.suggest_float: tham số h_ratio, w_ratio có miền [1, 1] (CMA-ES bỏ qua tham số
     một giá trị, các tham số còn lại giữ nguyên miền và thuật toán của tác giả);
  2. bật ghi log từng lượt (saving_option['logs'] = True) để lấy tư thế camera tốt nhất.

Cách gọi (đứng trong thư mục repo):  python uchida_tang.py <đối số y như main.py>
"""
import os
import runpy
import sys

import optuna

_goc = optuna.trial.Trial.suggest_float


def _suggest_float(self, name, low, high, *a, **k):
    if name in ('h_ratio', 'w_ratio'):
        low = high = 1.0
    return _goc(self, name, low, high, *a, **k)


optuna.trial.Trial.suggest_float = _suggest_float

sys.path.insert(0, os.getcwd())
import core.result_manager as _rm  # noqa: E402

_init = _rm.ResultManager.__init__


def _init_log(self, args, data, out_folder, optimization, saving_option=None):
    so = dict(saving_option or {'gif': False, 'video': False, 'tensorboard': False, 'logs': False})
    so['logs'] = True
    os.makedirs(os.path.join(out_folder, 'logs', 'json'), exist_ok=True)
    _init(self, args, data, out_folder, optimization, saving_option=so)


_rm.ResultManager.__init__ = _init_log

sys.argv = ['main.py'] + sys.argv[1:]
runpy.run_path('main.py', run_name='__main__')
