"""Giao thức Tang: chọn cảnh, đọc log Uchida, chạy các nhánh đề xuất trên một khung neo, bảng tổng hợp."""
import json
import os

import numpy as np
import pandas as pd
import cv2
from bocuc import tang, tuthe, timgoc as tg, saliency
from bocuc.cauhinh import CH
from conftest import anh_chu_the


def test_chon_canh():
    J = {'a' * 64: {'context': [0, 49]}, 'b' * 64: {'context': [0, 49]}, 'c' * 64: {'context': [0, 49]}}
    D = pd.DataFrame({'hash': ['a' * 64, 'c' * 64, 'd' * 64], 'batch': ['1K', '2K', '3K']})
    S = tang.chon_canh(J, D, 5, seed=0)
    assert set(S['hash']) == {'a' * 64, 'c' * 64} and list(S.columns) == ['hash', 'batch', 'context']
    assert S.context.iloc[0] == [0, 49]


def _log_uchida(d, ten, W, H, pad, best=3):
    os.makedirs(f'{d}/output/logs/json', exist_ok=True)
    for sub in ('optimized', 'init'):
        os.makedirs(f'{d}/output/{sub}', exist_ok=True)
        cv2.imwrite(f'{d}/output/{sub}/{ten}.png', np.zeros((H, W, 3), np.uint8))
    json.dump({ten: dict(original_score=0, initial_score=0.1, final_score=1.5, e_time=12.0, best_id=best)},
              open(f'{d}/output/logs/lr-0.01_inter-60_wmask-10.0_cmaes_x.json', 'w'))
    L = [{f'iter{i}': dict(total_loss=0, iaa_loss=0, mask_loss=0, pred_score=0,
                           trans=dict(tx=0.01 * i, ty=0.0, tz=-0.1), euler_angles=dict(yaw=0.0, pitch=0.02 * i, roll=0.05),
                           fov=0.5, h_ratio=1.0, w_ratio=1.0)} for i in range(6)]
    json.dump(L, open(f'{d}/output/logs/json/{ten}_20261206.json', 'w'))
    os.makedirs(f'{d}/dpt_depth', exist_ok=True)
    disp = np.full((H + 2 * pad, W + 2 * pad), 0.25, np.float64); disp[pad:pad + H, pad:pad + W] = 0.5
    cv2.imwrite(f'{d}/dpt_depth/{ten}.png', (disp * 65535).astype(np.uint16))


def test_doc_uchida(tmp_path):
    W, H, pad = 48, 28, 24
    _log_uchida(str(tmp_path), 'c_k00', W, H, pad)
    r = tang.doc_uchida(str(tmp_path), 'c_k00', W, H, pad)
    assert r['p']['pitch'] == 0.06 and r['p']['tx'] == 0.03 and r['ven_repo'] == 1.5
    assert abs(r['de']['z_med'] - 2.0) < 1e-3                      # 1 / 0,5 ở vùng ảnh thật, không lẫn viền 1/0,25
    assert r['de']['f_m'] == max(H, W) + 2 * pad
    exp = tuthe.tu_uchida(r['p'], W, H, max(H, W) + 2 * pad, 2.0)
    assert np.allclose(r['de']['R'], exp['R']) and np.allclose(r['de']['t'], exp['t'])
    assert tang.doc_uchida(str(tmp_path), 'khong_co', W, H, pad) is None


def test_chay_de_xuat_moi_nhanh():
    img = anh_chu_the(H=252, W=448, cx=0.7, cy=0.4)
    tg.tinh_thang([img], saliency.maps)
    out = tang.chay_de_xuat(img)
    assert set(tang.NHANH_DE_XUAT) <= set(out)
    for k in tang.NHANH_DE_XUAT:
        de = out[k]['de']
        assert de['R'].shape == (3, 3) and de['W'] == out['_canh']['sc']['Wo'] and de['z_med'] > 0
        assert out[k]['xem'].shape[:2] == (de['H'], de['W'])


def test_bang_tang_tot_nhat_moi_canh():
    rows = []
    for c in range(6):
        for k in range(2):
            rows.append(dict(canh=c, khung=k, nhanh=tang.UCHIDA, che_do='anh', ven=1.0 + k * 0.1, samp=3.0))
            rows.append(dict(canh=c, khung=k, nhanh='đề xuất · rot', che_do='anh', ven=1.2 + 0.01 * c, samp=3.1))
            rows.append(dict(canh=c, khung=k, nhanh=tang.DUNG_YEN, che_do='-', ven=0.9, samp=2.9))
    DF = pd.DataFrame(rows)
    t = tang.bang_tang(DF, [tang.DUNG_YEN, tang.UCHIDA, 'đề xuất · rot'])
    assert t.loc[tang.UCHIDA, 'ven (tốt nhất / cảnh)'] == 1.1 and t.loc[tang.UCHIDA, 'ven (TB khung neo)'] == 1.05
    assert t.loc['đề xuất · rot', 'thắng Uchida† (% cảnh)'] == 100.0
    w = tang.wilcoxon_canh(DF, 'đề xuất · rot', tang.UCHIDA)
    assert w['n'] == 6 and w['p'] < 0.05
