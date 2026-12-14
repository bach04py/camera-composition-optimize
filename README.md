# bocuc — gợi ý góc chụp theo kiểu bố cục từ một ảnh

Mã nguồn thí nghiệm của luận văn "Gợi ý góc chụp thẩm mỹ từ một ảnh RGB".
Mọi phần dùng lại (hàm điểm cấu trúc, tìm góc, chiếu lại, giao thức đánh giá) nằm trong gói `bocuc/`.
Notebook chỉ clone repo này rồi gọi hàm.

## Hai pipeline

| | Uchida et al. (ICASSP 2025, baseline) | Đề xuất |
|---|---|---|
| nới khung | Photoshop (làm tay) | TELEA (`hinhhoc.extend`) |
| độ sâu | DPT + inpaint nhiều lớp | MoGe (`dosau.moge`) |
| tham số | 9: yaw, pitch, roll, tx, ty, tz, fov, cao/rộng khung | 2 trục theo kiểu |
| chọn góc theo | VEN − 10 × phạt phần trống | điểm cấu trúc của kiểu (`diem.py`) |
| tìm góc | CMA-ES, tới 2.000 lượt | lưới + COBYLA (`timgoc.de_xuat`), hoặc giải trực tiếp (`giaitich.giai_tich`) |

Đầu ra của pipeline đề xuất: lời hướng dẫn xoay máy (`hinhhoc.huong_dan`), ảnh xem trước ở góc đó,
điểm cấu trúc trước và sau.

## Notebook (thứ tự lập luận)

| bước | notebook | câu hỏi |
|---|---|---|
| 1 | `notebooks/uchida_goc.ipynb` | repo Uchida gốc làm gì (4 ảnh demo) |
| 2 | `notebooks/buoc2_pipeline.ipynb` | pipeline đề xuất làm gì, từng bước, trên cùng 4 ảnh; giải trực tiếp so với tìm kiếm |
| 3 | `notebooks/bm1_phan_bia.ipynb` | quyết định chọn góc có dựa vào phần bịa không |
| 4 | `notebooks/bm2_dap_an.ipynb` | biết đúng kiểu thì đưa chủ thể về đúng chỗ tốt hơn bao nhiêu |
| 5 | `notebooks/tang_b1_canh.ipynb` → `tang_b2_bang2.ipynb` | so với Uchida gốc trên cảnh thật (giao thức Tang et al., CVPR 2026) |

Notebook được SINH từ `tao_notebook/*.py`. Sửa bộ sinh rồi chạy lại, đừng sửa tay file `.ipynb`.

## Dùng trên Kaggle / Colab

Ô đầu mỗi notebook tự làm việc này:

```python
!git clone --depth 1 https://github.com/bach04py/camera-composition-optimize.git /kaggle/working/bocuc_repo
!pip install -q -r /kaggle/working/bocuc_repo/requirements.txt
import sys; sys.path.insert(0, '/kaggle/working/bocuc_repo')
```

Địa chỉ repo nằm ở MỘT chỗ: `REPO_URL` trong `tao_notebook/chung.py`. Bật GPU và Internet, chạy `MODE = 'smoke'` trước.

## Cấu trúc gói `bocuc/`

| file | nội dung |
|---|---|
| `cauhinh.py` | mọi tham số (`CH`): miền góc, lưới, ràng buộc, σ, trục theo kiểu |
| `anh.py`, `saliency.py`, `dosau.py` | đọc ảnh; U2Net; MoGe |
| `hinhhoc.py` | nới khung, dựng cảnh, chiếu lại, ảnh xem trước, `huong_dan` |
| `diem.py`, `duong.py` | hàm điểm cấu trúc (thirds, center, balance, symmetry); đường kẻ |
| `timgoc.py` | tìm góc: lưới + COBYLA trong ràng buộc lỗ / phần bịa / giữ chủ thể |
| `giaitich.py` | góc đưa trọng tâm tới điểm đích bằng công thức (rot, cen), có sửa trọng tâm và co về biên |
| `ven.py`, `sampnet.py` | mô hình chấm: VEN (của Uchida), SAMP-Net (độc lập) |
| `danhgia.py`, `thinghiem.py` | giao thức ảnh có đáp án; Benchmark 1, 2 |
| `tang.py`, `tuthe.py`, `canh3d.py`, `noikhung.py` | giao thức Tang: cảnh DL3DV, 3DGS, quy đổi góc, nới khung diffusion |
| `caidat.py`, `ngoai/uchida_tang.py` | cài pytorch3d / gsplat / repo Uchida; chạy repo Uchida |
| `gia.py` | mô hình và cảnh giả để kiểm thử |

## Quy tắc

1. Sửa logic chỉ trong `bocuc/`. Sửa xong: `pip install -r requirements-dev.txt && python -m pytest -q tests`.
2. `scipy==1.15.3` được ghim: từ 1.16, COBYLA đổi cài đặt (PRIMA) và cho góc khác với cùng code.
3. Mã phiên bản `bocuc.ma_phien_ban()` băm nội dung mã nguồn; kết quả ghi kèm mã này và commit git.
4. Chạy thử notebook không GPU: `BOCUC_GIA=1 BOCUC_LIB=. python chay_notebook.py notebooks/<tên>.ipynb smoke`.
