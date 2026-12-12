"""Nới khung bằng diffusion — thay cho Photoshop Generative Fill mà Uchida et al. dùng.

Chỉ dùng cho BASELINE Uchida† (Tang et al. chạy Uchida trên ảnh nới khung tự động). Pipeline đề xuất
giữ cách nới của nó (cv2.INPAINT_TELEA, hinhhoc.extend mặc định).

`op_sd()` trả một hàm op(canvas, mặt nạ 0/255, mặt nạ đếm, seed) đúng chữ ký mà hinhhoc.extend nhận,
nên canvas luôn có cùng hình học: ảnh gốc ở giữa, nới mỗi bên pad × cạnh dài (0,5 = tỉ lệ 256/512
của ảnh demo Uchida).
"""
import numpy as np
import cv2

# stabilityai đã gỡ SD2 khỏi Hugging Face (khoảng 11/2025): thử bản gốc, rồi bản sao, rồi SDXL-inpainting.
UNG_VIEN = ['stabilityai/stable-diffusion-2-inpainting',
            'Zlhugface1/stable-diffusion-2-inpainting',
            'alwold/stable-diffusion-2-inpainting',
            'diffusers/stable-diffusion-xl-1.0-inpainting-0.1']
_OP, ID = None, None


def nap_sd(ung_vien=None, device='cuda', log=print):
    """Nạp mô hình inpainting đầu tiên tải được. Trả id mô hình (None nếu hỏng hết)."""
    global _OP, ID
    import torch
    from diffusers import AutoPipelineForInpainting
    for mid in (ung_vien or UNG_VIEN):
        try:
            kw = {} if 'xl' in mid else dict(safety_checker=None, requires_safety_checker=False)
            _OP = AutoPipelineForInpainting.from_pretrained(
                mid, torch_dtype=torch.float16 if device == 'cuda' else torch.float32, **kw).to(device)
            _OP.set_progress_bar_config(disable=True); ID = mid
            log(f'nới khung bằng {mid}' + ('' if mid.startswith('stabilityai/') else ' (bản sao/mô hình khác: ghi rõ trong báo cáo)'))
            return mid
        except Exception as e:
            log(f'  {mid} hỏng: {repr(e)[:160]}')
    return None


def dat_sd(op, mid='gia'):
    global _OP, ID
    _OP, ID = op, mid


def op_sd(steps=20, device='cuda'):
    """Hàm vá viền cho hinhhoc.extend(op=...). Prompt rỗng, guidance 1 (không điều kiện), seed cố định."""
    if _OP is None:
        raise RuntimeError('chưa nạp mô hình: gọi noikhung.nap_sd()')
    import torch
    from PIL import Image

    def op(cv, m8, fk, seed):
        Hc, Wc = cv.shape[:2]; side = 1024 if 'xl' in str(ID) else 512; s = side / max(Hc, Wc)
        hh, ww = max(64, int(round(Hc * s / 8)) * 8), max(64, int(round(Wc * s / 8)) * 8)
        out = _OP(prompt='', guidance_scale=1.0, num_inference_steps=steps,
                  generator=torch.Generator(device=device).manual_seed(int(seed)),
                  image=Image.fromarray(cv2.resize(cv, (ww, hh), interpolation=cv2.INTER_AREA)),
                  mask_image=Image.fromarray(cv2.resize(m8, (ww, hh), interpolation=cv2.INTER_NEAREST))).images[0]
        ex = cv2.resize(np.array(out), (Wc, Hc), interpolation=cv2.INTER_CUBIC)
        return np.where((m8 > 0)[..., None], ex, cv).astype(np.uint8)      # chỉ thay đúng phần nới
    return op
