# -*- coding: utf-8 -*-
# A14 (총괄 인계 12-16, 사용자 확인 20:01): 질감 12특징 · s₁ · s₂의 미분판 (torch) — v9_feat.py · v10_render_tex.py tex_of와 같은 식
#  numpy 식: 흰 배경 BGR uint8 → 마스크 min(RGB) < 235 → 512² INTER_AREA → 마스크 7 × 7 erode → cv2 Lab(uint8) L* → 물체 밖을 물체 평균으로 채우고 평균 뺌
#            → 2D Hann × FFT2 → |F|² → 반경 [4,16) · [16,48) · [48,160) × 방향 0 · 45 · 90 · 135° ±22.5° 평균 파워 → log(+1e-6)
#  미분판: 그림 [3, H, W] 0 ~ 1(흰 배경 합성한 RGB), 마스크는 밖에서 받은 고정 bool (문턱 · erode는 미분 안 함 — 정답 쪽 고정 마스크),
#          L* = CIE 식(sRGB 선형화 → Y → 116 f(Y) − 16), uint8 양자화 없음. 512²가 아니면 area 평균으로 줄임(1024 → 512는 2 × 2 평균 = INTER_AREA)
#  s₁ · s₂ = a9_app.py 전체 표준화판: ((tex − mt) / sdt) @ Vt[:2]ᵀ − mp) / sdp  (prism_a9/app_target_global.npz)
import numpy as np, torch, torch.nn.functional as F
R = 512
_fy, _fx = np.fft.fftfreq(R)[:, None] * R, np.fft.fftfreq(R)[None] * R
_fr = np.hypot(_fy, _fx); _ang = (np.degrees(np.arctan2(_fy, _fx)) + 180) % 180
BANDS = [(4, 16), (16, 48), (48, 160)]
_ORI = [((_ang >= o - 22.5) & (_ang < o + 22.5)) | ((_ang >= o + 157.5)) if o == 0 else ((_ang >= o - 22.5) & (_ang < o + 22.5)) for o in (0, 45, 90, 135)]
BMASK = np.stack([((_fr >= lo) & (_fr < hi) & om) for lo, hi in BANDS for om in _ORI]).astype(np.float32)   # [12, R, R]
HANN = np.outer(np.hanning(R), np.hanning(R)).astype(np.float32)


class Tex(torch.nn.Module):
    def __init__(self, app_npz=None, device='cuda'):
        super().__init__()
        self.register_buffer('bm', torch.from_numpy(BMASK)); self.register_buffer('hann', torch.from_numpy(HANN)); self.register_buffer('cnt', torch.from_numpy(BMASK.sum((1, 2))))
        if app_npz:
            z = np.load(app_npz)
            for k in ('Vt', 'sdt', 'mt', 'mp', 'sdp'): self.register_buffer(k, torch.from_numpy(z[k].astype(np.float32)))
        self.to(device)

    @staticmethod
    def lstar(rgb):   # [3, H, W] sRGB 0 ~ 1 → L* 0 ~ 100
        c = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb.clamp_min(0) + 0.055) / 1.055) ** 2.4)
        Y = 0.212671 * c[0] + 0.715160 * c[1] + 0.072169 * c[2]
        f = torch.where(Y > 0.008856, Y.clamp_min(1e-8) ** (1 / 3), 7.787 * Y + 16 / 116)
        return 116 * f - 16

    def feats(self, rgb, mask):   # rgb [3, H, W] 0 ~ 1 (흰 배경), mask [R, R] bool (고정) → [12]
        if rgb.shape[-1] != R: rgb = F.adaptive_avg_pool2d(rgb[None], R)[0]
        L = self.lstar(rgb.float()); m = mask.to(L.dtype); mu = (L * m).sum() / m.sum().clamp_min(1)
        Lf = (L * m + mu * (1 - m)) - mu
        P = torch.fft.fft2(Lf * self.hann).abs() ** 2
        return torch.log((P[None] * self.bm).sum((1, 2)) / self.cnt + 1e-6)

    def s12(self, tex):   # [.., 12] → [.., 2]
        return (((tex - self.mt) / self.sdt) @ self.Vt[:2].T - self.mp) / self.sdp


def mask_np(rgb_u8):   # numpy 규칙 그대로 (512² RGB uint8 흰 배경) → 고정 마스크
    import cv2
    m0 = rgb_u8.min(2) < 235
    if m0.sum() < 500: return None
    m = m0 if rgb_u8.shape[0] == R else cv2.resize(m0.astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool)
    mi = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return mi if mi.sum() >= 50 else m


def tex_np(bgr_u8):   # v10_render_tex.tex_of와 같은 식 (참조)
    import cv2
    m0 = bgr_u8.min(2) < 235
    if m0.sum() < 500: return None
    f = cv2.resize(bgr_u8, (R, R), interpolation=cv2.INTER_AREA)
    m = cv2.resize(m0.astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool)
    mi = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if mi.sum() < 50: mi = m
    L = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)[..., 0] * (100 / 255)
    Lf = np.where(mi, L, L[mi].mean()) - L[mi].mean(); P = np.abs(np.fft.fft2(Lf * np.outer(np.hanning(R), np.hanning(R)))) ** 2
    return np.array([float(np.log(P[bm.astype(bool)].mean() + 1e-6)) for bm in BMASK]), mi
