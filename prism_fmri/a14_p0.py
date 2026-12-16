# -*- coding: utf-8 -*-
# A14 P0 (총괄 인계 12-16, 사용자 확인 20:01) — 비용 측정, 학습 없음
#  학습 경로: GT SLat(정규화) + 잡음 → x_t → 텍스트판 2단계 flow(얼림, no_grad 우회) → x̂₀ = (1−σ)x_t − (σ + (1−σ)t)·v → 역정규화
#            → GS 디코더(얼림) → Gaussian → 흰 배경 512² 렌더(자극 카메라 거리 1.5 · FOV 56 · 고도 30, 방위 뷰 수만큼 고르게) → 미분판 L_tex(s₁ · s₂ Huber) → backward
#  학습할 것 대신 조건 문장 임베딩 [1, 77, 768]에 requires_grad를 걸어 flow 전체를 지나는 역전파 비용을 잰다 (S1의 FiLM 모듈보다 무거운 쪽 = 위로 잡은 값)
#  ① 뷰 1 · 2 · 4 × 물체(검증 중앙 크기 · 가장 큰 것): peak 메모리 · 초/step(3번 평균, 1번 버림) · 활성 칸 · Gaussian 수, flow gradient checkpointing 켬
#  ② 미분판 L_tex ↔ numpy 평가식: 같은 그림 N장에서 특징 12개 · s₁ · s₂ 상관 (r ≥ 0.99)
#  ③ 유한차분 부호: fp32(autocast 끔), 방향 d = −∇/|∇|, (L(+ε) − L(−ε)) / 2ε ↔ ∇ · d
# 사용 (meshgen venv): python a14_p0.py --trellis_repo … --lat <lat150> --val <val_uids.txt> --app_npz <prism_a9/app_target_global.npz> --eqdir <렌더 폴더> --out <json>
import os, sys, glob, json, time, argparse, numpy as np, torch, torch.nn.functional as F
p = argparse.ArgumentParser()
p.add_argument('--trellis_repo', required=True); p.add_argument('--lat', required=True); p.add_argument('--val', required=True); p.add_argument('--app_npz', required=True)
p.add_argument('--eqdir', required=True); p.add_argument('--out', required=True); p.add_argument('--views', default='1,2,4'); p.add_argument('--t', type=float, default=0.5); p.add_argument('--neq', type=int, default=60)
a = p.parse_args()
sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
import trellis.modules.sparse as sp
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils
from a14_tex import Tex, tex_np, R
dev = 'cuda'; SMIN = 1e-5; OUT = {}
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub'); TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
pipe = TrellisTextTo3DPipeline.from_pretrained(TROOT); pipe.cuda()
NORM = json.load(open(f'{TROOT}/pipeline.json'))['args']['slat_normalization']; MU = torch.tensor(NORM['mean'])[None].to(dev); SD = torch.tensor(NORM['std'])[None].to(dev)
flow = pipe.models['slat_flow_model']; dec = pipe.models['slat_decoder_gs']
for m in (flow, dec):
    m.convert_to_fp32(); m.use_fp16 = False; m.dtype = torch.float32
    for q in m.parameters(): q.requires_grad = False
    m.eval()
import torch.utils.checkpoint as _ck
for b in flow.blocks:
    _f = b.forward; b.forward = (lambda f: (lambda *x, **k: _ck.checkpoint(f, *x, use_reentrant=False, **k)))(_f)
tex = Tex(a.app_npz)
with torch.no_grad(): COND = pipe.encode_text(['a car']).float()

# ② 미분판 ↔ numpy
import cv2
fs = sorted(glob.glob(f'{a.eqdir}/*/0.png'))[: a.neq]; Tn, Tt = [], []
for f in fs:
    im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED); al = im[..., 3:4].astype(np.float32) / 255
    bgr = (im[..., :3].astype(np.float32) * al + 255 * (1 - al)).round().clip(0, 255).astype(np.uint8)
    r_ = tex_np(bgr)
    if r_ is None: continue
    tn, mi = r_; rgb = torch.from_numpy(bgr[..., ::-1].astype(np.float32) / 255).permute(2, 0, 1).to(dev)
    with torch.no_grad(): tt = tex.feats(rgb, torch.from_numpy(mi).to(dev)).cpu().numpy()
    Tn.append(tn); Tt.append(tt)
Tn, Tt = np.array(Tn), np.array(Tt); Sn = tex.s12(torch.from_numpy(Tn).float().to(dev)).cpu().numpy(); St = tex.s12(torch.from_numpy(Tt).float().to(dev)).cpu().numpy()
OUT['equiv'] = {'n': len(Tn), 'r_feat_min': float(min(np.corrcoef(Tn[:, j], Tt[:, j])[0, 1] for j in range(12))), 'r_feat': [round(float(np.corrcoef(Tn[:, j], Tt[:, j])[0, 1]), 4) for j in range(12)],
                'r_s1': float(np.corrcoef(Sn[:, 0], St[:, 0])[0, 1]), 'r_s2': float(np.corrcoef(Sn[:, 1], St[:, 1])[0, 1]), 'mean_abs_diff_feat': float(np.abs(Tn - Tt).mean())}
print('[equiv]', json.dumps(OUT['equiv']), flush=True)

V = [l.strip() for l in open(a.val) if l.strip() and os.path.exists(f'{a.lat}/{l.strip()}.npz')]
sz = sorted((np.load(f'{a.lat}/{u}.npz')['coords'].shape[0], u) for u in V); OBJ = {'median': sz[len(sz) // 2][1], 'largest': sz[-1][1]}


def load(u):
    z = np.load(f'{a.lat}/{u}.npz'); co = torch.cat([torch.zeros(len(z['coords']), 1, dtype=torch.int32), torch.from_numpy(z['coords'].astype(np.int32))], 1).to(dev)
    return co, (torch.from_numpy(z['feats']).float().to(dev) - MU) / SD


def cams(nv):
    yaws = [float(np.deg2rad(360 / nv * i)) for i in range(nv)]
    return render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, [float(np.deg2rad(30))] * nv, 1.5, 56)


def step(co, x0, cond, nv, amp=True, masks=None, tgt=None, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed); e = torch.randn(x0.shape, generator=g, device=dev); t = torch.tensor([a.t], device=dev)
    xt = (1 - t) * x0 + (SMIN + (1 - SMIN) * t) * e
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        v = flow(sp.SparseTensor(feats=xt, coords=co), t * 1000, cond).feats.float()
    xh = (1 - SMIN) * xt - (SMIN + (1 - SMIN) * t) * v
    gs = dec(sp.SparseTensor(feats=xh * SD + MU, coords=co))[0]   # 디코더는 fp32 그대로 (Gaussian 값을 래스터라이저가 fp32로 받음)
    ex, inn = cams(nv); rnd = render_utils.get_renderer(gs, resolution=R, bg_color=(1, 1, 1)); L = 0; imgs = []
    for i in range(nv):
        img = rnd.render(gs, ex[i], inn[i])['color'].float().clamp(0, 1); imgs.append(img)
        if masks is None: continue
        s = tex.s12(tex.feats(img, masks[i])); L = L + F.huber_loss(s, tgt[i])
    return L, imgs, gs


OUT['cost'] = {}
for nm, u in OBJ.items():
    co, x0 = load(u)
    for nv in [int(v) for v in a.views.split(',')]:
        cond = COND.clone().requires_grad_(True)
        with torch.no_grad():   # 고정 마스크 · 표적 = 잡음 없는 GT 디코딩 렌더 (P0은 비용만)
            _, im0, gs0 = step(co, x0, COND, nv, amp=True)
            masks, tgt = [], []
            for img in im0:
                u8 = (img.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8); r_ = tex_np(u8[..., ::-1].copy())
                mi = torch.from_numpy(r_[1] if r_ else u8.min(2) < 235).to(dev); masks.append(mi); tgt.append(tex.s12(tex.feats(img, mi)) + 0.1)
        ng = int(gs0.get_xyz.shape[0]); T = []; ok = True
        for it in range(4):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            try:
                cond.grad = None; L, _, _ = step(co, x0, cond, nv, amp=True, masks=masks, tgt=tgt, seed=it); L.backward(); torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError as e_:
                ok = False; print('[OOM]', nm, nv, flush=True); torch.cuda.empty_cache(); break
            T.append(time.time() - t0)
        OUT['cost'][f'{nm}_{nv}v'] = {'uid': u, 'voxels': int(len(co)), 'gaussians': ng, 'ok': ok, 'sec_per_step': float(np.mean(T[1:])) if len(T) > 1 else None,
                                      'peak_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), 'loss': float(L) if ok else None, 'grad_norm': float(cond.grad.norm()) if ok else None}
        print('[cost]', nm, nv, json.dumps(OUT['cost'][f'{nm}_{nv}v']), flush=True)
        if nm == 'median' and nv == min(int(v) for v in a.views.split(',')):   # ③ 유한차분 (fp32)
            cond = COND.clone().requires_grad_(True); L, _, _ = step(co, x0, cond, nv, amp=False, masks=masks, tgt=tgt); L.backward(); gvec = cond.grad.detach().clone()
            d = -gvec / gvec.norm(); FD = []
            for eps in (1e-2, 3e-2, 1e-1):
                with torch.no_grad():
                    Lp, _, _ = step(co, x0, COND + eps * d, nv, amp=False, masks=masks, tgt=tgt); Lm, _, _ = step(co, x0, COND - eps * d, nv, amp=False, masks=masks, tgt=tgt)
                FD.append({'eps': eps, 'fd': float((Lp - Lm) / (2 * eps)), 'grad_dot_d': float((gvec * d).sum()), 'L0': float(L), 'Lp': float(Lp), 'Lm': float(Lm)})
            OUT['fd'] = FD; print('[fd]', json.dumps(FD), flush=True)
json.dump(OUT, open(a.out, 'w'), indent=1); print('A14_P0_DONE', flush=True)
