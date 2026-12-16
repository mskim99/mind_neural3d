# -*- coding: utf-8 -*-
# A14 P2 (총괄 인계 12-16, 사용자 확인 20:01) — 통로 민감도: t 구간별로 조건이 x̂₀ 렌더 질감을 얼마나 움직이나 + 렌더 손실 기울기 크기, 학습 없음
#  물체: val 123에서 범주마다 2개(목록 앞부터, 26개). GT SLat(정규화) · 활성 칸 · 잡음(물체마다 seed 고정) 같게, t = 0.1 · 0.3 · 0.5 · 0.7 · 0.9 (5구간 가운데)
#  대리 조건 방향 = 지금 Base 세밀함 문장 쌍 "a {c} with fine surface details and patterns" − "a {c} with a smooth plain surface" (trellis_tools 조향과 같이 v = v_c + α · (v⁺ − v⁻), CFG 없이)
#  ① 민감도: α = +1 · −1의 x̂₀ = (1−σ)x_t − (σ + (1−σ)t)·v → GS 디코더 → 자극 카메라 6뷰(P1 방향: 방위 90 − 60k) → numpy 질감 → s₁ · s₂, Δ = s(+1) − s(−1)
#  ② 기울기: α = 0에서 L_tex = Huber(s₁ · s₂ − 자극 정답) (미분판, 마스크 = P1 GT 디코딩 렌더 고정), 조건 문장 임베딩 기울기 노름 (P0과 같은 대리)
#  ③ x̂₀ 품질: α = 0 x̂₀ 렌더 s₁ ↔ GT 디코딩 렌더 s₁ 상관 (t가 클수록 흐려짐)
# 사용 (meshgen venv): python a14_p2.py --trellis_repo … --lat … --val … --app_npz … --p1 <prism_a14/p1> --ann <core_train_list> --out <json>
import os, sys, glob, json, time, argparse, numpy as np, torch, torch.nn.functional as F
p = argparse.ArgumentParser()
for k in ('trellis_repo', 'lat', 'val', 'app_npz', 'p1', 'ann', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--per_cat', type=int, default=2); p.add_argument('--ts', default='0.1,0.3,0.5,0.7,0.9'); p.add_argument('--alpha', type=float, default=1.0)
a = p.parse_args()
sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
import cv2
import trellis.modules.sparse as sp
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils
from a14_tex import Tex, tex_np, mask_np, R
dev = 'cuda'; SMIN = 1e-5
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub'); TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
pipe = TrellisTextTo3DPipeline.from_pretrained(TROOT); pipe.cuda()
NORM = json.load(open(f'{TROOT}/pipeline.json'))['args']['slat_normalization']; MU = torch.tensor(NORM['mean'])[None].to(dev); SD = torch.tensor(NORM['std'])[None].to(dev)
flow = pipe.models['slat_flow_model']; dec = pipe.models['slat_decoder_gs']
for m in (flow, dec):
    m.convert_to_fp32(); m.use_fp16 = False; m.dtype = torch.float32; m.eval()
    for q in m.parameters(): q.requires_grad = False
import torch.utils.checkpoint as _ck
for b in flow.blocks:
    _f = b.forward; b.forward = (lambda f: (lambda *x, **k: _ck.checkpoint(f, *x, use_reentrant=False, **k)))(_f)
tex = Tex(a.app_npz); Z = np.load(a.app_npz); APP = {str(k).split('/')[-1]: Z['app'][i] for i, k in enumerate(Z['keys']) if Z['ok'][i]}
NAME = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor', '03636649': 'lamp',
        '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone', '04530566': 'boat'}   # Base 문장 이름과 같음
cat = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}
B1 = json.load(open(f'{a.p1}/p1_b.json')); off, sg = B1['align']['best_offset'], B1['align']['best_sign']; YAWS = [off + sg * 60 * k for k in range(6)]
V = [l.strip() for l in open(a.val) if l.strip() and l.strip() in B1['obj'] and B1['obj'][l.strip()]['s12'] is not None and l.strip() in APP]
O = []
for c in sorted(NAME): O += [u for u in V if cat[u] == c][: a.per_cat]
ex, inn = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([float(np.deg2rad(y)) for y in YAWS], [float(np.deg2rad(30))] * 6, 1.5, 56)
art = lambda s: ('an ' if s[0] in 'aeiou' else 'a ') + s
with torch.no_grad():
    TXT = {c: (pipe.encode_text([art(n)]).float(), pipe.encode_text([f'{art(n)} with fine surface details and patterns']).float(), pipe.encode_text([f'{art(n)} with a smooth plain surface']).float()) for c, n in NAME.items()}


def load(u):
    z = np.load(f'{a.lat}/{u}.npz'); co = torch.cat([torch.zeros(len(z['coords']), 1, dtype=torch.int32), torch.from_numpy(z['coords'].astype(np.int32))], 1).to(dev)
    return co, (torch.from_numpy(z['feats']).float().to(dev) - MU) / SD


def vel(xt, co, t, c):
    with torch.autocast('cuda', dtype=torch.bfloat16): return flow(sp.SparseTensor(feats=xt, coords=co), torch.tensor([t * 1000.0], device=dev), c).feats.float()


def renders(xh, co):
    gs = dec(sp.SparseTensor(feats=xh * SD + MU, coords=co))[0]; rnd = render_utils.get_renderer(gs, resolution=R, bg_color=(1, 1, 1))
    return [rnd.render(gs, ex[i], inn[i])['color'].float().clamp(0, 1) for i in range(6)]


def s12_np(imgs):
    T = []
    for im in imgs:
        u8 = (im.detach().permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8); r_ = tex_np(np.ascontiguousarray(u8[..., ::-1]))
        if r_ is not None: T.append(r_[0])
    return tex.s12(torch.from_numpy(np.mean(T, 0)).float().to(dev)).cpu().numpy() if len(T) >= 4 else None


TS = [float(x) for x in a.ts.split(',')]; RES = {t: [] for t in TS}; t0 = time.time()
for oi, u in enumerate(O):
    co, x0 = load(u); c0, cp, cm = TXT[cat[u]]; g = torch.Generator(device=dev).manual_seed(1000 + oi); e = torch.randn(x0.shape, generator=g, device=dev)
    MK = []
    for k in range(6):   # 고정 마스크 = P1 GT 디코딩 렌더
        im = cv2.imread(f'{a.p1}/rb/{u}/{k}.png', cv2.IMREAD_UNCHANGED); al = im[..., 3:4].astype(np.float32) / 255
        mi = mask_np((im[..., :3].astype(np.float32) * al + 255 * (1 - al)).round().clip(0, 255).astype(np.uint8)[..., ::-1]); MK.append(None if mi is None else torch.from_numpy(mi).to(dev))
    tgt = torch.tensor(APP[u], dtype=torch.float32, device=dev)
    for t in TS:
        xt = (1 - t) * x0 + (SMIN + (1 - SMIN) * t) * e; kx = SMIN + (1 - SMIN) * t
        with torch.no_grad():
            v0 = vel(xt, co, t, c0); d = vel(xt, co, t, cp) - vel(xt, co, t, cm)
            S = {al: s12_np(renders((1 - SMIN) * xt - kx * (v0 + al * d), co)) for al in (a.alpha, -a.alpha, 0.0)}
        cond = c0.clone().requires_grad_(True); v = vel(xt, co, t, cond); imgs = renders((1 - SMIN) * xt - kx * v, co); L = 0
        for k in range(6):
            if MK[k] is not None: L = L + F.huber_loss(tex.s12(tex.feats(imgs[k], MK[k])), tgt)
        L.backward()
        ok = all(S[x] is not None for x in S)
        RES[t].append({'uid': u, 'cat': cat[u], 'ds': (S[a.alpha] - S[-a.alpha]).tolist() if ok else None, 's0': S[0.0].tolist() if S[0.0] is not None else None,
                       'gt': B1['obj'][u]['s12'], 'stim': APP[u].tolist(), 'grad': float(cond.grad.norm()), 'L': float(L), 'dnorm_ratio': float(d.norm() / v0.norm())})
    print(f'[p2] {oi + 1}/{len(O)} {u[:8]} {NAME[cat[u]]} | ' + ' '.join(f't{t}: Δs1 {RES[t][-1]["ds"][0]:+.3f} g {RES[t][-1]["grad"]:.4f}' if RES[t][-1]['ds'] else f't{t}: -' for t in TS) + f' | {time.time() - t0:.0f}s', flush=True)
SUM = {}
rg = np.random.default_rng(0)
for t in TS:
    R_ = [r for r in RES[t] if r['ds']]; ds = np.array([r['ds'] for r in R_]); gr = np.array([r['grad'] for r in RES[t]])
    s0 = np.array([r['s0'] for r in R_]); gt = np.array([r['gt'] for r in R_])
    bs = [ds[rg.integers(0, len(ds), len(ds))].mean(0) for _ in range(2000)]
    SUM[t] = {'n': len(R_), 'ds_mean': ds.mean(0).tolist(), 'ds_ci': [np.percentile(bs, 2.5, 0).tolist(), np.percentile(bs, 97.5, 0).tolist()], 'ds_absmean': np.abs(ds).mean(0).tolist(),
              'ds1_pos_frac': float((ds[:, 0] > 0).mean()), 'grad_mean': float(gr.mean()), 'grad_median': float(np.median(gr)),
              'r_s0_gt': [float(np.corrcoef(s0[:, j], gt[:, j])[0, 1]) for j in range(2)], 'dnorm_ratio': float(np.mean([r['dnorm_ratio'] for r in RES[t]]))}
    print(f'[sum] t {t}: Δs1 {SUM[t]["ds_mean"][0]:+.3f} [{SUM[t]["ds_ci"][0][0]:+.3f}, {SUM[t]["ds_ci"][1][0]:+.3f}] |Δs1| {SUM[t]["ds_absmean"][0]:.3f} + 비율 {SUM[t]["ds1_pos_frac"]:.2f} · Δs2 {SUM[t]["ds_mean"][1]:+.3f} · 기울기 {SUM[t]["grad_mean"]:.4f} · x̂₀ s1↔GT r {SUM[t]["r_s0_gt"][0]:.2f} · |d|/|v| {SUM[t]["dnorm_ratio"]:.3f}', flush=True)
json.dump({'objs': O, 'yaws': YAWS, 'alpha': a.alpha, 'sum': {str(k): v for k, v in SUM.items()}, 'per': {str(k): v for k, v in RES.items()}}, open(a.out, 'w'), indent=0); print('A14_P2_DONE', flush=True)
