# -*- coding: utf-8 -*-
# A14 S1 평가 (총괄 인계 12-16 · 21:1x 승인): val 123, GT 점유(lat150 coords), 텍스트판 2단계 25 step 생성 → GS 디코딩 → 자극 카메라 6뷰(P1 방향) → numpy 질감 → s₁ · s₂
#  샘플러 = TRELLIS FlowEuler 그대로(25 step, rescale_t 3, σ_min 1e-5, t: 1 → 0), CFG 구간 [0.5, 0.95] · g 7.5
#  조건별 CFG (설계 1-4절): 구간 안 v = v₀ + (1 + g)(v_c − v₀) + s_A(v_cA − v_c), 밖 v = v_c + s_A(v_cA − v_c)
#     v₀ = 빈 문장 · A 끔, v_c = "a {GT 범주}" · A 끔, v_cA = 문장 · A 켬(진짜 a = 그 물체 자극 s₁ · s₂). --film none이면 Base(= s_A 0)
#  섞기 모델도 평가 때는 진짜 a를 넣는다 → Δr = r(진짜 모델) − r(섞기 모델)
#  잡음: 물체마다 torch.Generator(seed · 1000 + 순번) CPU randn [N, 8]
#  감시: 렌더 전경 비율(GT 마스크 대비), 평균 밝기, 채도(전경 (max − min)/255)
# 출력 <out>/eval.json (uid → s12 · tex · cover · bright · sat), <out>/r0/<uid>.png (0번 뷰)
# 사용 (meshgen venv): python a14_s1_eval.py --trellis_repo … --lat … --masks … --app_npz … --p1 … --ann … --film <film_best.pt | none> --sA 1 --seed 0 --out …
import os, sys, glob, json, time, argparse, numpy as np, torch, torch.nn as nn
p = argparse.ArgumentParser()
for k in ('trellis_repo', 'lat', 'masks', 'app_npz', 'p1', 'ann', 'film', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--val_list', default=''); p.add_argument('--sA', type=float, default=1.0)
p.add_argument('--a_json', default='')   # 12-17 A14 S2a: 조건 a를 이 값으로 바꿈 {uid: [s₁, s₂]} (평가 정답 stim은 그대로 자극 값)
p.add_argument('--extra_views', default='')   # 12-17 S1 감시: 학습에 안 쓴 카메라 '방위:고도,…'(도, P1 방향 기준 오프셋) → s₁ · s₂_x
p.add_argument('--seed', type=int, default=0); p.add_argument('--limit', type=int, default=0)
a = p.parse_args(); os.makedirs(f'{a.out}/r0', exist_ok=True)
sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
from PIL import Image
import trellis.modules.sparse as sp
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils
from a14_tex import Tex, tex_np, R
dev = 'cuda'; SMIN = 1e-5
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub'); TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
PJ = json.load(open(f'{TROOT}/pipeline.json'))['args']; SPR = PJ['slat_sampler']['params']; NORM = PJ['slat_normalization']
MU = torch.tensor(NORM['mean'])[None].to(dev); SD = torch.tensor(NORM['std'])[None].to(dev)
STEPS, G, CI, RT = SPR['steps'], SPR['cfg_strength'], SPR['cfg_interval'], SPR['rescale_t']
NAME = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
        '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}
cat = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}
pipe = TrellisTextTo3DPipeline.from_pretrained(TROOT); pipe.cuda()
with torch.no_grad():
    TXT = {s: pipe.encode_text([NAME[s]]).float() for s in NAME}; NULL = pipe.text_cond_model['null_cond'].float()
flow = pipe.models['slat_flow_model']; dec = pipe.models['slat_decoder_gs']
for m in (flow, dec):
    m.convert_to_fp32(); m.use_fp16 = False; m.dtype = torch.float32; m.eval()
CTX = {}; FILM = None
if a.film != 'none':
    ck = torch.load(a.film, map_location='cpu'); BIDX = ck['blocks']; hid = ck['args'].get('hid', 128)
    FILM = nn.ModuleList([nn.Sequential(nn.Linear(2, hid), nn.SiLU(), nn.Linear(hid, 2 * 768)) for _ in BIDX]); FILM.load_state_dict({k[4:]: v for k, v in ck['film'].items()}); FILM.to(dev).eval()
    def mk_hook(j):
        def hook(mod, inp, out):
            gb = CTX.get('gb')
            if gb is None: return out
            g, b = gb[j].chunk(2, -1)
            return out.replace(out.feats * (1 + g.to(out.feats.dtype)) + b.to(out.feats.dtype))
        return hook
    for j, bi in enumerate(BIDX): flow.blocks[bi].register_forward_hook(mk_hook(j))
tex = Tex(a.app_npz); Z = np.load(a.app_npz); APP = {str(k).split('/')[-1]: Z['app'][i].astype(np.float32) for i, k in enumerate(Z['keys']) if Z['ok'][i]}
B1 = json.load(open(f'{a.p1}/p1_b.json')); YAWS = [B1['align']['best_offset'] + B1['align']['best_sign'] * 60 * k for k in range(6)]
EX, IN = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([float(np.deg2rad(y)) for y in YAWS], [float(np.deg2rad(30))] * 6, 1.5, 56)
VL = a.val_list or f'{a.lat}/val_uids.txt'
AJ = {u: np.array(v, np.float32) for u, v in json.load(open(a.a_json)).items()} if a.a_json else None
V = [l.strip() for l in open(VL) if l.strip() and os.path.exists(f'{a.lat}/{l.strip()}.npz') and l.strip() in APP and (AJ is None or l.strip() in AJ)][: a.limit or None]
XV = [(float(x.split(':')[0]), float(x.split(':')[1])) for x in a.extra_views.split(',') if x]
if XV: EXX, INX = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([float(np.deg2rad(YAWS[0] + B1['align']['best_sign'] * y)) for y, _ in XV], [float(np.deg2rad(e)) for _, e in XV], 1.5, 56)


@torch.no_grad()
def vel(xt, co, t, c, av=None):
    CTX['gb'] = None if av is None else [m(av) for m in FILM]
    with torch.autocast('cuda', dtype=torch.bfloat16): v = flow(sp.SparseTensor(feats=xt, coords=co), torch.tensor([t * 1000.0], device=dev), c).feats.float()
    CTX['gb'] = None; return v


ts = np.linspace(1, 0, STEPS + 1); ts = RT * ts / (1 + (RT - 1) * ts); OUT = {}; t0 = time.time()
for i, u in enumerate(V):
    z = np.load(f'{a.lat}/{u}.npz'); co = torch.cat([torch.zeros(len(z['coords']), 1, dtype=torch.int32), torch.from_numpy(z['coords'].astype(np.int32))], 1).to(dev)
    gen = torch.Generator().manual_seed(a.seed * 1000 + i); x = torch.randn(len(co), flow.in_channels, generator=gen).to(dev)
    c = TXT[cat[u]]; av = torch.from_numpy(AJ[u] if AJ is not None else APP[u])[None].to(dev)
    for t, tp in zip(ts[:-1], ts[1:]):
        vc = vel(x, co, t, c)
        v = vc
        if FILM is not None and a.sA != 0: v = v + a.sA * (vel(x, co, t, c, av) - vc)
        if CI[0] <= t <= CI[1]: v = v + G * (vc - vel(x, co, t, NULL))   # v₀ + (1+g)(v_c − v₀) = v_c + g(v_c − v₀)
        x = x - (t - tp) * v
    with torch.no_grad():
        gs = dec(sp.SparseTensor(feats=x * SD + MU, coords=co))[0]; rnd = render_utils.get_renderer(gs, resolution=R, bg_color=(1, 1, 1))
        M = np.unpackbits(np.load(f'{a.masks}/{u}.npy'))[: 6 * R * R].reshape(6, R, R).astype(bool); T, CV, BR, SA = [], [], [], []
        for k in range(6):
            img = (rnd.render(gs, EX[k], IN[k])['color'].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            if k == 0: Image.fromarray(img).save(f'{a.out}/r0/{u}.png')
            os.makedirs(f'{a.out}/v', exist_ok=True); Image.fromarray(img).save(f'{a.out}/v/{u}_{k}.png')   # 12-23 A43: 얼룩 식(6뷰)용으로 모든 뷰 저장
            fg = img.min(2) < 235; CV.append(float((fg & M[k]).sum() / max(M[k].sum(), 1))); px = img[fg].astype(np.float32)
            if len(px): BR.append(float(px.mean())); SA.append(float(((px.max(1) - px.min(1)) / 255).mean()))
            r_ = tex_np(np.ascontiguousarray(img[..., ::-1]))
            if r_ is not None: T.append(r_[0])
        TX = []
        for k in range(len(XV)):
            img = (rnd.render(gs, EXX[k], INX[k])['color'].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8); r_ = tex_np(np.ascontiguousarray(img[..., ::-1]))
            if r_ is not None: TX.append(r_[0])
    t_ = np.mean(T, 0) if len(T) >= 4 else None
    OUT[u] = {'s12': tex.s12(torch.from_numpy(t_).float().to(dev)).cpu().numpy().tolist() if t_ is not None else None, 'tex': t_.tolist() if t_ is not None else None,
              'cover': float(np.mean(CV)), 'a': (AJ[u] if AJ is not None else APP[u]).tolist(), **({'s12_x': tex.s12(torch.from_numpy(np.mean(TX, 0)).float().to(dev)).cpu().numpy().tolist() if len(TX) >= max(1, len(XV) // 2) else None} if XV else {}), 'bright': float(np.mean(BR)) if BR else None, 'sat': float(np.mean(SA)) if SA else None, 'stim': APP[u].tolist(), 'cat': cat[u]}
    if i % 20 == 0: print(f'[gen] {i + 1}/{len(V)} {u[:8]} s12 {OUT[u]["s12"]} cover {OUT[u]["cover"]:.3f} {time.time() - t0:.0f}s', flush=True)
json.dump({'film': a.film, 'sA': a.sA, 'seed': a.seed, 'obj': OUT}, open(f'{a.out}/eval.json', 'w'), indent=0); print('A14_S1_EVAL_DONE', len(OUT), f'{time.time() - t0:.0f}s', flush=True)
