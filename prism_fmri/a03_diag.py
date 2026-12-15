# -*- coding: utf-8 -*-
# A03 외형 LoRA 학습 원인 분석 (총괄 12-15 14:03, 사용자 14:03 확인) — 4090
#  ① 정답 잠재 통계 vs 파이프라인 정규화 · 모델이 같은 칸에 스스로 만든 잠재 통계
#  ② step 0 손실 (a03_slat_train.py val_loss와 같은 고정 t · 노이즈): fMRI 토큰 / 조건 0 / GT 렌더(뷰 0) DINO 조건,
#     + 모델이 스스로 만든 잠재에 대한 손실(바닥값)
#  ③' 기울기 점검: bs 4 묶음(BlockDiagonalMask) 대 물체 하나씩, xformers cutlass 강제 대 기본 커널
import os, sys, glob, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser()
p.add_argument('--tok', required=True); p.add_argument('--z', required=True); p.add_argument('--v0', required=True)
p.add_argument('--train_list', required=True); p.add_argument('--val_list', required=True); p.add_argument('--out', required=True)
p.add_argument('--trellis_repo', required=True); p.add_argument('--n_gen', type=int, default=8); p.add_argument('--n_stat', type=int, default=300)
a = p.parse_args(); os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
sys.path.insert(0, a.trellis_repo)
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
def set_xf(mode):
    f = _mea_cutlass if mode == 'cutlass' else _mea
    xops.memory_efficient_attention = f; fmha.memory_efficient_attention = f
_hub_load = torch.hub.load
def _hub_load_local(repo, model, *args, **kw):
    d = os.path.join(torch.hub.get_dir(), repo.replace('/', '_') + '_main')
    if isinstance(repo, str) and not os.path.isdir(repo) and os.path.isdir(d) and kw.get('source', 'github') == 'github':
        kw.pop('trust_repo', None); kw.pop('force_reload', None); kw.pop('skip_validation', None); kw['source'] = 'local'
        return _hub_load(d, model, *args, **kw)
    return _hub_load(repo, model, *args, **kw)
torch.hub.load = _hub_load_local
from PIL import Image
from trellis import models as TM
import trellis.modules.sparse as sp
from trellis.pipelines import TrellisImageTo3DPipeline
snaps = sorted(glob.glob(os.path.join(os.environ.get('HF_HOME', ''), 'hub', 'models--microsoft--TRELLIS-image-large', 'snapshots', '*', 'pipeline.json')))
ROOT = os.path.dirname(snaps[-1]); CK = os.path.join(ROOT, 'ckpts'); dev = 'cuda'; SMIN = 1e-5
NORM = json.load(open(os.path.join(ROOT, 'pipeline.json')))['args']['slat_normalization']
MU = torch.tensor(NORM['mean'])[None].to(dev); SD = torch.tensor(NORM['std'])[None].to(dev)
R = {'norm_mean': NORM['mean'], 'norm_std': NORM['std']}
TL = [l.strip() for l in open(a.train_list) if l.strip()]; VA = [l.strip() for l in open(a.val_list) if l.strip()]
ld = lambda u: np.load(f'{a.z}/{u}.npz')
tok = lambda u: torch.from_numpy(np.load(f'{a.tok}/tokens/{u}.npy').astype(np.float32))

# ① 정답 잠재 통계
F_ = np.concatenate([ld(u)['feats'] for u in TL[:a.n_stat]]).astype(np.float64)
R['gt_raw_mean'] = F_.mean(0).tolist(); R['gt_raw_std'] = F_.std(0).tolist()
Fn = (F_ - np.array(NORM['mean'])) / np.array(NORM['std'])
R['gt_norm_mean'] = Fn.mean(0).tolist(); R['gt_norm_std'] = Fn.std(0).tolist(); R['gt_n_vox'] = int(len(F_))
print('[①] 정답 정규화 뒤 채널 평균', np.round(Fn.mean(0), 3).tolist(), '표준편차', np.round(Fn.std(0), 3).tolist(), flush=True)
tk = torch.stack([tok(u) for u in VA[:20]]); R['tok_stats'] = {'mean': float(tk.mean()), 'std': float(tk.std()), 'tok_mean_abs_rowmean': float(tk.mean(-1).abs().mean()), 'tok_row_std': float(tk.std(-1).mean()), 'shape': list(tk.shape)}

# 파이프라인 (DINO 조건 · 스스로 만든 잠재)
pipe = TrellisImageTo3DPipeline.from_pretrained(ROOT); pipe.cuda()
ic = {}
for u in VA:
    im = pipe.preprocess_image(Image.open(f'{a.v0}/{u}.png')); ic[u] = pipe.get_cond([im])['cond'][0].float().cpu()
R['img_cond_stats'] = {'mean': float(torch.stack([ic[u] for u in VA[:20]]).mean()), 'tok_row_std': float(torch.stack([ic[u] for u in VA[:20]]).std(-1).mean())}
print('[cond] fMRI 토큰', R['tok_stats'], '| 그림 DINO', R['img_cond_stats'], flush=True)
GEN = {}
for k, u in enumerate(VA[:a.n_gen]):
    z = ld(u); co = torch.cat([torch.zeros(len(z['coords']), 1, dtype=torch.int32), torch.from_numpy(z['coords'].astype(np.int32))], 1).to(dev)
    for nm, c in (('fmri', tok(u)), ('img', ic[u])):
        c = c[None].to(dev); torch.manual_seed(7 + k)
        sl = pipe.sample_slat({'cond': c, 'neg_cond': torch.zeros_like(c)}, co)
        GEN[(nm, u)] = sl.feats.float().cpu().numpy()
for nm in ('fmri', 'img'):
    G = np.concatenate([GEN[(nm, u)] for u in VA[:a.n_gen]]).astype(np.float64); Gn = (G - np.array(NORM['mean'])) / np.array(NORM['std'])
    R[f'gen_{nm}_norm_mean'] = Gn.mean(0).tolist(); R[f'gen_{nm}_norm_std'] = Gn.std(0).tolist()
    print(f'[①] 모델이 만든 잠재({nm} 조건) 정규화 뒤 평균', np.round(Gn.mean(0), 3).tolist(), '표준편차', np.round(Gn.std(0), 3).tolist(), flush=True)
Gt = np.concatenate([ld(u)['feats'] for u in VA[:a.n_gen]]).astype(np.float64); Gtn = (Gt - np.array(NORM['mean'])) / np.array(NORM['std'])
R['gt_valgen_norm_std'] = Gtn.std(0).tolist()
# 같은 칸에서 모델이 만든 잠재와 정답의 칸별 코사인
R['cos_gen_gt'] = {nm: float(np.mean([np.mean(np.sum(GEN[(nm, u)] * ld(u)['feats'], 1) / (np.linalg.norm(GEN[(nm, u)], axis=1) * np.linalg.norm(ld(u)['feats'], axis=1) + 1e-8)) for u in VA[:a.n_gen]])) for nm in ('fmri', 'img')}
print('[①] 칸별 cos(모델 생성, 정답)', R['cos_gen_gt'], flush=True)
del pipe; torch.cuda.empty_cache()

# ② step 0 손실 — 학습과 같게 fp32 가중치 + bf16 autocast
set_xf('cutlass')
fm = TM.from_pretrained(f'{CK}/slat_flow_img_dit_L_64l8p2_fp16'); fm.convert_to_fp32(); fm.use_fp16 = False; fm.dtype = torch.float32; fm = fm.to(dev).eval()
for q in fm.parameters(): q.requires_grad = False
def pack(feats_list, coords_list, conds, norm=True):
    co, fe = [], []
    for i, (f, c) in enumerate(zip(feats_list, coords_list)):
        co.append(torch.cat([torch.full((len(c), 1), i, dtype=torch.int32), torch.from_numpy(np.asarray(c).astype(np.int32))], 1)); fe.append(torch.from_numpy(np.asarray(f)).float())
    co = torch.cat(co).to(dev); fe = torch.cat(fe).to(dev); fe = (fe - MU) / SD if norm else fe
    return co, fe, torch.stack(conds).to(dev)
def loss_fn(co, x0, c, t, e, red='mean'):
    tb = t[co[:, 0].long()][:, None]; xt = (1 - tb) * x0 + (SMIN + (1 - SMIN) * tb) * e
    with torch.autocast('cuda', dtype=torch.bfloat16): pr = fm(sp.SparseTensor(feats=xt, coords=co), t * 1000, c)
    return F.mse_loss(pr.feats.float(), (1 - SMIN) * e - x0, reduction=red)
g0 = torch.Generator().manual_seed(123); VT = {u: float(torch.sigmoid(torch.randn(1, generator=g0) + 1.0)) for u in VA}
def vloss(cond_of, feats_of=None, us=VA):
    L = []
    with torch.no_grad():
        for k, u in enumerate(VA):
            if u not in us: continue
            z = ld(u); f = z['feats'] if feats_of is None else feats_of(u)
            co, x0, c = pack([f], [z['coords']], [cond_of(u)]); gk = torch.Generator(device=dev).manual_seed(1000 + k)
            e = torch.randn(x0.shape, generator=gk, device=dev); L.append(loss_fn(co, x0, c, torch.tensor([VT[u]], device=dev), e).item())
    return float(np.mean(L)), L
R['loss'] = {}
for nm, cf in (('fmri', tok), ('zero', lambda u: torch.zeros_like(tok(u))), ('img', lambda u: ic[u])):
    m, L = vloss(cf); R['loss'][nm] = m; R['loss'][nm + '_per'] = L; print(f'[②] 검증 {len(L)}개 step 0 손실 조건={nm}: {m:.5f}', flush=True)
sub = VA[:a.n_gen]
for nm, cf in (('fmri', tok), ('img', lambda u: ic[u])):
    m0, _ = vloss(cf, us=sub); mg, _ = vloss(cf, feats_of=lambda u: GEN[(nm, u)], us=sub)
    R['loss'][f'sub{len(sub)}_{nm}_gt'] = m0; R['loss'][f'sub{len(sub)}_{nm}_selfgen'] = mg
    print(f'[②] 물체 {len(sub)}개, 조건={nm}: 정답 잠재 {m0:.5f} · 모델이 스스로 만든 잠재 {mg:.5f}', flush=True)

# ③' 기울기 점검 (LoRA B 기울기, B = 0 시작이라 A 기울기 0 → B만)
class LoRALin(nn.Module):
    def __init__(s, base, r, alpha, part):
        super().__init__(); s.base = base; s.part = part; s.sc = alpha / r
        s.lora_A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(s.lora_A, a=5 ** 0.5)
        s.lora_B = nn.Parameter(torch.zeros(base.out_features // (2 if part == 'v' else 1), r))
    def forward(s, x):
        y = s.base(x); d = (F.linear(F.linear(x, s.lora_A), s.lora_B) * s.sc).to(y.dtype)
        return y + (torch.cat([torch.zeros_like(d), d], -1) if s.part == 'v' else d)
torch.manual_seed(1)
for b in fm.blocks:
    b.cross_attn.to_q = LoRALin(b.cross_attn.to_q, 64, 64.0, 'q').to(dev); b.cross_attn.to_kv = LoRALin(b.cross_attn.to_kv, 64, 64.0, 'v').to(dev)
fm.train(); TP = [q for n_, q in fm.named_parameters() if 'lora_B' in n_]
for q in TP: q.requires_grad = True
us = TL[:4]; zs = [ld(u) for u in us]; conds = [tok(u) for u in us]
gt = torch.Generator(device=dev).manual_seed(5); t = torch.sigmoid(torch.randn(4, device=dev, generator=gt) + 1.0)
co, x0, c = pack([z['feats'] for z in zs], [z['coords'] for z in zs], conds); e = torch.randn(x0.shape, generator=gt, device=dev)
def grads(fn):
    for q in TP: q.grad = None
    l = fn(); l.backward(); return l.item(), torch.cat([q.grad.flatten().float() for q in TP]).clone()
R['grad'] = {}
GR = {}
for mode in ('cutlass', 'auto'):
    set_xf(mode)
    GR[mode + '_batch'] = grads(lambda: loss_fn(co, x0, c, t, e))
    nv = [len(z['coords']) for z in zs]; off = np.cumsum([0] + nv)
    def sep():
        tot = 0
        for i in range(4):
            sl = slice(off[i], off[i + 1]); coi = co[sl].clone(); coi[:, 0] = 0
            tot = tot + loss_fn(coi, x0[sl], c[i:i + 1], t[i:i + 1], e[sl], red='sum')
        return tot / (x0.numel())
    GR[mode + '_sep'] = grads(sep)
cosf = lambda x, y: float(F.cosine_similarity(x[None], y[None])[0])
ref = GR['auto_sep']
for k_, (l, g) in GR.items():
    R['grad'][k_] = {'loss': l, 'gnorm': float(g.norm()), 'cos_vs_auto_sep': cosf(g, ref[1]), 'relnorm_vs_auto_sep': float(g.norm() / ref[1].norm())}
    print(f"[③'] {k_}: 손실 {l:.5f} · |g| {float(g.norm()):.4e} · cos(기본 커널 하나씩) {cosf(g, ref[1]):.4f} · 크기비 {float(g.norm() / ref[1].norm()):.3f}", flush=True)
# 같은 조건 두 번 (bf16 비결정성 크기)
set_xf('auto'); l2, g2 = grads(lambda: loss_fn(co, x0, c, t, e)); R['grad']['auto_batch_repeat_cos'] = cosf(g2, GR['auto_batch'][1])
print("[③'] 기본 커널 묶음 두 번 cos", R['grad']['auto_batch_repeat_cos'], flush=True)
json.dump(R, open(a.out, 'w'), indent=1); print('A03_DIAG_DONE', flush=True)
