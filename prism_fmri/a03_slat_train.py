# -*- coding: utf-8 -*-
# A03 (12-15 총괄 인계, 사용자 확인 12-14 16:43 + 12-15 10:43): 그림판(TRELLIS-image-large) 2단계 = 외형 flow(slat_flow_img_dit_L_64l8p2)에
#  fMRI 조건 토큰 LoRA — cross-attention Q · V만(v4_train.py LoRALin과 같은 식: y = base(x) + (α / r) · B(A(x)), B 0에서 시작), 나머지 얼림
#  정답 = 공식 방식 외형 잠재(4090 a03_encode.py: 150뷰 DINOv2 → slat_enc, <uid>.npz feats [N, 8] · coords [N, 3] uint8, 칸 = 공식 점유)
#  손실 · t · 조건 버림 = TRELLIS 2단계 학습(SparseFlowMatching + ImageConditioned CFG)과 같은 식: 잠재를 pipeline slat_normalization으로 정규화,
#   t ~ sigmoid(N(1, 1)), x_t = (1 − t) x0 + (σmin + (1 − σmin) t) ε, 목표 (1 − σmin) ε − x0, MSE(물체 칸 전체), 10 %는 조건 0
#  --shuffle_in_cat seed ≥ 0: 조건 = 같은 GT 범주 안 다른 물체의 토큰(섞고 한 칸 돌림 → 자기 자신 없음). 정답은 자기 잠재 그대로 → "범주 외형만" 배운 LoRA. 검증은 진짜 짝
#  저장: ft_best.pt = LoRA 합친 to_q · to_kv 가중치(키 fm.blocks.N.cross_attn.to_q · to_kv.weight, trellis_tools --slat_ft) + lora_best.pt, EMA 기준 검증 최저, best.json, train_log.csv
# 사용 (meshgen venv): python a03_slat_train.py --tok <토큰 폴더(train)> --z <잠재 폴더> --train_list … --val_list … --out <폴더> [--shuffle_in_cat 0]
import os, sys, glob, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser()
p.add_argument('--tok', required=True); p.add_argument('--z', required=True); p.add_argument('--out', required=True)
p.add_argument('--train_list', required=True); p.add_argument('--val_list', required=True)
p.add_argument('--ann', default=os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++/data/fMRI-Shape/annotations/core_train_list.txt') if os.path.exists(os.path.expanduser('~/neuro3d_work')) else '/home/oem/jhj/MinD-3D++/data/fMRI-Shape/annotations/core_train_list.txt')
p.add_argument('--trellis_repo', default='/home/oem/jhj/meshgen_tools/repo/third_party/TRELLIS')
p.add_argument('--lora_r', type=int, default=64); p.add_argument('--lora_alpha', type=float, default=64.0); p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--bs', type=int, default=4); p.add_argument('--accum', type=int, default=2); p.add_argument('--steps', type=int, default=4000)
p.add_argument('--ema', type=float, default=0.999); p.add_argument('--p_uncond', type=float, default=0.1); p.add_argument('--seed', type=int, default=1)
p.add_argument('--val_every', type=int, default=500); p.add_argument('--grad_ckpt', type=int, default=1); p.add_argument('--shuffle_in_cat', type=int, default=-1)
p.add_argument('--smoke', type=int, default=0)   # > 0이면 그 step만 돌고 끝 (메모리 · 속도 확인)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.trellis_repo)
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import xformers.ops as xops   # 5090(sm_120): xformers 기본 선택이 flash-attention(hopper) 커널을 골라 'invalid argument' → trellis_tools.py와 같이 cutlass 커널로 고정
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
if os.environ.get('A03_XF', 'cutlass') == 'cutlass': xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass   # 4090(12-15): A03_XF=auto면 xformers 기본 선택
from trellis import models as TM
import trellis.modules.sparse as sp
snaps = sorted(glob.glob(os.path.join(os.environ.get('HF_HOME', ''), 'hub', 'models--microsoft--TRELLIS-image-large', 'snapshots', '*', 'pipeline.json')))
ROOT = os.path.dirname(snaps[-1]); CK = os.path.join(ROOT, 'ckpts'); dev = 'cuda'; SMIN = 1e-5
NORM = json.load(open(os.path.join(ROOT, 'pipeline.json')))['args']['slat_normalization']
MU = torch.tensor(NORM['mean'])[None].to(dev); SD = torch.tensor(NORM['std'])[None].to(dev)
kst = lambda t: time.strftime('%m-%d %H:%M', time.localtime(t))

class LoRALin(nn.Module):   # v4_train.py와 같음
    def __init__(s, base, r, alpha, part):
        super().__init__(); s.base = base; s.part = part; s.sc = alpha / r
        s.lora_A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(s.lora_A, a=5 ** 0.5)
        s.lora_B = nn.Parameter(torch.zeros(base.out_features // (2 if part == 'v' else 1), r))
    def forward(s, x):
        y = s.base(x); d = (F.linear(F.linear(x, s.lora_A), s.lora_B) * s.sc).to(y.dtype)
        return y + (torch.cat([torch.zeros_like(d), d], -1) if s.part == 'v' else d)
    def merged(s):
        w = s.base.weight.detach().float().clone(); d = (s.sc * (s.lora_B.detach().float() @ s.lora_A.detach().float())).to(w.device)
        if s.part == 'v': w[w.shape[0] // 2:] += d
        else: w += d
        return w

torch.manual_seed(a.seed); np.random.seed(a.seed)
fm = TM.from_pretrained(f'{CK}/slat_flow_img_dit_L_64l8p2_fp16'); fm.convert_to_fp32(); fm.use_fp16 = False; fm.dtype = torch.float32
for q in fm.parameters(): q.requires_grad = False
for b in fm.blocks:
    b.cross_attn.to_q = LoRALin(b.cross_attn.to_q, a.lora_r, a.lora_alpha, 'q'); b.cross_attn.to_kv = LoRALin(b.cross_attn.to_kv, a.lora_r, a.lora_alpha, 'v')
fm = fm.to(dev).train()
if a.grad_ckpt:
    import torch.utils.checkpoint as _ck
    for b in fm.blocks:
        _f = b.forward; b.forward = (lambda f: (lambda *x, **k: _ck.checkpoint(f, *x, use_reentrant=False, **k)))(_f)
TP = [(n_, q) for n_, q in fm.named_parameters() if 'lora_' in n_]
for _, q in TP: q.requires_grad = True
opt = torch.optim.AdamW([q for _, q in TP], lr=a.lr, weight_decay=0.0)
EMA = {n_: q.detach().clone().float() for n_, q in TP}
def swap_ema():
    for n_, q in TP: tmp = q.detach().clone(); q.data.copy_(EMA[n_]); EMA[n_] = tmp.float()

TL = [l.strip() for l in open(a.train_list) if l.strip()]; VL = [l.strip() for l in open(a.val_list) if l.strip()]
ok = lambda u: os.path.exists(f'{a.z}/{u}.npz') and os.path.exists(f'{a.tok}/tokens/{u}.npy')
TR = [u for u in TL if ok(u)]; VA = [u for u in VL if ok(u)]
print(f'[lists] 학습 {len(TR)} / 목록 {len(TL)} · 검증 {len(VA)} / 목록 {len(VL)} (정답 · 토큰 둘 다 있는 것)', flush=True)
CM = {}
if a.shuffle_in_cat >= 0:
    cat = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}
    rg = np.random.default_rng(a.shuffle_in_cat); byc = {}
    for u in TR: byc.setdefault(cat[u], []).append(u)
    for c_, us in byc.items():
        if len(us) < 2: continue
        q = [us[i] for i in rg.permutation(len(us))]; CM.update({q[i]: q[(i + 1) % len(q)] for i in range(len(q))})
    assert all(k != v and cat[k] == cat[v] for k, v in CM.items())
    json.dump(CM, open(f'{a.out}/shuffle_map.json', 'w')); print(f'[shuffle] 범주 안 조건 섞기 seed {a.shuffle_in_cat} · 물체 {len(CM)} · 범주 {len(byc)} (학습만, 검증은 진짜 짝)', flush=True)
ZC = {}
def lat(u):
    if u not in ZC:
        z = np.load(f'{a.z}/{u}.npz'); ZC[u] = (torch.from_numpy(z['coords'].astype(np.int32)), torch.from_numpy(z['feats']).float())
    return ZC[u]
tok = lambda u: torch.from_numpy(np.load(f'{a.tok}/tokens/{u}.npy').astype(np.float32))
def batch(us, cond_us):
    co, fe = [], []
    for i, u in enumerate(us):
        c, f = lat(u); co.append(torch.cat([torch.full((len(c), 1), i, dtype=torch.int32), c], 1)); fe.append(f)
    co = torch.cat(co).to(dev); fe = (torch.cat(fe).to(dev) - MU) / SD
    return co, fe, torch.stack([tok(u) for u in cond_us]).to(dev)
def step_loss(co, x0, c, t, e):
    tb = t[co[:, 0].long()][:, None]; xt = (1 - tb) * x0 + (SMIN + (1 - SMIN) * tb) * e
    with torch.autocast('cuda', dtype=torch.bfloat16): pr = fm(sp.SparseTensor(feats=xt, coords=co), t * 1000, c)
    return F.mse_loss(pr.feats.float(), (1 - SMIN) * e - x0)
g0 = torch.Generator().manual_seed(123); VT = {u: float(torch.sigmoid(torch.randn(1, generator=g0) + 1.0)) for u in VA}
def val_loss():   # 검증 물체 전부 · 물체마다 고정 t · 고정 노이즈(seed = 순번) · 조건 버림 없음
    fm.eval(); L = []
    with torch.no_grad():
        for k, u in enumerate(VA):
            co, x0, c = batch([u], [u]); gk = torch.Generator(device=dev).manual_seed(1000 + k)
            e = torch.randn(x0.shape, generator=gk, device=dev); L.append(step_loss(co, x0, c, torch.tensor([VT[u]], device=dev), e).item())
    fm.train(); return float(np.mean(L))
def save(tag):
    sd = {}
    for i, b in enumerate(fm.blocks):
        for nm in ('to_q', 'to_kv'): sd[f'fm.blocks.{i}.cross_attn.{nm}.weight'] = getattr(b.cross_attn, nm).merged().cpu()
    torch.save(sd, f'{a.out}/ft_{tag}.pt'); torch.save({n_: q.detach().cpu() for n_, q in TP}, f'{a.out}/lora_{tag}.pt')
print('[xformers]', os.environ.get('A03_XF', 'cutlass'), flush=True); print(f'[train] LoRA r {a.lora_r} α {a.lora_alpha} · 학습 파라미터 {sum(q.numel() for _, q in TP) / 1e6:.1f}M · bs {a.bs} × 누적 {a.accum} · step {a.steps} · lr {a.lr} · EMA {a.ema} · 조건 버림 {a.p_uncond} · 범주 섞기 {a.shuffle_in_cat}', flush=True)
log = open(f'{a.out}/train_log.csv', 'w'); log.write('step,loss,sec_per_step,val_online,val_ema,max_mem_gb\n')
v0 = val_loss() if not a.smoke else float('nan'); print(f'[val] step 0 {v0:.4f}', flush=True); log.write(f'0,,,{v0:.5f},{v0:.5f},\n'); BEST = {'step': 0, 'val': v0 if np.isfinite(v0) else 9e9}
perm, pi, t0, run = np.random.permutation(len(TR)), 0, time.time(), []
NS = a.smoke or a.steps
for step in range(1, NS + 1):
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        if pi + a.bs > len(perm): perm, pi = np.random.permutation(len(TR)), 0
        us = [TR[k] for k in perm[pi:pi + a.bs]]; pi += a.bs
        co, x0, c = batch(us, [CM.get(u, u) for u in us])
        drop = torch.rand(len(us), device=dev) < a.p_uncond; c[drop] = 0
        t = torch.sigmoid(torch.randn(len(us), device=dev) + 1.0); e = torch.randn_like(x0)
        loss = step_loss(co, x0, c, t, e); (loss / a.accum).backward(); run.append(loss.item())
    torch.nn.utils.clip_grad_norm_([q for _, q in TP], 1.0); opt.step()
    with torch.no_grad():
        for n_, q in TP: EMA[n_].mul_(a.ema).add_(q.detach().float(), alpha=1 - a.ema)
    if step % 50 == 0 or step == NS:
        sp_ = (time.time() - t0) / step; mm = torch.cuda.max_memory_allocated() / 2 ** 30; isv = (step % a.val_every == 0 or step == NS) and not a.smoke
        vo = val_loss() if isv else float('nan'); ve = float('nan')
        if isv: swap_ema(); ve = val_loss(); swap_ema()
        log.write(f'{step},{np.mean(run):.5f},{sp_:.3f},{vo:.5f},{ve:.5f},{mm:.1f}\n'); log.flush()
        print(f'[train] step {step}/{NS} loss {np.mean(run):.4f} val {vo:.4f} val_ema {ve:.4f} {sp_:.2f}s/step 메모리 {mm:.1f} GB 끝 {kst(time.time() + sp_ * (NS - step))} KST', flush=True); run = []
        if isv and ve < BEST['val']:
            swap_ema(); save('best'); swap_ema(); BEST = {'step': step, 'val': ve}; json.dump(BEST, open(f'{a.out}/best.json', 'w')); print(f'최저 검증 갱신 step {step} {ve:.5f} → ft_best', flush=True)
if not a.smoke: swap_ema(); save(str(NS)); swap_ema()
print('A03_TRAIN_DONE', json.dumps(BEST), flush=True)
