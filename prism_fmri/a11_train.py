# -*- coding: utf-8 -*-
# A11 (총괄 인계 12-16, 사용자 확인 14:35 "외형 LoRA … 텍스트판 + LoRA로. 5090에서"): 텍스트판 2단계 범주 LoRA — 학습 데이터 색 분포 배우기, fMRI 없음
#  모델 = TRELLIS-text-base slat_flow_txt_dit_B_64l8p2 (얼림) + cross-attention Q · V LoRA (A03 a03_slat_train.py와 같은 LoRALin, r 64 · α 64, B 0에서 시작)
#  조건 = 문장 "a {GT category}"(Base prompt_text와 같은 범주 이름 13개)의 CLIP 임베딩만. 문장 10 % → 빈 문장(null_cond). fMRI 없음
#  손실 · t · 정규화 · 검증 고정값 = a03_slat_train.py · A05 a05_train.py와 같음 (텍스트판 slat_normalization = 그림판과 같은 값, 시작할 때 assert)
#  검증 = 범주 문장(val_txt) + 빈 문장(val_null) 둘 다 기록 (범주 문장이 손실을 낮추기 시작하는지)
#  --check 1: step 0 확인만 — LoRA(B 0) 붙인 출력 대 원래 출력 최대 차, B를 흔들면 출력이 바뀌는지, 검증 손실(문장 · 빈 문장)
#  저장: ft_best.pt = LoRA 합친 to_q · to_kv 가중치 (키 blocks.N.cross_attn.to_q · to_kv.weight, trellis_tools.py --txt_ft) + lora_best.pt, EMA 기준 검증(범주 문장) 최저, best.json, train_log.csv
#  학습 전후 얼린 가중치 해시 비교
# 사용 (meshgen venv): python a11_train.py --z <잠재 폴더> --train_list … --val_list … --trellis_repo … --out <폴더> --lr 1e-5 [--steps 500]
import os, sys, glob, json, time, hashlib, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser()
p.add_argument('--z', required=True); p.add_argument('--out', required=True)
p.add_argument('--train_list', required=True); p.add_argument('--val_list', required=True)
p.add_argument('--ann', default='/home/oem/jhj/MinD-3D++/data/fMRI-Shape/annotations/core_train_list.txt')
p.add_argument('--trellis_repo', required=True)
p.add_argument('--lora_r', type=int, default=64); p.add_argument('--lora_alpha', type=float, default=64.0); p.add_argument('--lr', type=float, default=1e-5)
p.add_argument('--bs', type=int, default=4); p.add_argument('--accum', type=int, default=2); p.add_argument('--steps', type=int, default=4000)
p.add_argument('--ema', type=float, default=0.999); p.add_argument('--p_drop_txt', type=float, default=0.1); p.add_argument('--seed', type=int, default=1)
p.add_argument('--val_every', type=int, default=500); p.add_argument('--grad_ckpt', type=int, default=1); p.add_argument('--check', type=int, default=0)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.trellis_repo)
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import xformers.ops as xops   # 5090(sm_120): a03_slat_train.py와 같이 cutlass 커널로 고정
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
if os.environ.get('A03_XF', 'cutlass') == 'cutlass': xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
from trellis import models as TM
import trellis.modules.sparse as sp
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub')
TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
IROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-image-large/snapshots/*/pipeline.json'))[-1])
dev = 'cuda'; SMIN = 1e-5
NORM = json.load(open(f'{TROOT}/pipeline.json'))['args']['slat_normalization']; NI = json.load(open(f'{IROOT}/pipeline.json'))['args']['slat_normalization']
assert np.allclose(NORM['mean'], NI['mean']) and np.allclose(NORM['std'], NI['std']), '텍스트판 · 그림판 SLat 정규화가 다름 → 정답 잠재 바꿔야 함'
MU = torch.tensor(NORM['mean'])[None].to(dev); SD = torch.tensor(NORM['std'])[None].to(dev)
kst = lambda t: time.strftime('%m-%d %H:%M', time.localtime(t))
NAME = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
        '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}   # Base prompt_text 값 13개와 같음 (A05와 같음)
cat = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}

from trellis.pipelines import TrellisTextTo3DPipeline
_tp = TrellisTextTo3DPipeline.from_pretrained(TROOT); _tp.text_cond_model['model'].cuda()
with torch.no_grad():
    TXT = {s: _tp.encode_text([NAME[s]])[0].float().cpu() for s in NAME}; NULL = _tp.text_cond_model['null_cond'][0].float().cpu()
del _tp; torch.cuda.empty_cache()


class LoRALin(nn.Module):   # a03_slat_train.py · v4_train.py와 같음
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
fm = TM.from_pretrained(f'{TROOT}/ckpts/slat_flow_txt_dit_B_64l8p2_fp16'); fm.convert_to_fp32(); fm.use_fp16 = False; fm.dtype = torch.float32
for q in fm.parameters(): q.requires_grad = False
fm = fm.to(dev)


def frozen_sig():   # LoRA 말고 원래 가중치 (to_q · to_kv의 base 포함)
    h = hashlib.md5(); s_ = 0.0
    for n_, q in fm.named_parameters():
        if 'lora_' in n_: continue
        h.update(q.detach().float().cpu().numpy().tobytes()); s_ += float(q.detach().abs().sum())
    return h.hexdigest()[:12], s_


SIG0 = frozen_sig()
for b in fm.blocks:
    b.cross_attn.to_q = LoRALin(b.cross_attn.to_q, a.lora_r, a.lora_alpha, 'q').to(dev); b.cross_attn.to_kv = LoRALin(b.cross_attn.to_kv, a.lora_r, a.lora_alpha, 'v').to(dev)
assert frozen_sig() == SIG0
fm.train()
if a.grad_ckpt and not a.check:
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
ok = lambda u: os.path.exists(f'{a.z}/{u}.npz') and u in cat
TR = [u for u in TL if ok(u)]; VA = [u for u in VL if ok(u)]
print(f'[lists] 학습 {len(TR)} / 목록 {len(TL)} · 검증 {len(VA)} / 목록 {len(VL)} · 범주 {len({cat[u] for u in TR})}', flush=True)
ZC = {}
def lat(u):
    if u not in ZC:
        z = np.load(f'{a.z}/{u}.npz'); ZC[u] = (torch.from_numpy(z['coords'].astype(np.int32)), torch.from_numpy(z['feats']).float())
    return ZC[u]
def batch(us):
    co, fe = [], []
    for i, u in enumerate(us):
        c, f = lat(u); co.append(torch.cat([torch.full((len(c), 1), i, dtype=torch.int32), c], 1)); fe.append(f)
    co = torch.cat(co).to(dev); fe = (torch.cat(fe).to(dev) - MU) / SD
    return co, fe, torch.stack([TXT[cat[u]] for u in us]).to(dev)
def fwd(co, xt, t, ct):
    with torch.autocast('cuda', dtype=torch.bfloat16): return fm(sp.SparseTensor(feats=xt, coords=co), t * 1000, ct)
def step_loss(co, x0, ct, t, e):
    tb = t[co[:, 0].long()][:, None]; xt = (1 - tb) * x0 + (SMIN + (1 - SMIN) * tb) * e
    return F.mse_loss(fwd(co, xt, t, ct).feats.float(), (1 - SMIN) * e - x0)
g0 = torch.Generator().manual_seed(123); VT = {u: float(torch.sigmoid(torch.randn(1, generator=g0) + 1.0)) for u in VA}
def val_loss(txt='gt'):   # 검증 물체 전부 · 물체마다 고정 t · 고정 노이즈 (a03_slat_train.py · A05와 같은 순서 · 시드)
    fm.eval(); L = []
    with torch.no_grad():
        for k, u in enumerate(VA):
            co, x0, ct = batch([u])
            if txt == 'null': ct = NULL[None].to(dev)
            gk = torch.Generator(device=dev).manual_seed(1000 + k)
            e = torch.randn(x0.shape, generator=gk, device=dev); L.append(step_loss(co, x0, ct, torch.tensor([VT[u]], device=dev), e).item())
    fm.train(); return float(np.mean(L))

if a.check:
    fm.eval(); R = {}
    with torch.no_grad():
        u = VA[0]; co, x0, ct = batch([u]); e = torch.randn_like(x0); t = torch.tensor([0.6], device=dev); tb = t[co[:, 0].long()][:, None]; xt = (1 - tb) * x0 + (SMIN + (1 - SMIN) * tb) * e
        y1 = fwd(co, xt, t, ct).feats.float()
        _keep = {}
        for b in fm.blocks:   # LoRA 빼고 원래 층으로 같은 입력
            _keep[id(b)] = (b.cross_attn.to_q, b.cross_attn.to_kv); b.cross_attn.to_q = b.cross_attn.to_q.base; b.cross_attn.to_kv = b.cross_attn.to_kv.base
        y0 = fwd(co, xt, t, ct).feats.float()
        for b in fm.blocks: b.cross_attn.to_q, b.cross_attn.to_kv = _keep[id(b)]
        R['maxdiff_lora0_vs_base'] = float((y1 - y0).abs().max()); R['out_absmean'] = float(y0.abs().mean())
        for n_, q in TP:
            if 'lora_B' in n_: nn.init.normal_(q, std=1e-3)
        y2 = fwd(co, xt, t, ct).feats.float(); R['maxdiff_lora_rand_vs_base'] = float((y2 - y0).abs().max())
        for n_, q in TP:
            if 'lora_B' in n_: nn.init.zeros_(q)
    R['val_txt'] = val_loss('gt'); R['val_null'] = val_loss('null'); R['frozen_sig'] = SIG0[0]
    print('[check]', json.dumps(R), flush=True); json.dump(R, open(f'{a.out}/check.json', 'w'), indent=1); sys.exit(0)

def save(tag):
    sd = {}
    for i, b in enumerate(fm.blocks):
        for nm in ('to_q', 'to_kv'): sd[f'blocks.{i}.cross_attn.{nm}.weight'] = getattr(b.cross_attn, nm).merged().cpu()
    torch.save(sd, f'{a.out}/ft_{tag}.pt'); torch.save({**{n_: q.detach().cpu() for n_, q in TP}, 'args': vars(a)}, f'{a.out}/lora_{tag}.pt')
print(f'[state] 얼린 가중치 해시 {SIG0[0]} · 절댓값 합 {SIG0[1]:.4f} · LoRA 파라미터 {sum(q.numel() for _, q in TP) / 1e6:.2f}M · 옵티마이저 원소 {sum(q.numel() for g in opt.param_groups for q in g["params"])}', flush=True)
print(f'[train] LoRA r {a.lora_r} α {a.lora_alpha} · bs {a.bs} × 누적 {a.accum} · step {a.steps} · lr {a.lr} · EMA {a.ema} · 문장 버림 {a.p_drop_txt}', flush=True)
log = open(f'{a.out}/train_log.csv', 'w'); log.write('step,loss,sec_per_step,val_online,val_ema,val_ema_null,max_mem_gb\n')
v0 = val_loss(); n0 = val_loss('null'); print(f'[val] step 0 범주 문장 {v0:.5f} · 빈 문장 {n0:.5f}', flush=True); log.write(f'0,,,{v0:.5f},{v0:.5f},{n0:.5f},\n'); BEST = {'step': 0, 'val': v0}
perm, pi, t0, run = np.random.permutation(len(TR)), 0, time.time(), []
for step in range(1, a.steps + 1):
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        if pi + a.bs > len(perm): perm, pi = np.random.permutation(len(TR)), 0
        us = [TR[k] for k in perm[pi:pi + a.bs]]; pi += a.bs
        co, x0, ct = batch(us)
        dt_ = torch.rand(len(us), device=dev) < a.p_drop_txt; ct[dt_] = NULL.to(dev)
        t = torch.sigmoid(torch.randn(len(us), device=dev) + 1.0); e = torch.randn_like(x0)
        loss = step_loss(co, x0, ct, t, e); (loss / a.accum).backward(); run.append(loss.item())
    torch.nn.utils.clip_grad_norm_([q for _, q in TP], 1.0); opt.step()
    with torch.no_grad():
        for n_, q in TP: EMA[n_].mul_(a.ema).add_(q.detach().float(), alpha=1 - a.ema)
    if step % 50 == 0 or step == a.steps:
        sp_ = (time.time() - t0) / step; mm = torch.cuda.max_memory_allocated() / 2 ** 30; isv = step % a.val_every == 0 or step == a.steps
        vo = val_loss() if isv else float('nan'); ve = vn = float('nan')
        if isv: swap_ema(); ve = val_loss(); vn = val_loss('null'); swap_ema()
        log.write(f'{step},{np.mean(run):.5f},{sp_:.3f},{vo:.5f},{ve:.5f},{vn:.5f},{mm:.1f}\n'); log.flush()
        print(f'[train] step {step}/{a.steps} loss {np.mean(run):.4f} val {vo:.4f} val_ema {ve:.4f} 빈문장 {vn:.4f} {sp_:.2f}s/step 메모리 {mm:.1f} GB 끝 {kst(time.time() + sp_ * (a.steps - step))} (서버 시각)', flush=True); run = []
        if isv and ve < BEST['val']:
            swap_ema(); save('best'); swap_ema(); BEST = {'step': step, 'val': ve, 'val_null': vn}; json.dump(BEST, open(f'{a.out}/best.json', 'w')); print(f'최저 검증 갱신 step {step} {ve:.5f}', flush=True)
swap_ema(); save(str(a.steps)); swap_ema()
SIG1 = frozen_sig(); print(f'[state] 학습 뒤 얼린 가중치 해시 {SIG1[0]} · 절댓값 합 {SIG1[1]:.4f} · 같음 {SIG0 == SIG1}', flush=True)
print('A11_TRAIN_DONE', json.dumps(BEST), flush=True)
