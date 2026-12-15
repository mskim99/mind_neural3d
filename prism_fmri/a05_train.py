# -*- coding: utf-8 -*-
# A05 (총괄 인계 12-15, 사용자 확인 15:04): 텍스트판 2단계 외형 어댑터 학습 — a03_slat_train.py(A03 그림판 LoRA)에서 모델 · 조건 · 학습 층만 바꿈
#  모델 = TRELLIS-text-base slat_flow_txt_dit_B_64l8p2 (얼림) + a05_adapter.IPAdapter (fMRI 토큰 분리 cross-attention, 출력 0 초기화)
#  조건 = 문장 "a {GT category}"(Base prompt_text와 같은 범주 이름) CLIP 임베딩 + fMRI 토큰. 문장 조향은 끔
#  조건 버림: 문장 10 % → 빈 문장(null_cond, TRELLIS 텍스트판 학습과 같음), fMRI 10 % → 0 토큰 (따로 뽑음)
#  손실 · t · 정규화 = a03_slat_train.py와 같음 (텍스트판 slat_normalization = 그림판과 같은 값, 시작할 때 assert)
#  --shuffle_in_cat seed ≥ 0: fMRI 토큰만 같은 GT 범주 다른 물체 것으로 (문장은 같은 범주라 그대로). 검증은 진짜 짝
#  --check 1: step 0 확인만 — 어댑터 붙인 출력 대 Base 출력 최대 차, 검증 손실(문장만 · 빈 문장 · 문장 + 어댑터 0)
#  저장: adapter_best.pt (EMA 기준 검증 최저) · adapter_<step>.pt · best.json · train_log.csv
import os, sys, glob, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser()
p.add_argument('--tok', required=True); p.add_argument('--z', required=True); p.add_argument('--out', required=True)
p.add_argument('--train_list', required=True); p.add_argument('--val_list', required=True)
p.add_argument('--ann', default=os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++/data/fMRI-Shape/annotations/core_train_list.txt'))
p.add_argument('--trellis_repo', required=True)
p.add_argument('--lr', type=float, default=1e-4); p.add_argument('--bs', type=int, default=4); p.add_argument('--accum', type=int, default=2); p.add_argument('--steps', type=int, default=4000)
p.add_argument('--ema', type=float, default=0.999); p.add_argument('--p_drop_txt', type=float, default=0.1); p.add_argument('--p_drop_tok', type=float, default=0.1); p.add_argument('--seed', type=int, default=1)
p.add_argument('--val_every', type=int, default=500); p.add_argument('--grad_ckpt', type=int, default=1); p.add_argument('--shuffle_in_cat', type=int, default=-1)
p.add_argument('--check', type=int, default=0)
p.add_argument('--overfit', type=int, default=0)   # > 0: 학습 물체 앞 N개만, 물체마다 고정 t · 노이즈, 조건 버림 0 → 검증 = 같은 물체 · 같은 t · 노이즈 (과적합 시험, 총괄 15:24)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
from trellis import models as TM
import trellis.modules.sparse as sp
from a05_adapter import IPAdapter
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub')
TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
IROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-image-large/snapshots/*/pipeline.json'))[-1])
dev = 'cuda'; SMIN = 1e-5
NORM = json.load(open(f'{TROOT}/pipeline.json'))['args']['slat_normalization']; NI = json.load(open(f'{IROOT}/pipeline.json'))['args']['slat_normalization']
assert np.allclose(NORM['mean'], NI['mean']) and np.allclose(NORM['std'], NI['std']), '텍스트판 · 그림판 SLat 정규화가 다름 → 정답 잠재 바꿔야 함'
MU = torch.tensor(NORM['mean'])[None].to(dev); SD = torch.tensor(NORM['std'])[None].to(dev)
kst = lambda t: time.strftime('%m-%d %H:%M', time.localtime(t))
NAME = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
        '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}   # Base prompt_text 값 13개와 같음
cat = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}

# 문장 임베딩 (CLIP, 텍스트판 파이프라인과 같은 encode_text) → 13 + 빈 문장, 그 뒤 파이프라인은 버림
from trellis.pipelines import TrellisTextTo3DPipeline
_tp = TrellisTextTo3DPipeline.from_pretrained(TROOT); _tp.text_cond_model['model'].cuda()
with torch.no_grad():
    TXT = {s: _tp.encode_text([NAME[s]])[0].float().cpu() for s in NAME}; NULL = _tp.text_cond_model['null_cond'][0].float().cpu()
del _tp; torch.cuda.empty_cache()

torch.manual_seed(a.seed); np.random.seed(a.seed)
fm = TM.from_pretrained(f'{TROOT}/ckpts/slat_flow_txt_dit_B_64l8p2_fp16'); fm.convert_to_fp32(); fm.use_fp16 = False; fm.dtype = torch.float32
for q in fm.parameters(): q.requires_grad = False
fm = fm.to(dev)
AD = IPAdapter(fm).to(dev).attach()
if a.grad_ckpt and not a.check:
    import torch.utils.checkpoint as _ck
    for b in fm.blocks:
        _f = b.forward; b.forward = (lambda f: (lambda *x, **k: _ck.checkpoint(f, *x, use_reentrant=False, **k)))(_f)
TP = [(n_, q) for n_, q in AD.named_parameters()]
for _, q in TP: q.requires_grad = True
opt = torch.optim.AdamW([q for _, q in TP], lr=a.lr, weight_decay=0.0)
EMA = {n_: q.detach().clone().float() for n_, q in TP}
def swap_ema():
    for n_, q in TP: tmp = q.detach().clone(); q.data.copy_(EMA[n_]); EMA[n_] = tmp.float()

TL = [l.strip() for l in open(a.train_list) if l.strip()]; VL = [l.strip() for l in open(a.val_list) if l.strip()]
ok = lambda u: os.path.exists(f'{a.z}/{u}.npz') and os.path.exists(f'{a.tok}/tokens/{u}.npy')
TR = [u for u in TL if ok(u)]; VA = [u for u in VL if ok(u)]
if a.overfit: TR = TR[:a.overfit]; VA = list(TR); a.p_drop_txt = a.p_drop_tok = 0.0; a.bs = min(a.bs, len(TR))
print(f'[lists] 학습 {len(TR)} / 목록 {len(TL)} · 검증 {len(VA)} / 목록 {len(VL)}', flush=True)
CM = {}
if a.shuffle_in_cat >= 0:
    rg = np.random.default_rng(a.shuffle_in_cat); byc = {}
    for u in TR: byc.setdefault(cat[u], []).append(u)
    for c_, us in byc.items():
        if len(us) < 2: continue
        q = [us[i] for i in rg.permutation(len(us))]; CM.update({q[i]: q[(i + 1) % len(q)] for i in range(len(q))})
    assert all(k != v and cat[k] == cat[v] for k, v in CM.items())
    json.dump(CM, open(f'{a.out}/shuffle_map.json', 'w')); print(f'[shuffle] 범주 안 fMRI 토큰 섞기 seed {a.shuffle_in_cat} · 물체 {len(CM)} · 범주 {len(byc)}', flush=True)
ZC = {}
def lat(u):
    if u not in ZC:
        z = np.load(f'{a.z}/{u}.npz'); ZC[u] = (torch.from_numpy(z['coords'].astype(np.int32)), torch.from_numpy(z['feats']).float())
    return ZC[u]
tok = lambda u: torch.from_numpy(np.load(f'{a.tok}/tokens/{u}.npy').astype(np.float32))
def batch(us, tok_us):
    co, fe = [], []
    for i, u in enumerate(us):
        c, f = lat(u); co.append(torch.cat([torch.full((len(c), 1), i, dtype=torch.int32), c], 1)); fe.append(f)
    co = torch.cat(co).to(dev); fe = (torch.cat(fe).to(dev) - MU) / SD
    return co, fe, torch.stack([TXT[cat[u]] for u in us]).to(dev), torch.stack([tok(u) for u in tok_us]).to(dev)
def fwd(co, xt, t, ct, ck):
    AD.set_ctx(ck)
    with torch.autocast('cuda', dtype=torch.bfloat16): return fm(sp.SparseTensor(feats=xt, coords=co), t * 1000, ct)
def step_loss(co, x0, ct, ck, t, e):
    tb = t[co[:, 0].long()][:, None]; xt = (1 - tb) * x0 + (SMIN + (1 - SMIN) * tb) * e
    return F.mse_loss(fwd(co, xt, t, ct, ck).feats.float(), (1 - SMIN) * e - x0)
g0 = torch.Generator().manual_seed(123); VT = {u: float(torch.sigmoid(torch.randn(1, generator=g0) + 1.0)) for u in VA}
def val_loss(txt='gt', use_tok=True):   # 검증 물체 전부 · 물체마다 고정 t · 고정 노이즈 (a03_slat_train.py와 같은 순서 · 시드)
    fm.eval(); L = []
    with torch.no_grad():
        for k, u in enumerate(VA):
            co, x0, ct, ck = batch([u], [u])
            if txt == 'null': ct = NULL[None].to(dev)
            gk = torch.Generator(device=dev).manual_seed(1000 + k)
            e = torch.randn(x0.shape, generator=gk, device=dev); L.append(step_loss(co, x0, ct, ck if use_tok else None, torch.tensor([VT[u]], device=dev), e).item())
    fm.train(); return float(np.mean(L))

if a.check:
    fm.eval(); R = {}
    with torch.no_grad():
        u = VA[0]; co, x0, ct, ck = batch([u], [u]); e = torch.randn_like(x0); t = torch.tensor([0.6], device=dev); tb = t[co[:, 0].long()][:, None]; xt = (1 - tb) * x0 + (SMIN + (1 - SMIN) * tb) * e
        y0 = fwd(co, xt, t, ct, None).feats.float(); y1 = fwd(co, xt, t, ct, ck).feats.float()
        R['maxdiff_adapter0_vs_base'] = float((y1 - y0).abs().max()); R['out_absmean'] = float(y0.abs().mean())
        for m_ in AD.ip_out: nn.init.normal_(m_.weight, std=1e-3)   # 경로가 실제로 붙었는지 (0이 아니면 출력이 바뀌어야 함)
        y2 = fwd(co, xt, t, ct, ck).feats.float(); R['maxdiff_adapter_rand_vs_base'] = float((y2 - y0).abs().max())
        for m_ in AD.ip_out: nn.init.zeros_(m_.weight)
    R['val_txt'] = val_loss('gt', False); R['val_txt_adapter0'] = val_loss('gt', True); R['val_null'] = val_loss('null', False)
    print('[check]', json.dumps(R), flush=True); json.dump(R, open(f'{a.out}/check.json', 'w'), indent=1); sys.exit(0)

import hashlib
def frozen_sig():
    h = hashlib.md5(); s_ = 0.0
    for n_, q in fm.named_parameters():
        if n_.startswith('_adp') or any(q is r for _, r in TP): continue
        h.update(q.detach().float().cpu().numpy().tobytes()); s_ += float(q.detach().abs().sum())
    return h.hexdigest()[:12], s_
SIG0 = frozen_sig()
_n_fm_trainable = sum(q.requires_grad for q in fm.parameters()); _opt_n = sum(q.numel() for g in opt.param_groups for q in g['params'])
_drop = [m.__class__.__name__ for m in fm.modules() if isinstance(m, (nn.Dropout,)) and m.p > 0]
print(f'[state] 얼린 가중치 해시 {SIG0[0]} · 절댓값 합 {SIG0[1]:.4f} · 원래 모델 requires_grad 켜진 텐서 {_n_fm_trainable} · 옵티마이저 원소 {_opt_n} (어댑터 {sum(q.numel() for _, q in TP)}) · 드롭아웃 p>0 {len(_drop)} · autocast bf16 · grad scaler 없음 · t ~ sigmoid(N(1,1)) · ε ~ N(0,1) (TRELLIS SparseFlowMatching 기본 logitNormal(1,1)과 같음)', flush=True)
def save(tag): torch.save({**AD.state(), 'args': vars(a)}, f'{a.out}/adapter_{tag}.pt')
print(f'[train] 어댑터 학습 파라미터 {sum(q.numel() for _, q in TP) / 1e6:.1f}M · bs {a.bs} × 누적 {a.accum} · step {a.steps} · lr {a.lr} · EMA {a.ema} · 버림 문장 {a.p_drop_txt} fMRI {a.p_drop_tok} · 범주 섞기 {a.shuffle_in_cat}', flush=True)
log = open(f'{a.out}/train_log.csv', 'w'); log.write('step,loss,sec_per_step,val_online,val_ema,max_mem_gb\n')
v0 = val_loss(); print(f'[val] step 0 {v0:.5f}', flush=True); log.write(f'0,,,{v0:.5f},{v0:.5f},\n'); BEST = {'step': 0, 'val': v0}
perm, pi, t0, run = np.random.permutation(len(TR)), 0, time.time(), []
for step in range(1, a.steps + 1):
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        if pi + a.bs > len(perm): perm, pi = np.random.permutation(len(TR)), 0
        us = [TR[k] for k in perm[pi:pi + a.bs]]; pi += a.bs
        co, x0, ct, ck = batch(us, [CM.get(u, u) for u in us])
        dt_ = torch.rand(len(us), device=dev) < a.p_drop_txt; ct[dt_] = NULL.to(dev)
        dk_ = torch.rand(len(us), device=dev) < a.p_drop_tok; ck[dk_] = 0
        if a.overfit:   # 검증과 같은 물체별 고정 t · 노이즈 (val_loss와 같은 시드)
            t = torch.tensor([VT[u] for u in us], device=dev)
            e = torch.cat([torch.randn(len(lat(u)[0]), x0.shape[1], generator=torch.Generator(device=dev).manual_seed(1000 + VA.index(u)), device=dev) for u in us])
        else:
            t = torch.sigmoid(torch.randn(len(us), device=dev) + 1.0); e = torch.randn_like(x0)
        loss = step_loss(co, x0, ct, ck, t, e); (loss / a.accum).backward(); run.append(loss.item())
    torch.nn.utils.clip_grad_norm_([q for _, q in TP], 1.0); opt.step()
    with torch.no_grad():
        for n_, q in TP: EMA[n_].mul_(a.ema).add_(q.detach().float(), alpha=1 - a.ema)
    if step % 50 == 0 or step == a.steps:
        sp_ = (time.time() - t0) / step; mm = torch.cuda.max_memory_allocated() / 2 ** 30; isv = step % a.val_every == 0 or step == a.steps
        vo = val_loss() if isv else float('nan'); ve = float('nan')
        if isv: swap_ema(); ve = val_loss(); swap_ema()
        log.write(f'{step},{np.mean(run):.5f},{sp_:.3f},{vo:.5f},{ve:.5f},{mm:.1f}\n'); log.flush()
        print(f'[train] step {step}/{a.steps} loss {np.mean(run):.4f} val {vo:.4f} val_ema {ve:.4f} {sp_:.2f}s/step 메모리 {mm:.1f} GB 끝 {kst(time.time() + sp_ * (a.steps - step))} (서버 시각)', flush=True); run = []
        if isv and ve < BEST['val']:
            swap_ema(); save('best'); swap_ema(); BEST = {'step': step, 'val': ve}; json.dump(BEST, open(f'{a.out}/best.json', 'w')); print(f'최저 검증 갱신 step {step} {ve:.5f}', flush=True)
swap_ema(); save(str(a.steps)); swap_ema()
SIG1 = frozen_sig(); print(f'[state] 학습 뒤 얼린 가중치 해시 {SIG1[0]} · 절댓값 합 {SIG1[1]:.4f} · 같음 {SIG0 == SIG1}', flush=True)
print('A05_TRAIN_DONE', json.dumps(BEST), flush=True)
