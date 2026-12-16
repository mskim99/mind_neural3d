# -*- coding: utf-8 -*-
# A14 S1 학습 (총괄 인계 12-16, 사용자 확인 20:01 · 총괄 21:1x 진행 승인): 오라클 Appearance 조건으로 텍스트판 2단계에 FiLM + 렌더 질감 손실
#  모델: TRELLIS-text-base slat_flow_txt_dit_B_64l8p2 (얼림, fp32 + bf16 autocast, 블록 gradient checkpointing)
#  조건 a = 자극 s₁ · s₂ (prism_a9/app_target_global.npz, train 표준화). --shuffle 1이면 train 안에서 같은 GT 범주 다른 물체의 a(한 칸 돌림, 자기 없음). 검증은 늘 진짜 a
#  FiLM: 뒤쪽 블록(--film_from 6 → 6 ~ 11)의 출력 h ← h ⊙ (1 + γ(a)) + β(a), γ · β = MLP(2 → 128 → SiLU → 2·768), 마지막 층 0 초기화 → 시작은 원래 모델과 같음
#        A 끔 마스크 10 %(γ = β = 0), 문장 10 % → 빈 문장 (A11과 같음). 문장 = "a {GT 범주}" (Base 이름)
#  손실: L_FM = 속도 MSE (A03 · A05 · A11과 같은 t ~ sigmoid(N(1, 1)) · 잡음 식) + λ · w(t) · L_tex
#        w(t) = 1 (t ≥ 0.6, A 켬) / 0 그 밖 (총괄 21:1x, P2 결과). L_tex = Huber(s₁ · s₂(x̂₀ 디코딩 렌더) − 그 물체 진짜 a) — 섞기 학습도 정답은 진짜 a
#        x̂₀ = (1−σ)x_t − (σ + (1−σ)t)·v → 역정규화 → GS 디코더(fp32) → 흰 배경 512² 렌더, 자극 카메라 6뷰 중 무작위 2뷰, 마스크 = GT 디코딩 렌더 고정(a14_s1_prep)
#  λ: --lam 값 그대로, 또는 --lam_auto k이면 학습 전 16 묶음에서 FiLM 파라미터 기울기 크기 비 |∇L_FM| / |∇L_tex| × k (k 1 · 0.25)
#  검증(500 step마다, EMA): val 123 L_FM(진짜 a, 고정 t · 잡음) · L_FM(A 끔 = 원래 모델) · L_tex(t 0.7 고정, 2뷰 고정) → 최저(렌더판은 L_FM + λ·L_tex)에서 film_best.pt
# 사용 (meshgen venv): python a14_s1_train.py --trellis_repo … --lat … --masks … --app_npz … --p1 … --ann … --out … [--shuffle 1] [--lam_auto 1 | --lam 0.3]
import os, sys, glob, json, time, hashlib, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser()
for k in ('trellis_repo', 'lat', 'masks', 'app_npz', 'p1', 'ann', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--train_list', default=''); p.add_argument('--val_list', default='')
p.add_argument('--shuffle', type=int, default=0); p.add_argument('--lam', type=float, default=0.0); p.add_argument('--lam_auto', type=float, default=0.0)
p.add_argument('--film_from', type=int, default=6); p.add_argument('--hid', type=int, default=128); p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--bs', type=int, default=4); p.add_argument('--accum', type=int, default=2); p.add_argument('--steps', type=int, default=4000); p.add_argument('--ema', type=float, default=0.999)
p.add_argument('--p_drop_txt', type=float, default=0.1); p.add_argument('--p_drop_a', type=float, default=0.1); p.add_argument('--t_min', type=float, default=0.6); p.add_argument('--nview', type=int, default=2); p.add_argument('--max_tex', type=int, default=2)   # 묶음 하나에서 렌더 손실 표본 최대 수 (메모리)
p.add_argument('--val_every', type=int, default=500); p.add_argument('--seed', type=int, default=1); p.add_argument('--check', type=int, default=0)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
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
from a14_tex import Tex, R
dev = 'cuda'; SMIN = 1e-5
kst = lambda t: time.strftime('%m-%d %H:%M', time.localtime(t))
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub'); TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
NORM = json.load(open(f'{TROOT}/pipeline.json'))['args']['slat_normalization']; MU = torch.tensor(NORM['mean'])[None].to(dev); SD = torch.tensor(NORM['std'])[None].to(dev)
NAME = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
        '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}   # Base prompt_text와 같음 (A05 · A11)
cat = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}
pipe = TrellisTextTo3DPipeline.from_pretrained(TROOT); pipe.cuda()
with torch.no_grad():
    TXT = {s: pipe.encode_text([NAME[s]])[0].float() for s in NAME}; NULL = pipe.text_cond_model['null_cond'][0].float()
flow = pipe.models['slat_flow_model']; dec = pipe.models['slat_decoder_gs']
for m in (flow, dec):
    m.convert_to_fp32(); m.use_fp16 = False; m.dtype = torch.float32; m.eval()
    for q in m.parameters(): q.requires_grad = False


def frozen_sig():
    h = hashlib.md5()
    for q in list(flow.parameters()) + list(dec.parameters()): h.update(q.detach().float().cpu().numpy().tobytes()[:4096])
    return h.hexdigest()[:12], float(sum(q.detach().abs().sum() for q in flow.parameters()))


SIG0 = frozen_sig()
torch.manual_seed(a.seed); np.random.seed(a.seed)


class FiLM(nn.Module):
    def __init__(s, nb, d=768, hid=128):
        super().__init__(); s.mlp = nn.ModuleList([nn.Sequential(nn.Linear(2, hid), nn.SiLU(), nn.Linear(hid, 2 * d)) for _ in range(nb)])
        for m in s.mlp: nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
    def forward(s, av, on):   # av [B, 2], on [B] (0 = A 끔) → 블록마다 [B, 2d]
        return [m(av) * on[:, None] for m in s.mlp]


BIDX = list(range(a.film_from, len(flow.blocks))); film = FiLM(len(BIDX), hid=a.hid).to(dev); CTX = {}
def mk_hook(j):
    def hook(mod, inp, out):
        gb = CTX.get('gb')
        if gb is None: return out
        g, b = gb[j].chunk(2, -1); idx = out.coords[:, 0].long()
        return out.replace(out.feats * (1 + g[idx].to(out.feats.dtype)) + b[idx].to(out.feats.dtype))
    return hook
for j, bi in enumerate(BIDX): flow.blocks[bi].register_forward_hook(mk_hook(j))
import torch.utils.checkpoint as _ck
for b in flow.blocks:
    _f = b.forward; b.forward = (lambda f: (lambda *x, **k: _ck.checkpoint(f, *x, use_reentrant=False, **k)))(_f)
for b in dec.blocks:   # 21:17 렌더판 OOM(옆 L_FM 학습과 합쳐 32 GB 넘음) → GS 디코더 블록도 checkpointing
    _f = b.forward; b.forward = (lambda f: (lambda *x, **k: _ck.checkpoint(f, *x, use_reentrant=False, **k)))(_f)
tex = Tex(a.app_npz); Z = np.load(a.app_npz); APP = {str(k).split('/')[-1]: Z['app'][i].astype(np.float32) for i, k in enumerate(Z['keys']) if Z['ok'][i]}
B1 = json.load(open(f'{a.p1}/p1_b.json')); YAWS = [B1['align']['best_offset'] + B1['align']['best_sign'] * 60 * k for k in range(6)]
EX, IN = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([float(np.deg2rad(y)) for y in YAWS], [float(np.deg2rad(30))] * 6, 1.5, 56)
TLp = a.train_list or f'{a.lat}/train_uids.txt'; VLp = a.val_list or f'{a.lat}/val_uids.txt'
ok = lambda u: os.path.exists(f'{a.lat}/{u}.npz') and os.path.exists(f'{a.masks}/{u}.npy') and u in APP and u in cat
TR = [l.strip() for l in open(TLp) if l.strip() and ok(l.strip())]; VA = [l.strip() for l in open(VLp) if l.strip() and ok(l.strip())]
AC = {u: APP[u] for u in TR}   # 조건으로 넣는 a
if a.shuffle:
    rg = np.random.default_rng(0); byc = {}
    for u in TR: byc.setdefault(cat[u], []).append(u)
    for c_, us in byc.items():
        q = [us[i] for i in rg.permutation(len(us))]
        for i in range(len(q)): AC[q[i]] = APP[q[(i + 1) % len(q)]]
    assert all(cat[u] for u in TR); json.dump({u: AC[u].tolist() for u in TR}, open(f'{a.out}/shuffle_a.json', 'w'))
print(f'[lists] 학습 {len(TR)} · 검증 {len(VA)} · 섞기 {a.shuffle} · FiLM 블록 {BIDX} · 렌더 손실 t ≥ {a.t_min} · 뷰 {a.nview}', flush=True)
ZC, MC = {}, {}
def lat(u):
    if u not in ZC: z = np.load(f'{a.lat}/{u}.npz'); ZC[u] = (torch.from_numpy(z['coords'].astype(np.int32)), torch.from_numpy(z['feats']).float())
    return ZC[u]
def mask(u):
    if u not in MC: MC[u] = torch.from_numpy(np.unpackbits(np.load(f'{a.masks}/{u}.npy'))[: 6 * R * R].reshape(6, R, R).astype(bool))
    return MC[u]


def batch(us):
    co, fe = [], []
    for i, u in enumerate(us):
        c, f = lat(u); co.append(torch.cat([torch.full((len(c), 1), i, dtype=torch.int32), c], 1)); fe.append(f)
    return torch.cat(co).to(dev), (torch.cat(fe).to(dev) - MU) / SD


def fwd(co, xt, t, ct, av, on):
    CTX['gb'] = film(av, on)
    with torch.autocast('cuda', dtype=torch.bfloat16): v = flow(sp.SparseTensor(feats=xt, coords=co), t * 1000, ct).feats.float()
    CTX['gb'] = None; return v


def l_tex(co, xt, v, t, us, sel, views):   # sel: 렌더 손실을 걸 표본 번호들
    if not sel: return torch.zeros((), device=dev)
    kx = (SMIN + (1 - SMIN) * t)[co[:, 0].long()][:, None]; xh = (1 - SMIN) * xt - kx * v
    keep = torch.isin(co[:, 0].long(), torch.tensor(sel, device=dev)); co2 = co[keep].clone(); remap = {s: i for i, s in enumerate(sel)}
    co2[:, 0] = torch.tensor([remap[int(x)] for x in co2[:, 0].tolist()], device=dev, dtype=torch.int32) if len(sel) > 1 else 0
    gss = dec(sp.SparseTensor(feats=xh[keep] * SD + MU, coords=co2)); L = []
    for i, s in enumerate(sel):
        u = us[s]; M = mask(u); rnd = render_utils.get_renderer(gss[i], resolution=R, bg_color=(1, 1, 1)); tg = torch.from_numpy(APP[u]).to(dev)
        for k in views[i]:
            mk = M[k].to(dev)
            if mk.sum() < 50: continue
            img = rnd.render(gss[i], EX[k], IN[k])['color'].float().clamp(0, 1); L.append(F.huber_loss(tex.s12(tex.feats(img, mk)), tg))
    return torch.stack(L).mean() if L else torch.zeros((), device=dev)


g0 = torch.Generator().manual_seed(123); VT = {u: float(torch.sigmoid(torch.randn(1, generator=g0) + 1.0)) for u in VA}
VW = {u: [int(x) for x in np.random.default_rng(7 + i).choice(6, 2, replace=False)] for i, u in enumerate(VA)}
def val():
    film.eval(); Lf, L0, Lt = [], [], []
    with torch.no_grad():
        for k, u in enumerate(VA):
            co, x0 = batch([u]); gk = torch.Generator(device=dev).manual_seed(1000 + k); e = torch.randn(x0.shape, generator=gk, device=dev)
            ct = TXT[cat[u]][None]; av = torch.from_numpy(APP[u])[None].to(dev)
            for tt, store in ((VT[u], 'fm'), (0.7, 'tex')):
                t = torch.tensor([tt], device=dev); xt = (1 - t) * x0 + (SMIN + (1 - SMIN) * t) * e
                v1 = fwd(co, xt, t, ct, av, torch.ones(1, device=dev))
                tgt = (1 - SMIN) * e - x0
                if store == 'fm':
                    Lf.append(F.mse_loss(v1, tgt).item()); L0.append(F.mse_loss(fwd(co, xt, t, ct, av, torch.zeros(1, device=dev)), tgt).item())
                elif k % 3 == 0: Lt.append(l_tex(co, xt, v1, t, [u], [0], [VW[u]]).item())
    film.train(); return float(np.mean(Lf)), float(np.mean(L0)), float(np.mean(Lt)) if Lt else float('nan')


if a.check:   # step 0: FiLM 0 = 원래 모델, FiLM을 흔들면 바뀜
    u = VA[0]; co, x0 = batch([u]); t = torch.tensor([0.7], device=dev); e = torch.randn_like(x0); xt = (1 - t) * x0 + (SMIN + (1 - SMIN) * t) * e; ct = TXT[cat[u]][None]; av = torch.from_numpy(APP[u])[None].to(dev)
    with torch.no_grad():
        v1 = fwd(co, xt, t, ct, av, torch.ones(1, device=dev)); v0 = fwd(co, xt, t, ct, av, torch.zeros(1, device=dev))
        for m in film.mlp: nn.init.normal_(m[-1].weight, std=1e-2)
        v2 = fwd(co, xt, t, ct, av, torch.ones(1, device=dev))
        for m in film.mlp: nn.init.zeros_(m[-1].weight)
    R_ = {'maxdiff_film0': float((v1 - v0).abs().max()), 'maxdiff_film_rand': float((v2 - v0).abs().max()), 'val': val()}
    print('[check]', json.dumps(R_), flush=True); json.dump(R_, open(f'{a.out}/check.json', 'w')); sys.exit(0)

TP = [q for q in film.parameters()]; opt = torch.optim.AdamW(TP, lr=a.lr, weight_decay=0.0); EMA = [q.detach().clone() for q in TP]
def swap():
    for q, e_ in zip(TP, EMA): tmp = q.detach().clone(); q.data.copy_(e_); e_.copy_(tmp)
perm, pi = np.random.permutation(len(TR)), 0
def draw():
    global perm, pi
    if pi + a.bs > len(perm): perm, pi = np.random.permutation(len(TR)), 0
    us = [TR[k] for k in perm[pi:pi + a.bs]]; pi += a.bs; return us
def losses(us, want_tex=True):
    co, x0 = batch(us); B = len(us)
    ct = torch.stack([TXT[cat[u]] for u in us]); dt = torch.rand(B, device=dev) < a.p_drop_txt; ct[dt] = NULL
    on = (torch.rand(B, device=dev) >= a.p_drop_a).float(); av = torch.from_numpy(np.stack([AC[u] for u in us])).to(dev)
    t = torch.sigmoid(torch.randn(B, device=dev) + 1.0); e = torch.randn_like(x0); tb = t[co[:, 0].long()][:, None]; xt = (1 - tb) * x0 + (SMIN + (1 - SMIN) * tb) * e
    v = fwd(co, xt, t, ct, av, on); lf = F.mse_loss(v, (1 - SMIN) * e - x0)
    sel = [i for i in range(B) if want_tex and float(t[i]) >= a.t_min and on[i] > 0][: a.max_tex]
    views = [[int(x) for x in np.random.choice(6, a.nview, replace=False)] for _ in sel]
    lt = l_tex(co, xt, v, t, us, sel, views) if sel else torch.zeros((), device=dev)
    return lf, lt, len(sel)
LAM = a.lam
if a.lam_auto > 0:   # 기울기 크기 비
    gf, gt_ = [], []
    for _ in range(16):
        us = draw(); lf, lt, ns = losses(us)
        if ns == 0: continue
        gF = torch.autograd.grad(lf, TP, retain_graph=True, allow_unused=True); gT = torch.autograd.grad(lt, TP, allow_unused=True)
        gf.append(float(torch.sqrt(sum((x ** 2).sum() for x in gF if x is not None)))); gt_.append(float(torch.sqrt(sum((x ** 2).sum() for x in gT if x is not None))))
    LAM = float(np.mean(gf) / max(np.mean(gt_), 1e-12)) * a.lam_auto
    json.dump({'grad_fm': gf, 'grad_tex': gt_, 'ratio': float(np.mean(gf) / max(np.mean(gt_), 1e-12)), 'lam_auto': a.lam_auto, 'lam': LAM}, open(f'{a.out}/lam.json', 'w'))
    print(f'[lam] |∇L_FM| {np.mean(gf):.3e} · |∇L_tex| {np.mean(gt_):.3e} · 비 {np.mean(gf) / max(np.mean(gt_), 1e-12):.3e} × {a.lam_auto} → λ {LAM:.4e}', flush=True)
print(f'[train] FiLM {sum(q.numel() for q in TP) / 1e6:.2f}M · λ {LAM:.4e} · bs {a.bs} × {a.accum} · step {a.steps} · lr {a.lr} · EMA {a.ema} · 얼린 해시 {SIG0[0]}', flush=True)
log = open(f'{a.out}/train_log.csv', 'w'); log.write('step,loss_fm,loss_tex,n_tex,sec_per_step,val_fm,val_fm_off,val_tex,score,max_mem_gb\n')
vf, v0, vt = val(); sc = vf + (LAM * vt if LAM > 0 else 0); BEST = {'step': 0, 'score': sc, 'val_fm': vf, 'val_fm_off': v0, 'val_tex': vt}
log.write(f'0,,,,,{vf:.5f},{v0:.5f},{vt:.5f},{sc:.5f},\n'); print(f'[val] step 0 L_FM {vf:.5f} (A 끔 {v0:.5f}) · L_tex {vt:.4f}', flush=True)
t0 = time.time(); RL = []
for step in range(1, a.steps + 1):
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        lf, lt, ns = losses(draw(), want_tex=LAM > 0); (lf + LAM * lt).div(a.accum).backward(); RL.append((float(lf), float(lt), ns))
    torch.nn.utils.clip_grad_norm_(TP, 1.0); opt.step()
    with torch.no_grad():
        for q, e_ in zip(TP, EMA): e_.mul_(a.ema).add_(q.detach(), alpha=1 - a.ema)
    if step % 50 == 0 or step == a.steps:
        sp_ = (time.time() - t0) / step; mm = torch.cuda.max_memory_allocated() / 2 ** 30; isv = step % a.val_every == 0 or step == a.steps; vf = v0 = vt = sc = float('nan')
        if isv:
            swap(); vf, v0, vt = val(); swap(); sc = vf + (LAM * vt if LAM > 0 else 0)
        r_ = np.array(RL); log.write(f'{step},{r_[:, 0].mean():.5f},{r_[:, 1].mean():.5f},{r_[:, 2].sum():.0f},{sp_:.3f},{vf:.5f},{v0:.5f},{vt:.5f},{sc:.5f},{mm:.1f}\n'); log.flush()
        print(f'[train] step {step}/{a.steps} L_FM {r_[:, 0].mean():.4f} L_tex {r_[:, 1].mean():.4f} ({int(r_[:, 2].sum())}표본) val {vf:.5f} (A 끔 {v0:.5f}) tex {vt:.4f} {sp_:.2f}s/step {mm:.1f} GB 끝 {kst(time.time() + sp_ * (a.steps - step))} (서버 시각)', flush=True); RL = []
        if isv and sc < BEST['score']:
            swap(); torch.save({'film': film.state_dict(), 'args': vars(a), 'lam': LAM, 'blocks': BIDX}, f'{a.out}/film_best.pt'); swap()
            BEST = {'step': step, 'score': sc, 'val_fm': vf, 'val_fm_off': v0, 'val_tex': vt}; json.dump(BEST, open(f'{a.out}/best.json', 'w')); print(f'최저 갱신 step {step} {sc:.5f}', flush=True)
swap(); torch.save({'film': film.state_dict(), 'args': vars(a), 'lam': LAM, 'blocks': BIDX}, f'{a.out}/film_{a.steps}.pt'); swap()
SIG1 = frozen_sig(); print(f'[state] 얼린 가중치 해시 {SIG0[0]} → {SIG1[0]} · 같음 {SIG0 == SIG1}', flush=True)
print('A14_S1_TRAIN_DONE', json.dumps(BEST), flush=True)
