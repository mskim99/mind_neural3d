# -*- coding: utf-8 -*-
# B-0 (11-30): FiLM 주입 모듈 학습. TRELLIS-text-base SLat flow는 고정, 학습하는 것은 FiLM(Linear 2 → 12 × 2 × 768)만.
#  정답 = b0_encode.py로 만든 학습 물체 외형 잠재, 구조(좌표)는 GT voxel 그대로, 문장 = "a {category}" 하나, z = 정답 세부 값 (PC1, PC2)(app_target.npz).
#  손실 = TRELLIS와 같은 flow matching (logitNormal(1, 1) t, sigma_min 1e-5, v = (1 − σmin)ε − x0, 정규화 = 파이프라인 slat_normalization, 조건 없애기 p 0.1)
#  N 중 10 %는 검증 손실용(같은 t · 노이즈로 주입 없음과 비교). 검증 손실이 가장 낮은 스텝을 best.pt로.
import os, sys, json, time, argparse
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('--enc', required=True)          # b0_encode.py --out (latents/)
p.add_argument('--target', required=True)       # app_target.npz
p.add_argument('--out', required=True)
p.add_argument('--steps', type=int, default=3000)
p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--bs', type=int, default=4)
p.add_argument('--val_frac', type=float, default=0.1)
p.add_argument('--every', type=int, default=100)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--min_n', type=int, default=10)   # 확인 실행용
p.add_argument('--trellis_repo', default='/home/oem/jhj/meshgen_tools/repo/third_party/TRELLIS')
p.add_argument('--text_model', default='microsoft/TRELLIS-text-base')
a = p.parse_args()
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import torch, torch.nn.functional as F
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):   # trellis_tools.py와 같음
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis.modules.sparse as sp
from trellis.pipelines import TrellisTextTo3DPipeline
from b0_film import FiLM
NAME = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor',
        '03636649': 'lamp', '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone',
        '04530566': 'boat'}   # text_prompts.py와 같음 (V-10 문장과 같은 단어 · 관사)
art = lambda w: ('an ' if w[0] in 'aeiou' else 'a ') + w
torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); os.makedirs(a.out, exist_ok=True)
TP = TrellisTextTo3DPipeline.from_pretrained(a.text_model); TP.cuda()
fm = TP.models['slat_flow_model']; fm.eval(); [q.requires_grad_(False) for q in fm.parameters()]
MEAN = torch.tensor(TP.slat_normalization['mean']).float().cuda()[None]; STD = torch.tensor(TP.slat_normalization['std']).float().cuda()[None]
SMIN = 1e-5
A = np.load(a.target); TG = {str(k): (v, o) for k, v, o in zip(A['keys'], A['app'], A['ok'])}
D = []
for f in sorted(os.listdir(f'{a.enc}/latents')):
    uid = f[:-4]; key = [k for k in TG if k.endswith('/' + uid)]
    if len(key) != 1 or not TG[key[0]][1]: print('정답 없음 건너뜀', uid); continue
    z = np.load(f'{a.enc}/latents/{f}'); D.append(dict(key=key[0], cat=key[0].split('/')[0], feats=torch.from_numpy(z['feats']).float(), coords=torch.from_numpy(z['coords'].astype(np.int32)), z=torch.tensor(TG[key[0]][0]).float()))
assert len(D) >= a.min_n, len(D)
perm = rng.permutation(len(D)); nv = max(1, int(round(len(D) * a.val_frac))); VA = [D[i] for i in perm[:nv]]; TR = [D[i] for i in perm[nv:]]
print(f'물체 {len(D)} · 학습 {len(TR)} · 검증 {len(VA)} · category {len(set(d["cat"] for d in D))}', flush=True)
with torch.no_grad():
    COND = {c: TP.encode_text([art(NAME[c])]) for c in set(d['cat'] for d in D)}; NEG = TP.encode_text([''])
film = FiLM(len(fm.blocks), fm.model_channels).cuda().attach(fm)
opt = torch.optim.AdamW(film.parameters(), lr=a.lr, weight_decay=0.0)


def batch(items):
    co = torch.cat([torch.cat([torch.full((len(d['coords']), 1), b, dtype=torch.int32), d['coords']], 1) for b, d in enumerate(items)]).cuda()
    x0 = (torch.cat([d['feats'] for d in items]).cuda() - MEAN) / STD
    return co, x0


def loss_of(items, t, noise, drop, use_z=True):
    co, x0 = batch(items); bi = co[:, 0].long(); tt = t[bi][:, None]
    xt = (1 - tt) * x0 + (SMIN + (1 - SMIN) * tt) * noise
    cond = torch.cat([NEG if dr else COND[d['cat']] for d, dr in zip(items, drop)])
    film.z = torch.stack([d['z'] for d in items]).cuda() if use_z else None
    pred = fm(sp.SparseTensor(feats=xt, coords=co), t * 1000, cond)
    film.z = None
    return F.mse_loss(pred.feats.float(), (1 - SMIN) * noise - x0)


# 검증: 물체마다 고정 t 4개 · 고정 노이즈 → 주입 있음 / 없음
g = torch.Generator(device='cpu').manual_seed(123)
VT = [(torch.sigmoid(torch.randn(4, generator=g) + 1.0), [torch.randn(len(d['coords']), 8, generator=g) for _ in range(4)]) for d in VA]
def val(use_z):
    L = []
    with torch.no_grad():
        for d, (ts, ns) in zip(VA, VT):
            for t, n in zip(ts, ns): L.append(loss_of([d], t[None].cuda(), n.cuda(), [False], use_z).item())
    return float(np.mean(L))
v0 = val(False); log = [dict(step=0, val=v0, val_noinj=v0)]; best = (v0, 0)
print(f'VAL|0|주입 없음 {v0:.4f}', flush=True)
S = 1024.0; t0 = time.time(); tr = []
for step in range(1, a.steps + 1):
    items = [TR[i] for i in rng.choice(len(TR), min(a.bs, len(TR)), replace=False)]
    t = torch.sigmoid(torch.randn(len(items)) * 1.0 + 1.0).cuda()
    noise = torch.randn(sum(len(d['coords']) for d in items), 8).cuda()
    loss = loss_of(items, t, noise, list(rng.random(len(items)) < 0.1))
    opt.zero_grad(set_to_none=True); (loss * S).backward()
    for q in film.parameters(): q.grad /= S
    if all(torch.isfinite(q.grad).all() for q in film.parameters()):
        torch.nn.utils.clip_grad_norm_(film.parameters(), 1.0); opt.step()
    else: print('grad 비정상, 건너뜀', step, flush=True)
    tr.append(loss.item())
    if step % a.every == 0 or step == a.steps:
        v = val(True); log.append(dict(step=step, train=float(np.mean(tr[-a.every:])), val=v, val_noinj=v0))
        el = time.time() - t0; eta = time.strftime('%H:%M', time.localtime(time.time() + el / step * (a.steps - step)))
        print(f'VAL|{step}/{a.steps}|train {np.mean(tr[-a.every:]):.4f}|val {v:.4f} (주입 없음 {v0:.4f})|γβ 크기 {film.lin.weight.abs().mean().item():.2e}|{step / el:.2f} step/s|끝 {eta}', flush=True)
        if v < best[0]: best = (v, step); torch.save(dict(state=film.state_dict(), step=step, nb=film.nb, ch=film.ch), f'{a.out}/best.pt')
        json.dump(dict(log=log, best_step=best[1], best_val=best[0], n_train=len(TR), n_val=len(VA), args=vars(a), val_keys=[d['key'] for d in VA]), open(f'{a.out}/train_log.json', 'w'), indent=1)
torch.save(dict(state=film.state_dict(), step=a.steps, nb=film.nb, ch=film.ch), f'{a.out}/final.pt')
print(f'TRAIN_DONE best step {best[1]} val {best[0]:.4f} (주입 없음 {v0:.4f})', time.strftime('%H:%M:%S'), flush=True)
