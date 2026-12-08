# G-15 Geometric Module 학습 (meshgen venv, GPU 하나): 입력 [257, 1024](g15_feat) → LayerNorm · attention 풀링 · MLP → train Bank 로짓 → 상위 k softmax(학습 온도) → z_prior = Σ w z_k
#  손실 = 고정 TRELLIS 형상 디코더(z_prior) 64³ 로짓 ↔ GT 점유(encz와 같은 축): Dice + BCE. 학습 물체 자신은 Bank에서 뺌. train의 10 %(seed 0)는 검증(조기 종료 · t0 범위)
#  인코더 · 3갈래 · TRELLIS 전부 고정 (특징은 미리 뽑음)
#  출력 <out>/head.pt(최고 검증), log.csv, split.json, test_prior/<uid>.npy (z_prior), test.json (IoU · 집중도 · top1), val_prior/<uid>.npy
import os, sys, glob, json, time, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('feat', 'zgt', 'tgt', 'out', 'trellis_repo'): p.add_argument('--' + k, required=True)
p.add_argument('--k', type=int, default=16); p.add_argument('--steps', type=int, default=3000); p.add_argument('--bs', type=int, default=8); p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--wd', type=float, default=0.05); p.add_argument('--drop', type=float, default=0.2); p.add_argument('--val_every', type=int, default=200); p.add_argument('--ntop', type=int, default=6824)
a = p.parse_args(); os.makedirs(f'{a.out}/test_prior', exist_ok=True); os.makedirs(f'{a.out}/val_prior', exist_ok=True)
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers')
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, a.trellis_repo); from trellis import models as TM
snaps = sorted(glob.glob(os.path.join(os.environ.get('HF_HOME', ''), 'hub', 'models--microsoft--TRELLIS-image-large', 'snapshots', '*', 'pipeline.json')))
dec = TM.from_pretrained(os.path.join(os.path.dirname(snaps[-1]), 'ckpts', 'ss_dec_conv3d_16l8_fp16')).cuda().eval()
for q in dec.parameters(): q.requires_grad_(False)
dev = 'cuda'; torch.manual_seed(0); rng = np.random.default_rng(0); T0 = time.time()
D = np.load(a.feat); ntr = [str(x).split('/')[1] for x in D['name_train']]; nte = [str(x).split('/')[1] for x in D['name_test']]
ctr = [str(x).split('/')[0] for x in D['name_train']]; cte = [str(x).split('/')[0] for x in D['name_test']]
ok = [i for i, u in enumerate(ntr) if os.path.exists(f'{a.zgt}/{u}.npy')]
BU = [ntr[i] for i in ok]; Bc = [ctr[i] for i in ok]; Z = torch.from_numpy(np.stack([np.load(f'{a.zgt}/{u}.npy') for u in BU])).float().to(dev)   # Bank [N, 8, 16, 16, 16]
X = torch.from_numpy(D['x_train'][ok]).to(dev); Xte = torch.from_numpy(D['x_test']).to(dev)
def gt(u):
    g = np.unpackbits(np.load(f'{a.tgt}/voxels/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(bool); return np.flip(g.transpose(0, 2, 1), axis=1).copy()
G = torch.from_numpy(np.stack([gt(u) for u in BU])).to(dev); Gte = torch.from_numpy(np.stack([gt(u) for u in nte])).to(dev)
N = len(BU); perm = rng.permutation(N); nv = N // 10; VAL = np.sort(perm[:nv]); TRN = np.sort(perm[nv:])
json.dump({'val': [BU[i] for i in VAL], 'n_bank': N}, open(f'{a.out}/split.json', 'w'))
print(f'[G-15] Bank {N} · 학습 {len(TRN)} · 검증 {len(VAL)} · test {len(nte)} | {time.time() - T0:.0f}s', flush=True)
class Head(nn.Module):
    def __init__(s, d=1024, n=N, h=1024, drop=0.2):
        super().__init__(); s.ln = nn.LayerNorm(d); s.q = nn.Parameter(torch.randn(1, 1, d) * 0.02); s.att = nn.MultiheadAttention(d, 8, batch_first=True)
        s.mlp = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, n)); s.logT = nn.Parameter(torch.zeros(()))
    def forward(s, x):
        x = s.ln(x.float()); p = s.att(s.q.expand(len(x), -1, -1), x, x, need_weights=False)[0][:, 0]; return s.mlp(p), s.logT.exp()
H = Head(drop=a.drop).to(dev); opt = torch.optim.AdamW(H.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=max(0.05, 3 / a.steps))
def prior(x, self_idx=None):
    lg, T = H(x)
    if self_idx is not None: lg = lg.clone(); lg[torch.arange(len(lg), device=dev), self_idx] = -1e9   # 자기 고르기 방지
    v, i = lg.topk(a.k, dim=1); w = torch.softmax(v / T, dim=1); z = (w[:, :, None] * Z[i].flatten(2)).sum(1).view(-1, 8, 16, 16, 16); return z, w, i
def dec_logit(z):
    with torch.autocast('cuda', dtype=torch.float16): return dec(z)[:, 0].float()
def loss_fn(lg, g):
    g = g.float(); p = torch.sigmoid(lg); dice = 1 - (2 * (p * g).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + g.sum((1, 2, 3)) + 1)
    return dice.mean() + F.binary_cross_entropy_with_logits(lg, g)
def occ(lg, rule):
    if rule == 'gt0': return lg > 0
    f = lg.flatten(1); o = torch.zeros_like(f, dtype=torch.bool); o.scatter_(1, f.topk(a.ntop, dim=1).indices, True); return o.view_as(lg)
def iou(o, g): return ((o & g).sum((1, 2, 3)).float() / (o | g).sum((1, 2, 3)).clamp_min(1).float())
@torch.no_grad()
def evaluate(x, g, self_idx=None):
    H.eval(); R = {'gt0': [], 'top': [], 'wmax': [], 'ent': [], 'top1': [], 'z': []}
    for s in range(0, len(x), 16):
        si = None if self_idx is None else self_idx[s:s + 16]; z, w, i = prior(x[s:s + 16], si); lg = dec_logit(z)
        R['gt0'].append(iou(occ(lg, 'gt0'), g[s:s + 16])); R['top'].append(iou(occ(lg, 'top'), g[s:s + 16])); R['wmax'].append(w.max(1).values)
        R['ent'].append(-(w * w.clamp_min(1e-12).log()).sum(1) / np.log(a.k)); R['top1'].append(i[:, 0]); R['z'].append(z.cpu())
    H.train(); return {k: torch.cat(v) for k, v in R.items()}
log = open(f'{a.out}/log.csv', 'w'); log.write('step,train_loss,val_iou_gt0,val_iou_top,val_wmax,T\n'); best = -1; tl = []
vidx = torch.from_numpy(VAL).to(dev)
for step in range(1, a.steps + 1):
    b = torch.from_numpy(rng.choice(TRN, a.bs, replace=False)).to(dev)
    z, w, i = prior(X[b], b); L = loss_fn(dec_logit(z), G[b]); opt.zero_grad(); L.backward(); opt.step(); sched.step(); tl.append(float(L))
    if step % a.val_every == 0 or step == a.steps:
        e = evaluate(X[vidx], G[vidx], vidx); v0, vt = float(e['gt0'].mean()), float(e['top'].mean()); T = float(H.logT.exp())
        log.write(f'{step},{np.mean(tl):.4f},{v0:.4f},{vt:.4f},{float(e["wmax"].mean()):.3f},{T:.3f}\n'); log.flush()
        print(f'step {step} · 학습 손실 {np.mean(tl):.4f} · 검증 IoU >0 {v0:.4f} · 상위칸 {vt:.4f} · 최대 w {float(e["wmax"].mean()):.3f} · T {T:.3f} | {time.time() - T0:.0f}s', flush=True); tl = []
        if v0 > best: best = v0; torch.save({'head': H.state_dict(), 'step': step, 'args': vars(a), 'bank': BU}, f'{a.out}/head.pt')
H.load_state_dict(torch.load(f'{a.out}/head.pt')['head'])
e = evaluate(X[vidx], G[vidx], vidx)
for j, u in enumerate([BU[i] for i in VAL]): np.save(f'{a.out}/val_prior/{u}.npy', e['z'][j].numpy())
json.dump({u: {'iou_gt0': float(e['gt0'][j]), 'ent': float(e['ent'][j]), 'wmax': float(e['wmax'][j]), 'top1': BU[int(e['top1'][j])]} for j, u in enumerate([BU[i] for i in VAL])}, open(f'{a.out}/val.json', 'w'), indent=0)
e = evaluate(Xte, Gte)
for j, u in enumerate(nte): np.save(f'{a.out}/test_prior/{u}.npy', e['z'][j].numpy())
# 기준: 같은 category train 평균 잠재 ⓐ, 검색 top-1 물체(가중치 최대) GT 그대로
cm = {c: Z[[k for k, cc in enumerate(Bc) if cc == c]].mean(0) for c in set(Bc)}
with torch.no_grad():
    za = torch.stack([cm[c] for c in cte]); la = torch.cat([dec_logit(za[s:s + 16]) for s in range(0, len(za), 16)])
    t1 = e['top1']; o1 = G[t1]
A = {'a_cat_gt0': float(iou(occ(la, 'gt0'), Gte).mean()), 'a_cat_top': float(iou(occ(la, 'top'), Gte).mean()), 'top1_gt': float(iou(o1, Gte).mean()),
     'prior_gt0': float(e['gt0'].mean()), 'prior_top': float(e['top'].mean()), 'wmax': float(e['wmax'].mean()), 'ent': float(e['ent'].mean()), 'best_step': int(torch.load(f'{a.out}/head.pt')['step']), 'best_val_gt0': best,
     'top1_same_cat': float(np.mean([Bc[int(t)] == c for t, c in zip(t1, cte)])),
     'per': {u: {'iou_gt0': float(e['gt0'][j]), 'iou_top': float(e['top'][j]), 'ent': float(e['ent'][j]), 'wmax': float(e['wmax'][j]), 'top1': BU[int(t1[j])], 'top1_iou': float(iou(o1[j:j + 1], Gte[j:j + 1])[0])} for j, u in enumerate(nte)}}
json.dump(A, open(f'{a.out}/test.json', 'w'), indent=0); json.dump({u: v['top1'] for u, v in A['per'].items()}, open(f'{a.out}/top1.json', 'w'), indent=0)
print(f'G15_TEST z_prior IoU >0 {A["prior_gt0"]:.4f} · 상위칸 {A["prior_top"]:.4f} | ⓐ 범주 평균 >0 {A["a_cat_gt0"]:.4f} · 상위칸 {A["a_cat_top"]:.4f} | top-1 물체 그대로 {A["top1_gt"]:.4f} (같은 category {A["top1_same_cat"]:.3f}) | 최대 w {A["wmax"]:.3f} · 엔트로피 {A["ent"]:.3f} | 최고 step {A["best_step"]}', flush=True)
