# G-15b (12-08 총괄 인계, 사용자 확인 16:04): Geometric Module 학습 점검 — 같은 구조(Bank 가중합 → 고정 TRELLIS 형상 디코더 Dice + BCE, 자기 제외)에
#  ⓐ 가중치 직접 지도 KL(q ‖ w), q = softmax(−‖z_k − z_gt‖² / τ_q) (자기 제외) ⓑ 처음엔 상위 k로 자르지 않은 전체 softmax(--full_frac 비율 step), 뒤에 상위 k ⓒ lr 바꾸기
#  입력: enc = P-10 인코더 출력(3갈래 앞, g15_feat [257, 1024]) · sem = P-10 Semantic 출력 sem_vec(G-13 특징) · pca = 정답 GT 구조 잠재 PCA 64(train으로 맞춤, 정답 그 자체)
#        dino = 자극 프레임 0 DINOv2 토큰 평균(shape_targets/dino) · clip = 자극 프레임 0 CLIP 이미지(shape_targets/clipimg)
#  --diag N: 앞 N step 동안 기울기 크기(머리 마지막 층 · 첫 층) · 디코더 로짓 범위 · 손실 항을 diag.csv
#  평가는 늘 상위 k(16) 재정규화 가중합, test IoU(> 0 · 상위 6,824칸), 최고 검증(상위칸) 머리로
import os, sys, glob, json, time, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('feat', 'g13feat', 'zgt', 'tgt', 'out', 'trellis_repo'): p.add_argument('--' + k, required=True)
p.add_argument('--input', default='enc', choices=['enc', 'sem', 'pca', 'dino', 'clip'])
p.add_argument('--k', type=int, default=16); p.add_argument('--steps', type=int, default=2000); p.add_argument('--bs', type=int, default=8); p.add_argument('--lr', type=float, default=3e-4)
p.add_argument('--wd', type=float, default=0.05); p.add_argument('--drop', type=float, default=0.2); p.add_argument('--val_every', type=int, default=200); p.add_argument('--ntop', type=int, default=6824)
p.add_argument('--kl', type=float, default=1.0); p.add_argument('--full_frac', type=float, default=0.5); p.add_argument('--seg', type=float, default=1.0)   # seg = Dice + BCE 가중치
p.add_argument('--diag', type=int, default=0)
p.add_argument('--tmin', type=float, default=0.5); p.add_argument('--tmax', type=float, default=0.9); p.add_argument('--eval_only', type=int, default=0)   # 16:56 생성용: t0 = tmin + (tmax − tmin) · H(w)/log k, eval_only = 저장된 head.pt로 평가 · 내보내기만
p.add_argument('--nce', type=float, default=0.0); p.add_argument('--nce_bs', type=int, default=64)   # 16:27 추가(ConnecToMind2식): 머리 임베딩 ↔ GT 3D 임베딩(GT 구조 잠재 PCA 64) 대칭 InfoNCE, 배치 안 다른 물체가 음성, 학습 τ. 디코더 없이 따로 큰 배치
a = p.parse_args(); os.makedirs(f'{a.out}/test_prior', exist_ok=True)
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
BU = [ntr[i] for i in ok]; Bc = [ctr[i] for i in ok]; Zn = np.stack([np.load(f'{a.zgt}/{u}.npy') for u in BU]).astype(np.float32); Z = torch.from_numpy(Zn).to(dev)
Zte_n = np.stack([np.load(f'{a.zgt}/{u}.npy') for u in nte]).astype(np.float32)
if a.input == 'enc': X, Xte = D['x_train'][ok], D['x_test']
elif a.input == 'sem':
    g = np.load(a.g13feat); m = {str(k).split('/')[1]: i for i, k in enumerate(g['name_tr'])}; mt = {str(k).split('/')[1]: i for i, k in enumerate(g['name_te'])}
    X, Xte = g['sem_tr'][[m[u] for u in BU]], g['sem_te'][[mt[u] for u in nte]]
elif a.input == 'pca':
    Zf = Zn.reshape(len(BU), -1).astype(np.float64); mu = Zf.mean(0); _, _, Vt = np.linalg.svd(Zf - mu, full_matrices=False)
    X = ((Zf - mu) @ Vt[:64].T).astype(np.float32); Xte = ((Zte_n.reshape(len(nte), -1) - mu) @ Vt[:64].T).astype(np.float32)
else:
    sub = 'dino' if a.input == 'dino' else 'clipimg'; ld = lambda u: (lambda t: t.mean(0) if t.ndim == 2 else t)(np.load(f'{a.tgt}/{sub}/{u}.npy').astype(np.float32))
    X, Xte = np.stack([ld(u) for u in BU]), np.stack([ld(u) for u in nte])
_Zf = Zn.reshape(len(BU), -1).astype(np.float64); _mu = _Zf.mean(0); _Vt = np.linalg.svd(_Zf - _mu, full_matrices=False)[2][:64]; P64 = torch.from_numpy(((_Zf - _mu) @ _Vt.T).astype(np.float32)).to(dev); P64 = (P64 - P64.mean(0)) / (P64.std(0) + 1e-6)   # GT 3D 임베딩 입력
X = torch.from_numpy(np.asarray(X)).float().to(dev); Xte = torch.from_numpy(np.asarray(Xte)).float().to(dev); TOK = X.ndim == 3
if not TOK: m_, s_ = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6; X, Xte = (X - m_) / s_, (Xte - m_) / s_   # 벡터 입력은 train으로 표준화
def gt(u):
    g = np.unpackbits(np.load(f'{a.tgt}/voxels/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(bool); return np.flip(g.transpose(0, 2, 1), axis=1).copy()
G = torch.from_numpy(np.stack([gt(u) for u in BU])).to(dev); Gte = torch.from_numpy(np.stack([gt(u) for u in nte])).to(dev)
N = len(BU); perm = rng.permutation(N); nv = N // 10; VAL = np.sort(perm[:nv]); TRN = np.sort(perm[nv:])
# ⓐ 정답 가중치 q: GT 구조 잠재 거리 (자기 제외), τ_q = (5번째 − 1번째 가까운 거리) 중앙값 / 2
Zflat = Z.flatten(1); sq = (Zflat ** 2).sum(1)
Dm = (sq[:, None] + sq[None] - 2 * Zflat @ Zflat.T).clamp_min(0); Dm.fill_diagonal_(float('inf'))
ds = Dm.sort(1).values; TAUQ = float(((ds[:, 4] - ds[:, 0]).median()) / 2); Q = torch.softmax(-Dm / TAUQ, 1)
print(f'[G-15b] 입력 {a.input} {tuple(X.shape[1:])} · Bank {N} · 학습 {len(TRN)} · 검증 {len(VAL)} · τ_q {TAUQ:.1f} · q 최대 평균 {float(Q.max(1).values.mean()):.3f} · KL {a.kl} · 전체 softmax {a.full_frac:.0%} step · lr {a.lr} | {time.time() - T0:.0f}s', flush=True)
class Head(nn.Module):
    def __init__(s, d, n=N, h=1024, drop=0.2):
        super().__init__(); s.tok = TOK; s.ln = nn.LayerNorm(d)
        if TOK: s.q = nn.Parameter(torch.randn(1, 1, d) * 0.02); s.att = nn.MultiheadAttention(d, 8, batch_first=True)
        s.mlp = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, n)); s.logT = nn.Parameter(torch.zeros(()))
        s.pe = nn.Sequential(nn.Linear(d, 256)); s.ge = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256)); s.logTn = nn.Parameter(torch.tensor(np.log(0.07), dtype=torch.float32))   # 대조용 (nce > 0일 때만 손실에 씀)
    def forward(s, x):
        x = s.ln(x.float())
        if s.tok: x = s.att(s.q.expand(len(x), -1, -1), x, x, need_weights=False)[0][:, 0]
        s.emb = x; return s.mlp(x), s.logT.exp()
H = Head(X.shape[-1], drop=a.drop).to(dev); opt = torch.optim.AdamW(H.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=max(0.05, 3 / a.steps))
def weights(lg, T, full, self_idx=None):
    if self_idx is not None: lg = lg.clone(); lg[torch.arange(len(lg), device=dev), self_idx] = -1e9
    if full: w = torch.softmax(lg / T, 1); return w, None, lg
    v, i = lg.topk(a.k, dim=1); return torch.softmax(v / T, 1), i, lg
def zprior(w, i): return (w[:, :, None] * Z[i].flatten(2)).sum(1).view(-1, 8, 16, 16, 16) if i is not None else (w @ Zflat).view(-1, 8, 16, 16, 16)
def dec_logit(z):
    with torch.autocast('cuda', dtype=torch.float16): return dec(z)[:, 0].float()
def seg_loss(lg, g):
    g = g.float(); p = torch.sigmoid(lg); dice = 1 - (2 * (p * g).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + g.sum((1, 2, 3)) + 1)
    return dice.mean(), F.binary_cross_entropy_with_logits(lg, g)
def occ(lg, rule):
    if rule == 'gt0': return lg > 0
    f = lg.flatten(1); o = torch.zeros_like(f, dtype=torch.bool); o.scatter_(1, f.topk(a.ntop, dim=1).indices, True); return o.view_as(lg)
def iou(o, g): return ((o & g).sum((1, 2, 3)).float() / (o | g).sum((1, 2, 3)).clamp_min(1).float())
@torch.no_grad()
def evaluate(x, g, self_idx=None):
    H.eval(); R = {'gt0': [], 'top': [], 'wmax': [], 'top1': [], 'z': [], 'ent': []}
    for s in range(0, len(x), 16):
        lg, T = H(x[s:s + 16]); w, i, _ = weights(lg, T, False, None if self_idx is None else self_idx[s:s + 16]); z = zprior(w, i); dl = dec_logit(z)
        R['gt0'].append(iou(occ(dl, 'gt0'), g[s:s + 16])); R['top'].append(iou(occ(dl, 'top'), g[s:s + 16])); R['wmax'].append(w.max(1).values); R['top1'].append(i[:, 0]); R['z'].append(z.cpu()); R['ent'].append(-(w * w.clamp_min(1e-12).log()).sum(1) / np.log(a.k))
    H.train(); return {k: torch.cat(v) for k, v in R.items()}
log = open(f'{a.out}/log.csv' if not a.eval_only else os.devnull, 'w'); log.write('step,loss,dice,bce,kl,val_gt0,val_top,val_wmax,T\n'); dg = open(f'{a.out}/diag.csv', 'w') if a.diag else None
if dg: dg.write('step,grad_last,grad_first,dec_lmin,dec_lmax,dec_lmean,dice,bce,kl,wmax\n')
best = -1; acc = {'loss': [], 'dice': [], 'bce': [], 'kl': [], 'nce': []}; vidx = torch.from_numpy(VAL).to(dev)
for step in range(1, (0 if a.eval_only else a.steps) + 1):
    b = torch.from_numpy(rng.choice(TRN, a.bs, replace=False)).to(dev); full = step <= a.full_frac * a.steps
    lg, T = H(X[b]); w, i, lgm = weights(lg, T, full, b); dl = dec_logit(zprior(w, i)); dice, bce = seg_loss(dl, G[b])
    kl = (Q[b] * (Q[b].clamp_min(1e-12).log() - F.log_softmax(lgm / T, 1))).sum(1).mean() if a.kl > 0 else torch.zeros((), device=dev)
    nce = torch.zeros((), device=dev)
    if a.nce > 0:   # 대칭 InfoNCE: 머리 임베딩(풀링한 입력) ↔ 그 물체 GT 3D 임베딩, 배치 안 다른 물체가 음성
        bn = torch.from_numpy(rng.choice(TRN, a.nce_bs, replace=False)).to(dev); H(X[bn]); e1 = F.normalize(H.pe(H.emb), dim=-1); e2 = F.normalize(H.ge(P64[bn]), dim=-1)
        lgn = e1 @ e2.T / H.logTn.exp().clamp_min(0.01); yy = torch.arange(len(bn), device=dev); nce = (F.cross_entropy(lgn, yy) + F.cross_entropy(lgn.T, yy)) / 2
    L = a.seg * (dice + bce) + a.kl * kl + a.nce * nce; opt.zero_grad(); L.backward()
    if dg and step <= a.diag:
        gl = float(H.mlp[-1].weight.grad.norm()); gf = float(H.mlp[2].weight.grad.norm())
        dg.write(f'{step},{gl:.3e},{gf:.3e},{float(dl.min()):.2f},{float(dl.max()):.2f},{float(dl.mean()):.2f},{float(dice):.4f},{float(bce):.4f},{float(kl):.4f},{float(w.max(1).values.mean()):.3f}\n'); dg.flush()
    opt.step(); sched.step()
    for k_, v_ in (('loss', L), ('dice', dice), ('bce', bce), ('kl', kl), ('nce', nce)): acc[k_].append(float(v_))
    if step % a.val_every == 0 or step == a.steps:
        e = evaluate(X[vidx], G[vidx], vidx); v0, vt = float(e['gt0'].mean()), float(e['top'].mean())
        log.write(f'{step},' + ','.join(f'{np.mean(acc[k_]):.4f}' for k_ in ('loss', 'dice', 'bce', 'kl')) + f',{v0:.4f},{vt:.4f},{float(e["wmax"].mean()):.3f},{float(H.logT.exp()):.3f}\n'); log.flush()
        print(f'step {step} · 손실 {np.mean(acc["loss"]):.4f} (Dice {np.mean(acc["dice"]):.3f} · BCE {np.mean(acc["bce"]):.3f} · KL {np.mean(acc["kl"]):.3f} · NCE {np.mean(acc["nce"]):.3f}) · 검증 IoU >0 {v0:.4f} · 상위칸 {vt:.4f} · 최대 w {float(e["wmax"].mean()):.3f} | {time.time() - T0:.0f}s', flush=True)
        acc = {k_: [] for k_ in acc}
        if vt > best: best = vt; torch.save({'head': H.state_dict(), 'step': step, 'args': vars(a)}, f'{a.out}/head.pt')
H.load_state_dict(torch.load(f'{a.out}/head.pt')['head']); e = evaluate(Xte, Gte)
for j, u in enumerate(nte): np.save(f'{a.out}/test_prior/{u}.npy', e['z'][j].numpy())
t1 = e['top1']; A = {'input': a.input, 'prior_gt0': float(e['gt0'].mean()), 'prior_top': float(e['top'].mean()), 'wmax': float(e['wmax'].mean()), 'best_step': int(torch.load(f'{a.out}/head.pt')['step']),
     'best_val_top': best if not a.eval_only else (json.load(open(f'{a.out}/test.json'))['best_val_top'] if os.path.exists(f'{a.out}/test.json') else -1), 'top1_same_cat': float(np.mean([Bc[int(t)] == c for t, c in zip(t1, cte)])), 'top1_unique': int(len(set(int(t) for t in t1))), 'top1_iou': float(iou(G[t1], Gte).mean()), 'tau_q': TAUQ,
     'per': {u: {'iou_gt0': float(e['gt0'][j]), 'iou_top': float(e['top'][j]), 'wmax': float(e['wmax'][j]), 'top1': BU[int(t1[j])], 'top1_cat': Bc[int(t1[j])]} for j, u in enumerate(nte)}}
json.dump(A, open(f'{a.out}/test.json', 'w'), indent=0)
t0s = (a.tmin + (a.tmax - a.tmin) * e['ent'].clamp(0, 1)).cpu().numpy()   # 16:56: 물체별 t0 = f(w)
json.dump({u: {'z': f'{a.out}/test_prior/{u}.npy', 't0': round(float(t0s[j]), 4)} for j, u in enumerate(nte)}, open(f'{a.out}/ssinit_mix.json', 'w'), indent=0)
json.dump({u: {'z': f'{a.zgt}/{BU[int(t1[j])]}.npy', 't0': round(float(t0s[j]), 4)} for j, u in enumerate(nte)}, open(f'{a.out}/ssinit_top1.json', 'w'), indent=0)
json.dump({u: {'train': BU[int(t1[j])], 'category': Bc[int(t1[j])], 'w': round(float(e['wmax'][j]), 4), 't0': round(float(t0s[j]), 4)} for j, u in enumerate(nte)}, open(f'{a.out}/top1.json', 'w'), indent=0)
print(f'G15B_EXPORT t0 {t0s.mean():.3f} ± {t0s.std():.3f} ({t0s.min():.3f} ~ {t0s.max():.3f}) · 엔트로피 {float(e["ent"].mean()):.3f}', flush=True)
print(f'G15B_TEST {a.input}: z_prior IoU >0 {A["prior_gt0"]:.4f} · 상위칸 {A["prior_top"]:.4f} | top-1 같은 category {A["top1_same_cat"]:.3f} · 고유 {A["top1_unique"]} · top-1 그대로 {A["top1_iou"]:.4f} | 최대 w {A["wmax"]:.3f} | 최고 step {A["best_step"]}', flush=True)
