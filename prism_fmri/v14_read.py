# -*- coding: utf-8 -*-
# 11-30 V-14: Statistic Regressor 읽기 구조 비교 S0 ~ S4 (고정 기존 Ours V 384 특징 위 읽기만, 생성 없음)
#  고정 모델: 기존 Ours 7명(prism_full/ausvp/model_final.pt). 특징 = Mixed Features(model.shared 출력) V 구간 [384:768]의 fMRI 프레임 평균 [257, 384]
#  정답 : V-11(v11_input.py)과 같은 식 — 질감 통계 12개(v9 tex_ob) train PCA PC1 · PC2, 범주 train 평균 뺀 값 / train 표준편차, PC1 부호 = band_hi 양의 상관
#         S2 · S4용 12 에너지 정답 E = (T − 범주 train 평균) / train σ  → PC = E @ A (A = Vt[:2]ᵀ / sdp, 정답과 정확히 같은 선형식)
#  구조 : S0 지금 Statistic Regressor(prism.AppHead 꼴: LN → 토큰마다 384→8 → 펼쳐 Linear→2 + 토큰 평균 MLP×3 → LN → Linear→2, 출력층 0 초기화)
#         S1 Region Attention Pooling(LN → 점수 Linear→1 → softmax(257) → 가중 평균 → MLP×3 → LN → Linear→2)
#         S2 Band-wise Energy Heads(S0 몸통, 출력 12 에너지 → PC는 A로 계산, 손실 = 12 에너지 MSE + PC MSE)
#         S3 S0 + category 안 짝 순위 손실(배치 안 같은 category 짝의 PC1 순서, softplus(−(p_i − p_j)·sign(y_i − y_j)), 가중 1.0)
#         S4 S1 풀링 + S2 출력(12 에너지)
#         + 릿지(V-11과 같은 커널 릿지 · 5겹 λ) 참고 행
#  고르기: 구조마다 같은 격자 lr {1e-4, 3e-4} × wd {0.01, 0.1}, train 안 범주마다 15 % 검증(V-11과 같은 rng)의 PC1 상관으로 설정 · 스텝 고름 → train 전체로 다시 학습
#  test 104개는 고르는 데 쓰지 않음. 지표: test PC1 · PC2 상관(순열 p), category 안 짝 순서 일치율(PC1), 파라미터 수. S1 · S4는 test 평균 attention [257] 저장
#  출력 <out>/v14_<sub>.json · v14_<sub>_attn.npz
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'v9', 'v5', 'sub', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--nperm', type=int, default=5000); p.add_argument('--val_frac', type=float, default=0.15); p.add_argument('--lam_rank', type=float, default=1.0)
a = p.parse_args()
dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0); torch.manual_seed(0)
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval()
for q in model.parameters(): q.requires_grad_(False)
SPL = list(model.splits); assert SPL == [384, 384, 256] and not getattr(model, 'comp_sel', False)
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
cat = lambda k: k.split('/')[0]
Z9 = np.load(a.v9); Z5 = np.load(a.v5); K9 = {str(k): i for i, k in enumerate(Z9['keys'])}; K5 = {str(k): i for i, k in enumerate(Z5['keys'])}
ok = set(K9) & set(K5); TR = [k for k in lst('train') if k in ok]; TE = [k for k in lst('test') if k in ok]; CL = sorted({cat(k) for k in TR})
# ---- 정답 (v11_input.py와 같은 식) + 12 에너지
T_all = Z9['tex_ob'].astype(np.float64); ttr = T_all[[K9[k] for k in TR]]
cmt = {c: ttr[[i for i, k in enumerate(TR) if cat(k) == c]].mean(0) for c in CL}
rt = ttr - np.stack([cmt[cat(k)] for k in TR]); sdt = rt.std(0); _, St, Vt = np.linalg.svd(rt / sdt, full_matrices=False)
BH = Z5['feat'][:, list(Z5['names']).index('band_hi')].astype(np.float64)
pc_raw = lambda ks: (T_all[[K9[k] for k in ks]] / sdt) @ Vt[:2].T
ptr = pc_raw(TR); cmp_ = {c: ptr[[i for i, k in enumerate(TR) if cat(k) == c]].mean(0) for c in CL}
def resid(ks, P): return P - np.stack([cmp_[cat(k)] for k in ks])
rtr = resid(TR, ptr); sdp = rtr.std(0)
bh_tr = np.array([BH[K5[k]] for k in TR]); bh_tr = bh_tr - np.array([np.mean([BH[K5[j]] for j in TR if cat(j) == cat(k)]) for k in TR])
sgn = np.sign(np.corrcoef(rtr[:, 0], bh_tr)[0, 1]); Vt[0] *= sgn; ptr[:, 0] *= sgn; cmp_ = {c: v * np.array([sgn, 1]) for c, v in cmp_.items()}; rtr[:, 0] *= sgn
Ytr = rtr / sdp; Yte = resid(TE, pc_raw(TE)) / sdp
Eof = lambda ks: (T_all[[K9[k] for k in ks]] - np.stack([cmt[cat(k)] for k in ks])) / sdt
Etr, Ete = Eof(TR), Eof(TE); A = Vt[:2].T / sdp                                      # [12, 2]
assert np.allclose(Etr @ A, Ytr, atol=1e-6) and np.allclose(Ete @ A, Yte, atol=1e-6), 'E @ A ≠ 정답 PC'
CTR = np.array([cat(k) for k in TR]); CTE = np.array([cat(k) for k in TE])
val = np.zeros(len(TR), bool); fold = np.zeros(len(TR), int)
for c in CL:
    ii = np.array([i for i, k in enumerate(TR) if cat(k) == c]); val[rng.choice(ii, max(1, int(round(len(ii) * a.val_frac))), replace=False)] = True
    fold[rng.permutation(ii)] = np.arange(len(ii)) % 5
fit_i, val_i = np.where(~val)[0], np.where(val)[0]
print(f'{a.sub}: train {len(TR)} (학습 {len(fit_i)} · 검증 {len(val_i)}) · test {len(TE)}', flush=True)
# ---- 특징: Mixed Features V 구간, 프레임 평균 [N, 257, 384]
raw = lambda keys: torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, a.sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys]))
si = SUBS.index(a.sub); CAP = {}
class _Stop(Exception): pass
def _hook(m, i, o): CAP['mixed'] = o; raise _Stop
hk = model.shared.register_forward_hook(_hook)
@torch.no_grad()
def feats(keys):
    mx = []
    for i in range(0, len(keys), 16):
        x = raw(keys[i:i + 16]).to(dev); sj = torch.full((len(x),), si, dtype=torch.long, device=dev); fi = torch.tensor(FRAMES, device=dev).expand(len(x), -1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            try: model(x, fi, sj)
            except _Stop: pass
        mx.append(CAP.pop('mixed').float().mean(1)[..., SPL[0]:SPL[0] + SPL[1]].half())
    return torch.cat(mx)
Xtr = feats(TR); Xte = feats(TE); hk.remove(); del model; torch.cuda.empty_cache()
print(f'V 특징 {tuple(Xtr.shape)} · {time.time() - t0:.0f}s', flush=True)
# ---- 지표
def colcorr(P, T):
    P = P - P.mean(0); T = T - T.mean(0); return (P * T).sum(0) / (np.sqrt((P ** 2).sum(0) * (T ** 2).sum(0)) + 1e-12)
PERM = np.stack([rng.permutation(len(TE)) for _ in range(a.nperm)])
PI, PJ = np.array([(i, j) for i in range(len(TE)) for j in range(i + 1, len(TE)) if CTE[i] == CTE[j]]).T
def test_score(P):
    r = colcorr(P, Yte); out = {}
    for d, nm in enumerate(('PC1', 'PC2')):
        y = (Yte[:, d] - Yte[:, d].mean()) / Yte[:, d].std(); q = P[:, d]; q = (q - q.mean()) / (q.std() + 1e-12)
        nul = (q[PERM] * y).mean(1); out[nm] = [round(float(r[d]), 4), round(float(((nul >= r[d]).sum() + 1) / (a.nperm + 1)), 5)]
    dy = Yte[PI, 0] - Yte[PJ, 0]; dp = P[PI, 0] - P[PJ, 0]; m = dy != 0
    out['pair_order'] = round(float((np.sign(dy[m]) == np.sign(dp[m])).mean()), 4); out['n_pairs'] = int(m.sum())
    return out
# ---- 구조
def mlp(d, o, h=256): return nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.LayerNorm(h), nn.Linear(h, o))
class Readout(nn.Module):   # S0 · S2 · S3 몸통 = prism.AppHead (출력 폭만 o)
    def __init__(self, d=384, o=2, r=8, n_tok=257):
        super().__init__(); self.n = nn.LayerNorm(d); self.red = nn.Linear(d, r); self.lin = nn.Linear(n_tok * r, o); self.mlp = mlp(d, o)
        for m in (self.lin, self.mlp[-1]): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, x):
        x = self.n(x.float()); return self.lin(self.red(x).flatten(1)) + self.mlp(x.mean(1)), None
class AttnPool(nn.Module):  # S1 · S4
    def __init__(self, d=384, o=2):
        super().__init__(); self.n = nn.LayerNorm(d); self.score = nn.Linear(d, 1); self.mlp = mlp(d, o); nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
    def forward(self, x):
        x = self.n(x.float()); w = torch.softmax(self.score(x).squeeze(-1), -1); return self.mlp((w[..., None] * x).sum(1)), w
ARCH = {'S0': (Readout, 2, False), 'S1': (AttnPool, 2, False), 'S2': (Readout, 12, False), 'S3': (Readout, 2, True), 'S4': (AttnPool, 12, False)}
At = torch.as_tensor(A, dtype=torch.float32, device=dev)
Ytr_t = torch.as_tensor(Ytr, dtype=torch.float32, device=dev); Etr_t = torch.as_tensor(Etr, dtype=torch.float32, device=dev); CTR_t = torch.as_tensor(np.searchsorted(CL, CTR), device=dev)
def to_pc(out, o): return out @ At if o == 12 else out
def rank_loss(p1, y1, c):
    same = (c[:, None] == c[None]) & torch.triu(torch.ones(len(c), len(c), dtype=torch.bool, device=c.device), 1); dy = (y1[:, None] - y1[None]); same &= dy != 0
    if not same.any(): return p1.sum() * 0
    return F.softplus(-(p1[:, None] - p1[None])[same] * torch.sign(dy[same])).mean()
GRID = [dict(lr=lr, wd=wd) for lr in (1e-4, 3e-4) for wd in (0.01, 0.1)]
def train(name, rows, cfg, steps=None, eval_rows=None):
    cls, o, rk = ARCH[name]; torch.manual_seed(0); net = cls(384, o).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    rows_t = torch.as_tensor(rows, device=dev); n = len(rows); bs = 128; best, best_s, best_state, MAX, PAT, step = -9, 0, None, steps or 4000, 500, 0
    while step < MAX:
        perm = rows_t[torch.randperm(n, device=dev)]
        for bb in range(0, n, bs):
            j = perm[bb:bb + bs]; out, _ = net(Xtr[j]); pc = to_pc(out, o)
            loss = ((pc - Ytr_t[j]) ** 2).mean()
            if o == 12: loss = loss + ((out - Etr_t[j]) ** 2).mean()
            if rk: loss = loss + a.lam_rank * rank_loss(pc[:, 0], Ytr_t[j, 0], CTR_t[j])
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if eval_rows is not None and step % 25 == 0:
                r = colcorr(predict(net, o, Xtr[eval_rows])[0], Ytr[eval_rows])
                if r[0] > best: best, best_s, best_state = float(r[0]), step, {k: v.clone() for k, v in net.state_dict().items()}
            if step >= MAX or (steps is None and step - best_s > PAT and step > 500): break
        if steps is None and step - best_s > PAT and step > 500: break
    if best_state is not None and steps is None: net.load_state_dict(best_state)
    return net, best_s
@torch.no_grad()
def predict(net, o, X):
    net.eval(); P, W = [], []
    for i in range(0, len(X), 256):
        out, w = net(X[i:i + 256]); P.append(to_pc(out, o).cpu()); W.append(w.cpu() if w is not None else None)
    net.train(); return torch.cat(P).numpy(), (torch.cat(W).numpy() if W[0] is not None else None)
R = {'sub': a.sub, 'n_fit': len(fit_i), 'n_val': len(val_i), 'n_test': len(TE), 'lam_rank': a.lam_rank, 'grid': GRID, 'arch': {}}; ATT = {}
# ① 릿지 (V-11과 같은 커널 릿지 · 5겹 λ, 참고 행)
def prep(rows):
    f = Xtr[rows].float().flatten(1); mf = f.mean(0, keepdim=True); f -= mf
    ev, U = torch.linalg.eigh((f @ f.t()).double()); keep = ev > ev.max() * 1e-8; U, ev = U[:, keep].float(), ev[keep].float()
    B = (f.t() @ U) / ev.sqrt(); z = f @ B; sz = z.std(); del f
    return lambda X: (X.float().flatten(1) - mf) @ B / sz
def ridge(rows, lam, Xq):
    tf = prep(rows); xf = tf(Xtr[rows]); q = tf(Xq); K = (xf @ xf.t()).double(); Kq = (q @ xf.t()).double(); y = torch.as_tensor(Ytr[rows], dtype=torch.float64, device=dev)
    return (Kq @ torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(len(K), device=dev, dtype=torch.float64), y)).cpu().numpy()
cv = {}
for lam in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
    P = np.zeros_like(Ytr)
    for f_ in range(5): P[fold == f_] = ridge(np.where(fold != f_)[0], lam, Xtr[np.where(fold == f_)[0]])
    cv[f'{lam:g}'] = round(float(np.mean([colcorr(P[fold == f_], Ytr[fold == f_])[0] for f_ in range(5)])), 4)
lam = float(max(cv, key=cv.get)); R['ridge'] = {'cv_PC1': cv, 'lam': lam, 'test': test_score(ridge(np.arange(len(TR)), lam, Xte))}
print(f'  릿지 λ {lam:g} → test {R["ridge"]["test"]} · {time.time() - t0:.0f}s', flush=True)
# ② 구조 S0 ~ S4
for name in ARCH:
    o = ARCH[name][1]; hv = []
    for cfg in GRID:
        net, bs_ = train(name, fit_i, cfg, eval_rows=val_i); rv = colcorr(predict(net, o, Xtr[val_i])[0], Ytr[val_i])
        hv.append({**cfg, 'val_PC1': round(float(rv[0]), 4), 'val_PC2': round(float(rv[1]), 4), 'best_step': bs_})
    cb = max(range(len(hv)), key=lambda i: hv[i]['val_PC1']); st = max(100, int(hv[cb]['best_step'] * len(TR) / len(fit_i)))
    net, _ = train(name, np.arange(len(TR)), GRID[cb], steps=st); P, W = predict(net, o, Xte)
    R['arch'][name] = {'configs': hv, 'chosen': GRID[cb], 'final_steps': st, 'n_params': int(sum(q.numel() for q in net.parameters())), 'test': test_score(P)}
    if W is not None: ATT[name] = W.mean(0)
    print(f'  {name} 고른 설정 {GRID[cb]} (검증 PC1 {hv[cb]["val_PC1"]}, {st} 스텝) → test {R["arch"][name]["test"]} · 파라미터 {R["arch"][name]["n_params"]:,} · {time.time() - t0:.0f}s', flush=True)
s = a.sub.replace('sub-000', 's0'); json.dump(R, open(f'{a.out}/v14_{s}.json', 'w'), ensure_ascii=False, indent=1)
np.savez(f'{a.out}/v14_{s}_attn.npz', **ATT)
print(f'V14_DONE {s} · {time.time() - t0:.0f}s', flush=True)
