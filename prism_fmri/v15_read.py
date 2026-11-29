# -*- coding: utf-8 -*-
# 11-30 V-15: 읽기 구조를 7명 공유 몸통 + 피험자별 입력층으로 (V-14와 같은 특징 · 정답 · 분할 · 평가, 생성 없음)
#  특징: 고정 기존 Ours(ausvp) Mixed Features V 구간 [384:768] 프레임 평균 [257, 384], 피험자마다 뽑아 7명 train을 모음(1,300 × 7)
#  정답: V-14와 같음(물체 값이라 피험자 무관) — 질감 PC1 · PC2(범주 평균 뺌 · train σ), 12 에너지 E, PC = E @ A
#  구조: 피험자별 입력층(LN + Linear 384→384, 단위 행렬로 초기화) → 공유 몸통
#        H0 = S0 몸통(Linear Readout + Residual Refiner) · H1 = S1 Attention Pooling · H2 = S2 대역별 에너지 · H3 = H0 + 짝 순위 손실 · H4 = H2 + 짝 순위 손실
#  고르기: 같은 격자 lr {1e-4, 3e-4} × wd {0.01, 0.1}, 검증 = 피험자마다 V-14와 같은 15 % (물체 분할은 피험자 공통), 검증 PC1 상관 7명 평균으로 설정 · 스텝 고름 → train 전체로 다시 학습
#  짝 순위 손실은 같은 피험자 · 같은 category 짝만. test는 피험자별로 재서 7명 평균
#  출력 <out>/v15.json · v15_attn.npz (H1 피험자별 test 평균 attention [7, 257])
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'v9', 'v5', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--subs', default='sub-0001,sub-0002,sub-0003,sub-0005,sub-0006,sub-0007,sub-0008')
p.add_argument('--export', default='')   # 11-30 V-17: 'H3:lr:wd:steps' → 고르기 없이 그 설정으로 test 예측 + train 5겹 OOF μ · σ를 피험자별 json으로
p.add_argument('--archs', default='H0,H1,H2,H3,H4'); p.add_argument('--tag', default='v15')   # 11-30 V-16: L0 · L0r (공유 선형 기준), 출력 이름
p.add_argument('--nperm', type=int, default=5000); p.add_argument('--val_frac', type=float, default=0.15); p.add_argument('--lam_rank', type=float, default=1.0)
a = p.parse_args()
dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0); torch.manual_seed(0)
SB = a.subs.split(','); NS = len(SB)
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval()
for q in model.parameters(): q.requires_grad_(False)
SPL = list(model.splits); assert SPL == [384, 384, 256]
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
cat = lambda k: k.split('/')[0]
Z9 = np.load(a.v9); Z5 = np.load(a.v5); K9 = {str(k): i for i, k in enumerate(Z9['keys'])}; K5 = {str(k): i for i, k in enumerate(Z5['keys'])}
ok = set(K9) & set(K5); TR = [k for k in lst('train') if k in ok]; TE = [k for k in lst('test') if k in ok]; CL = sorted({cat(k) for k in TR})
# ---- 정답 (v14_read.py와 같음)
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
Etr = Eof(TR); A = Vt[:2].T / sdp; assert np.allclose(Etr @ A, Ytr, atol=1e-6)
CTR = np.array([cat(k) for k in TR]); CTE = np.array([cat(k) for k in TE])
val = np.zeros(len(TR), bool); fold = np.zeros(len(TR), int)
for c in CL:
    ii = np.array([i for i, k in enumerate(TR) if cat(k) == c]); val[rng.choice(ii, max(1, int(round(len(ii) * a.val_frac))), replace=False)] = True
    fold[rng.permutation(ii)] = np.arange(len(ii)) % 5   # V-14 · V-13과 같은 5겹 (rng 순서 같음)
# ---- 특징 (피험자마다)
CAP = {}
class _Stop(Exception): pass
def _hook(m, i, o): CAP['mixed'] = o; raise _Stop
hk = model.shared.register_forward_hook(_hook)
@torch.no_grad()
def feats(sub, keys):
    si = SUBS.index(sub); mx = []
    for i in range(0, len(keys), 16):
        x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys[i:i + 16]])).to(dev)
        sj = torch.full((len(x),), si, dtype=torch.long, device=dev); fi = torch.tensor(FRAMES, device=dev).expand(len(x), -1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            try: model(x, fi, sj)
            except _Stop: pass
        mx.append(CAP.pop('mixed').float().mean(1)[..., 384:768].half())
    return torch.cat(mx)
XTR = torch.stack([feats(s, TR) for s in SB]); XTE = torch.stack([feats(s, TE) for s in SB])   # [7, N, 257, 384]
hk.remove(); del model; torch.cuda.empty_cache(); NT = len(TR)
print(f'특징 train {tuple(XTR.shape)} · test {tuple(XTE.shape)} · {time.time() - t0:.0f}s', flush=True)
# ---- 지표 (피험자별)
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
    out['pair_order'] = round(float((np.sign(dy[m]) == np.sign(dp[m])).mean()), 4); return out
# ---- 구조
def mlp(d, o, h=256): return nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.LayerNorm(h), nn.Linear(h, o))
class Readout(nn.Module):
    def __init__(self, d=384, o=2, r=8, n_tok=257):
        super().__init__(); self.n = nn.LayerNorm(d); self.red = nn.Linear(d, r); self.lin = nn.Linear(n_tok * r, o); self.mlp = mlp(d, o)
        for m in (self.lin, self.mlp[-1]): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, x):
        x = self.n(x); return self.lin(self.red(x).flatten(1)) + self.mlp(x.mean(1)), None
class LinReadout(nn.Module):   # 11-30 V-16 L0: Linear Readout만 (LN → 토큰마다 384→8 → 펼쳐 Linear→o, Residual Refiner · 비선형 없음)
    def __init__(self, d=384, o=2, r=8, n_tok=257):
        super().__init__(); self.n = nn.LayerNorm(d); self.red = nn.Linear(d, r); self.lin = nn.Linear(n_tok * r, o); nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)
    def forward(self, x):
        return self.lin(self.red(self.n(x)).flatten(1)), None
class AttnPool(nn.Module):
    def __init__(self, d=384, o=2):
        super().__init__(); self.n = nn.LayerNorm(d); self.score = nn.Linear(d, 1); self.mlp = mlp(d, o); nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
    def forward(self, x):
        x = self.n(x); w = torch.softmax(self.score(x).squeeze(-1), -1); return self.mlp((w[..., None] * x).sum(1)), w
class Shared(nn.Module):   # 피험자별 입력층(LN + Linear 384→384, 단위 행렬 초기화) → 공유 몸통
    def __init__(self, body, o):
        super().__init__(); self.inn = nn.ModuleList([nn.LayerNorm(384) for _ in range(NS)]); self.inl = nn.ModuleList([nn.Linear(384, 384) for _ in range(NS)])
        for l in self.inl: nn.init.eye_(l.weight); nn.init.zeros_(l.bias)
        self.body = body(384, o)
    def forward(self, x, s):
        h = torch.empty_like(x, dtype=torch.float32)
        for k in s.unique().tolist():
            m = s == k; h[m] = self.inl[k](self.inn[k](x[m].float()))
        return self.body(h)
ARCH = {'H0': (Readout, 2, False), 'H1': (AttnPool, 2, False), 'H2': (Readout, 12, False), 'H3': (Readout, 2, True), 'H4': (Readout, 12, True), 'L0': (LinReadout, 2, False), 'L0r': (LinReadout, 2, True)}
ARCH = {k: ARCH[k] for k in a.archs.split(',')}
At = torch.as_tensor(A, dtype=torch.float32, device=dev)
Ytr_t = torch.as_tensor(Ytr, dtype=torch.float32, device=dev); Etr_t = torch.as_tensor(Etr, dtype=torch.float32, device=dev); CTR_t = torch.as_tensor(np.searchsorted(CL, CTR), device=dev)
to_pc = lambda out, o: out @ At if o == 12 else out
def rank_loss(p1, y1, c, s):
    same = (c[:, None] == c[None]) & (s[:, None] == s[None]) & torch.triu(torch.ones(len(c), len(c), dtype=torch.bool, device=c.device), 1); dy = y1[:, None] - y1[None]; same &= dy != 0
    if not same.any(): return p1.sum() * 0
    return F.softplus(-(p1[:, None] - p1[None])[same] * torch.sign(dy[same])).mean()
GRID = [dict(lr=lr, wd=wd) for lr in (1e-4, 3e-4) for wd in (0.01, 0.1)]
@torch.no_grad()
def predict(net, o, X, s):   # X [N, 257, 384] 한 피험자
    net.eval(); P, W = [], []; sv = torch.full((256,), s, device=dev)
    for i in range(0, len(X), 256):
        xb = X[i:i + 256]; out, w = net(xb, sv[:len(xb)]); P.append(to_pc(out, o).cpu()); W.append(w.cpu() if w is not None else None)
    net.train(); return torch.cat(P).numpy(), (torch.cat(W).numpy() if W[0] is not None else None)
def val_score(net, o, rows):
    return float(np.mean([colcorr(predict(net, o, XTR[s, rows], s)[0], Ytr[rows])[0] for s in range(NS)]))
def train(name, rows, cfg, steps=None, eval_rows=None):
    cls, o, rk = ARCH[name]; torch.manual_seed(0); net = Shared(cls, o).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    S_ = torch.arange(NS, device=dev).repeat_interleave(len(rows)); R_ = torch.as_tensor(rows, device=dev).repeat(NS); n = len(S_); bs = 128
    best, best_s, best_state, MAX, PAT, step = -9, 0, None, steps or 8000, 1000, 0
    while step < MAX:
        perm = torch.randperm(n, device=dev)
        for bb in range(0, n, bs):
            j = perm[bb:bb + bs]; sj, rj = S_[j], R_[j]; out, _ = net(XTR[sj, rj], sj); pc = to_pc(out, o)
            loss = ((pc - Ytr_t[rj]) ** 2).mean()
            if o == 12: loss = loss + ((out - Etr_t[rj]) ** 2).mean()
            if rk: loss = loss + a.lam_rank * rank_loss(pc[:, 0], Ytr_t[rj, 0], CTR_t[rj], sj)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if eval_rows is not None and step % 50 == 0:
                r = val_score(net, o, eval_rows)
                if r > best: best, best_s, best_state = r, step, {k: v.clone() for k, v in net.state_dict().items()}
            if step >= MAX or (steps is None and step - best_s > PAT and step > 1000): break
        if steps is None and step - best_s > PAT and step > 1000: break
    if best_state is not None and steps is None: net.load_state_dict(best_state)
    return net, best_s, best
fit_i, val_i = np.where(~val)[0], np.where(val)[0]
if a.export:                                                                          # 11-30 V-17: H3 예측값 내보내기 (고르기 없음)
    nm, lr_, wd_, st_ = a.export.split(':'); cfg = dict(lr=float(lr_), wd=float(wd_)); st_ = int(st_); o = ARCH[nm][1]; ARCH = {nm: ARCH[nm]}
    net, _, _ = train(nm, np.arange(NT), cfg, steps=st_); TP = [predict(net, o, XTE[s], s)[0] for s in range(NS)]
    OOF = np.zeros((NS, NT, 2)); sf = max(100, int(round(st_ * 0.8)))                    # 4겹 학습: 데이터 4/5 → 스텝도 4/5
    for f_ in range(5):
        tr_, va_ = np.where(fold != f_)[0], np.where(fold == f_)[0]; nf, _, _ = train(nm, tr_, cfg, steps=sf)
        for s in range(NS): OOF[s, va_] = predict(nf, o, XTR[s, va_], s)[0]
        print(f'  OOF 겹 {f_} · {time.time() - t0:.0f}s', flush=True)
    for s in range(NS):
        sn = SB[s].replace('sub-000', 's0'); te = test_score(TP[s]); oc = colcorr(OOF[s], Ytr)
        mu, sd = OOF[s].mean(0), OOF[s].std(0); z = (TP[s] - mu) / sd
        J = {'what': 'V-17: H3(피험자별 입력층 + 공유 Linear Readout · Residual Refiner + 짝 순위 손실) 질감 PC1 · PC2 예측, 7명 train 공유 학습 (v15_read.py --export)',
             'sub': SB[s], 'arch': nm, 'cfg': cfg, 'steps': st_, 'oof_steps': sf, 'feature': '고정 기존 Ours(ausvp) Mixed Features [384:768] 프레임 평균 [257, 384]',
             'target': 'V-10 · V-13과 같은 질감 PC1 · PC2 (category train 평균 뺀 값 / train σ, PC1 부호 = band_hi 양)',
             'standardize': 'z = (pred − oof_mu) / oof_sd, oof = train 1,300 범주별 5겹(V-13과 같은 겹) out-of-fold 예측',
             'oof_mu': [round(float(v), 5) for v in mu], 'oof_sd': [round(float(v), 5) for v in sd], 'oof_corr': [round(float(v), 4) for v in oc],
             'test': te, 'test_pred_sd': [round(float(v), 4) for v in TP[s].std(0)], 'test_z_sd': [round(float(v), 4) for v in z.std(0)],
             'pred': {k.split('/')[-1]: [round(float(v), 5) for v in TP[s][i]] for i, k in enumerate(TE)}}
        json.dump(J, open(f'{a.out}/h3_pred_{sn}.json', 'w'), ensure_ascii=False, indent=1)
        print(f'{sn}: test PC1 {te["PC1"][0]} · PC2 {te["PC2"][0]} | OOF 상관 {oc.round(4).tolist()} · μ {mu.round(3).tolist()} σ {sd.round(3).tolist()} → test z σ {z.std(0).round(3).tolist()}', flush=True)
    print(f'V17_EXPORT_DONE · {time.time() - t0:.0f}s', flush=True); sys.exit()
R = {'subs': SB, 'n_fit': len(fit_i), 'n_val': len(val_i), 'n_test': len(TE), 'lam_rank': a.lam_rank, 'grid': GRID, 'arch': {}}; ATT = {}
for name in ARCH:
    o = ARCH[name][1]; hv = []
    for cfg in GRID:
        net, bs_, bv = train(name, fit_i, cfg, eval_rows=val_i); hv.append({**cfg, 'val_PC1': round(bv, 4), 'best_step': bs_})
        print(f'  {name} {cfg} 검증 PC1 {bv:.4f} @ {bs_} · {time.time() - t0:.0f}s', flush=True)
    cb = max(range(len(hv)), key=lambda i: hv[i]['val_PC1']); st = max(200, int(hv[cb]['best_step'] * NT / len(fit_i)))
    net, _, _ = train(name, np.arange(NT), GRID[cb], steps=st)
    per = {}; W = []
    for s in range(NS):
        P, w = predict(net, o, XTE[s], s); per[SB[s]] = test_score(P)
        if w is not None: W.append(w.mean(0))
    if W: ATT[name] = np.stack(W)
    m1 = np.mean([per[s]['PC1'][0] for s in SB]); mo = np.mean([per[s]['pair_order'] for s in SB])
    R['arch'][name] = {'configs': hv, 'chosen': GRID[cb], 'final_steps': st, 'n_params': int(sum(q.numel() for q in net.parameters())),
                       'n_params_body': int(sum(q.numel() for q in net.body.parameters())), 'test': per, 'mean_PC1': round(float(m1), 4), 'mean_pair_order': round(float(mo), 4)}
    print(f'{name} 고른 설정 {GRID[cb]} ({st} 스텝) → 7명 PC1 {m1:.4f} · 순서 {mo:.4f} | ' + ' '.join(f'{s[-2:]}:{per[s]["PC1"][0]:.3f}' for s in SB) + f' · {time.time() - t0:.0f}s', flush=True)
json.dump(R, open(f'{a.out}/{a.tag}.json', 'w'), ensure_ascii=False, indent=1); np.savez(f'{a.out}/{a.tag}_attn.npz', **ATT)
print(f'V15_DONE · {time.time() - t0:.0f}s', flush=True)
