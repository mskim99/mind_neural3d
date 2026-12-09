# G-19p A안 (기존 P-10 조건부 개발 결과): 피험자 코드 z_s로 FiLM 변조한 공유 형상 머리 — 7명 같이 학습, 개별 물체 GT 3D 임베딩을 "예측 범주 평균 b"보다 가깝게 맞히나
#  x (몸통 1,024, fold 학습 UID로 피험자별 표준화) → Linear 1,024→128 → u → (1 + a)⊙u + d → GELU → Linear 128→1,024 → r ;  (a, d) = Linear(z_s 256 → 256) 0 초기화
#  ê = N(b + r) (λ는 r의 크기와 같은 자유도라 1로 둠), b = 그 피험자 P-10 Semantic 예측 범주의 학습 UID y 평균(정규화)
#  손실 1 − cos(ê, y) + η · softplus((cos(ê, y_j) − cos(ê, y)) / 0.1), y_j = 같은 실제 범주 다른 학습 UID(무작위)
#  분할 G-19g와 같음(범주 층화 5겹 seed 0, 같은 UID는 7명 모두 같은 fold). η · 가중치 감쇠 · step 수는 안쪽 5겹(seed 1)으로
#  조건: ① 공유(FiLM 없이 따로 학습) ② 자기 코드 ③ 타인(순환 donor + 6명 교환 평균) ④ 다른 6명 평균 코드 ⑤ 변조 끔 / 대조: η = 0 · r 섞기(같은 예측 범주 안) · 물체 무관 자기 평균 코드
# 사용: python g19p_train.py --feat <prism_g19p/feat> --out <prism_g19p>
import os, json, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
p = argparse.ArgumentParser(); p.add_argument('--feat', required=True); p.add_argument('--out', required=True); p.add_argument('--steps', type=int, default=800); p.add_argument('--dev', default='cuda'); p.add_argument('--zero_out', type=int, default=0); a = p.parse_args()   # zero_out 1: 마지막 층 0 초기화 → 시작 ê = b (판 2)
W = '/home/oem/jhj/MinD-3D++'; DEV = a.dev; torch.manual_seed(0)
SUBS = ['sub-0001', 'sub-0002', 'sub-0003', 'sub-0005', 'sub-0006', 'sub-0007', 'sub-0008']; NS = len(SUBS)
Z = np.load(f'{W}/prism_g19/in/gt_emb_train.npz'); zn = [str(x).split('/')[-1] for x in Z['name']]; zi = {u: i for i, u in enumerate(zn)}
zok = Z['ok'].astype(bool) if 'ok' in Z else np.ones(len(zn), bool); E = Z['emb'].astype(np.float32); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
D = {s: np.load(f'{a.feat}/{s}.npz') for s in SUBS}; names = [str(x).split('/')[-1] for x in D[SUBS[0]]['name']]; cats_all = [str(x).split('/')[0] for x in D[SUBS[0]]['name']]
keep = [i for i, u in enumerate(names) if zok[zi[u]]]; U = [names[i] for i in keep]; n = len(U)
X = np.stack([D[s]['x'][keep] for s in SUBS]).astype(np.float32)          # [S, n, 1024]
ZS = np.stack([D[s]['z'][keep] for s in SUBS]).astype(np.float32)         # [S, n, 256]
PC = np.stack([D[s]['cls_pred'][keep] for s in SUBS])                      # [S, n] 예측 범주
Y = np.stack([E[zi[u]] for u in U]); CT = np.array([cats_all[i] for i in keep]); CATS = sorted(set(CT))
def strat_folds(cats, k=5, seed=0):
    r = np.random.default_rng(seed); f = np.zeros(len(cats), int)
    for c in np.unique(cats): ii = np.where(cats == c)[0]; r.shuffle(ii); f[ii] = np.arange(len(ii)) % k
    return f
FOLD = strat_folds(CT); N_ = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)
DONOR = [(i + 1) % NS for i in range(NS)]   # 1 → 2 → 3 → 5 → 6 → 7 → 8 → 1
class Head(nn.Module):
    def __init__(s, film=True):
        super().__init__(); s.l1 = nn.Linear(1024, 128); s.l2 = nn.Linear(128, 1024); s.film = film
        s.fm = nn.Linear(256, 256); nn.init.zeros_(s.fm.weight); nn.init.zeros_(s.fm.bias)
        if a.zero_out: nn.init.zeros_(s.l2.weight); nn.init.zeros_(s.l2.bias)
    def forward(s, x, z, film_on=True):
        u = s.l1(x)
        if s.film and film_on: ad = s.fm(z); u = (1 + ad[:, :128]) * u + ad[:, 128:]
        return s.l2(F.gelu(u))
def prep(tr):
    """학습 UID tr: 피험자별 표준화 통계 · 범주 평균"""
    mu = X[:, tr].mean(1, keepdims=True); sd = X[:, tr].std(1, keepdims=True) + 1e-6
    cm = {c: N_(Y[tr][CT[tr] == c].mean(0)) for c in CATS if (CT[tr] == c).any()}; fb = N_(Y[tr].mean(0))
    B = np.stack([[cm.get(c, fb) for c in PC[s]] for s in range(NS)]).astype(np.float32)   # [S, n, 1024] 피험자 예측 범주 평균
    return (X - mu) / sd, B
def tt(v): return torch.as_tensor(v, device=DEV)
def train(Xs, B, tr, film, eta, wd, steps, seed=0, evals=None):
    """tr 물체 × 7명으로 전체 배치 학습. evals = (물체 인덱스) 주어지면 10 step마다 평균 cos(자기 코드) 기록 → step 고르기"""
    torch.manual_seed(seed); m = Head(film).to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd)
    xs = tt(Xs[:, tr].reshape(-1, 1024)); zs = tt(ZS[:, tr].reshape(-1, 256)); bs = tt(B[:, tr].reshape(-1, 1024)); ys = tt(np.tile(Y[tr], (NS, 1)))
    rng = np.random.default_rng(seed); ntr = len(tr); hist = []
    cid = np.array([CATS.index(c) for c in CT[tr]]); order = np.argsort(cid, kind='stable'); cnt = np.bincount(cid, minlength=len(CATS)); st0 = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    rc = np.tile(cid, NS)   # 행마다 실제 범주
    if evals is not None: xe = tt(Xs[:, evals].reshape(-1, 1024)); ze = tt(ZS[:, evals].reshape(-1, 256)); be = tt(B[:, evals].reshape(-1, 1024)); ye = tt(np.tile(Y[evals], (NS, 1)))
    for st in range(steps):
        m.train(); e = F.normalize(bs + m(xs, zs), dim=-1); ci = (e * ys).sum(-1); loss = (1 - ci).mean()
        if eta > 0:
            j = order[st0[rc] + (rng.random(len(rc)) * cnt[rc]).astype(int)]  # 같은 실제 범주 무작위 학습 UID(자기면 아래에서 뺌)
            same = j == np.tile(np.arange(ntr), NS); yj = ys[torch.as_tensor(j, device=DEV)]
            rk = F.softplus(((e * yj).sum(-1) - ci) / 0.1); rk = rk * tt(~same).float(); loss = loss + eta * rk.mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if evals is not None and (st + 1) % 10 == 0:
            m.eval()
            with torch.no_grad(): hist.append(float((F.normalize(be + m(xe, ze), dim=-1) * ye).sum(-1).mean()))
    return m, hist
GRID = [(eta, wd) for eta in (0.1, 0.3) for wd in (1e-4, 1e-2)]
def select(tr, film, grid):
    fi = strat_folds(CT[tr], seed=1); sc = {}
    for eta, wd in grid:
        H = []
        for k in range(5):
            itr, ite = tr[fi != k], tr[fi == k]; Xs, B = prep(itr); _, h = train(Xs, B, itr, film, eta, wd, a.steps, evals=ite); H.append(h)
        H = np.mean(H, 0); sc[(eta, wd)] = (float(H.max()), int((H.argmax() + 1) * 10))
    best = max(sc, key=lambda g: sc[g][0]); return {'eta': best[0], 'wd': best[1], 'steps': sc[best][1], 'inner_cos': sc[best][0], 'grid': {f'{k[0]}|{k[1]}': v for k, v in sc.items()}}
cos = lambda e, y: (e * y).sum(-1)
COND = ['b', 'c1_shared', 'c2_own', 'c3_donor', 'c3_swapavg', 'c4_mean6', 'c5_off', 'ctl_eta0', 'ctl_rshuf', 'ctl_subjconst']
C = {k: np.zeros((NS, n)) for k in COND}; EH = {k: np.zeros((NS, n, 1024), np.float16) for k in ('b', 'c2_own', 'c1_shared')}; SEL = []; rng = np.random.default_rng(0)
for k in range(5):
    tr, te = np.where(FOLD != k)[0], np.where(FOLD == k)[0]
    s2 = select(tr, True, GRID); s1 = select(tr, False, GRID); s0 = select(tr, True, [(0, 1e-4), (0, 1e-2)]); SEL.append({'own': s2, 'shared': s1, 'eta0': s0}); print('fold', k, json.dumps(SEL[-1]), flush=True)
    Xs, B = prep(tr)
    m2, _ = train(Xs, B, tr, True, s2['eta'], s2['wd'], s2['steps']); m1, _ = train(Xs, B, tr, False, s1['eta'], s1['wd'], s1['steps']); m0, _ = train(Xs, B, tr, True, 0, s0['wd'], s0['steps'])
    m2.eval(); m1.eval(); m0.eval(); y = Y[te]
    zconst = ZS[:, tr].mean(1)   # 물체 무관 자기 평균 코드 [S, 256]
    with torch.no_grad():
        for s in range(NS):
            xe, be = tt(Xs[s, te]), B[s, te]; pr = lambda m, z, on=True: m(xe, tt(z), on).cpu().numpy()
            C['b'][s, te] = cos(N_(be), y); EH['b'][s, te] = N_(be)
            r2 = pr(m2, ZS[s, te]); e2 = N_(be + r2); C['c2_own'][s, te] = cos(e2, y); EH['c2_own'][s, te] = e2
            e1 = N_(be + pr(m1, ZS[s, te], False)); C['c1_shared'][s, te] = cos(e1, y); EH['c1_shared'][s, te] = e1
            C['c3_donor'][s, te] = cos(N_(be + pr(m2, ZS[DONOR[s], te])), y)
            C['c3_swapavg'][s, te] = np.mean([cos(N_(be + pr(m2, ZS[o, te])), y) for o in range(NS) if o != s], 0)
            C['c4_mean6'][s, te] = cos(N_(be + pr(m2, ZS[[o for o in range(NS) if o != s]][:, te].mean(0))), y)
            C['c5_off'][s, te] = cos(N_(be + pr(m2, ZS[s, te], False)), y)
            C['ctl_eta0'][s, te] = cos(N_(be + pr(m0, ZS[s, te])), y)
            C['ctl_subjconst'][s, te] = cos(N_(be + pr(m2, np.repeat(zconst[s][None], len(te), 0))), y)
            sh = r2.copy(); pcs = PC[s, te]
            for c in np.unique(pcs):
                ii = np.where(pcs == c)[0]
                if len(ii) > 1: sh[ii] = r2[rng.permutation(ii)]
            C['ctl_rshuf'][s, te] = cos(N_(be + sh), y)
    np.savez(f'{a.out}/cos_partial.npz', **C, FOLD=FOLD, done=k)
np.savez(f'{a.out}/cos_all.npz', **C, FOLD=FOLD, CT=CT, PC=PC, U=np.array(U)); np.savez(f'{a.out}/ehat.npz', **EH, Y=Y.astype(np.float16)); json.dump(SEL, open(f'{a.out}/select.json', 'w'), indent=1); print('G19P_TRAIN_DONE', flush=True)
