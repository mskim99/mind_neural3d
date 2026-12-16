# MS-1 ⓪ (12-11 총괄 인계, 사용자 확인 00:21): 촬영 회차(실행 파일 1 ~ 32)를 통제하면 13범주 해독이 오르나 — 학습 · 생성 없음, S-4 특징 재사용
#  특징 = 원시 피질(유효 화소 31,141) · 얼린 ViT(S-4가 train 교차검증으로 고른 층 · 풀링) · 지금 Semantic 특징(768)
#  (a) 회차 × 범주 구성  (b) 같은 범주 다른 물체: 같은 회차 대 다른 회차 유사도 초과 + 범주 안 회차표 순열
#  (c) 회차 안 순서(회차마다 중심화한 줄 위치) — 회차를 통째로 빼는 커널 릿지 판독 + 회차 안 순열, 같은 회차 쌍의 유사도 대 위치 거리
#  (e) test npy가 두 제시 중 어느 반응인지 — 같은 회차 초과 유사도를 첫째 · 둘째 회차에 대해 따로 잼(학습 물체 기준값과 비교)
#  (d) 정규화 {무처리, 회차 평균 제거, 회차 평균 · 표준편차} × 특징 3 × L2 로지스틱 13범주. 설정(k · C)은 회차를 통째로 빼는 8겹 교차검증(train 안)으로만
#      test 쪽: A = 회차 모름(train 통계), B = 회차 앎(두 제시 회차의 통계 평균, 통계는 그 회차 train 물체 fMRI, 정답 안 씀). 회차 누출 = 새 판독기(커널 릿지 32회차, 물체 5겹)
#  원시 고차원 로지스틱은 표준화 뒤 train 행 공간(그람 고유분해)으로 옮겨 맞춤 — L2 로지스틱 해는 이 공간 안에 있어 같은 문제(속도만)
import os, sys, csv, glob, json, time, argparse, numpy as np, warnings
from joblib import Parallel, delayed
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from scipy.stats import chi2_contingency, rankdata
warnings.filterwarnings('ignore')
W = os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++')
ap = argparse.ArgumentParser()
ap.add_argument('--subs', nargs='+', default=['sub-0001', 'sub-0002', 'sub-0003', 'sub-0005', 'sub-0006', 'sub-0007', 'sub-0008'])
ap.add_argument('--parts', default='abce')
ap.add_argument('--out', default=f'{W}/prism_ms1')
ap.add_argument('--nperm', type=int, default=1000)
ap.add_argument('--jobs', type=int, default=10)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
FEAT, IT, ANN = f'{W}/prism_s4/feat', f'{W}/prism_s4/infer_train', f'{W}/data/fMRI-Shape/annotations'
S4 = json.load(open(f'{W}/prism_s4/clf_fast.json'))
FEATS = ['raw', 'vit', 'sem']; NR = 32; NC = 13
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]; KS = [2000, 10000, 0]
LAMS = [1e-2, 1e-1, 1, 10, 1e2, 1e3, 1e4]   # × trace(K)/n
def test_comp(s): n = int(s[-1]); return f'{W}/prism_p10/infer_test/sub-0001_keep/components.npz' if n == 1 else f'{W}/prism_g20k/s{n}/infer/{s}_keep/components.npz'

def load(s):
    d = np.load(f'{FEAT}/{s}.npz'); sp = d['split']; name = [str(x) for x in d['name']]; y = d['cat'].astype(int)
    tr = np.where(sp == 'train')[0]; te = np.where(sp == 'test')[0]; te = te[np.argsort([name[i] for i in te])]
    b = S4[s]['b']; L, P = b['layer'] - 1, ['cls', 'patch'].index(b['pool'])
    raw = d['raw'].astype(np.float32); vit = d['vit'][:, L, P].astype(np.float32)
    ci = np.load(f'{IT}/{s}_keep/components.npz', allow_pickle=True); ct = np.load(test_comp(s), allow_pickle=True)
    ix = {str(n): i for i, n in enumerate(ci['name'])}; jx = {str(n): i for i, n in enumerate(ct['name'])}
    sem_tr = ci['sem'][[ix[name[i]] for i in tr]].astype(np.float32); sem_te = ct['sem'][[jx[name[i]] for i in te]].astype(np.float32)
    assert (ci['cls'][[ix[name[i]] for i in tr]] == y[tr]).all() and (ct['cls'][[jx[name[i]] for i in te]] == y[te]).all()
    occ = {}
    for fn in glob.glob(f'{ANN}/sub_{s[-4:]}_beh/shape_*_*.csv'):
        run = int(os.path.basename(fn)[:-4].split('_')[-1]); j = 0
        for r in csv.DictReader(open(fn)):
            pth = r.get('stim_path', '') or ''
            if pth.endswith('.mp4'): occ.setdefault(pth.split('stimuli/')[1][:-4], []).append((run, j)); j += 1
    ntr, nte = [name[i] for i in tr], [name[i] for i in te]
    assert all(len(occ[k]) == 1 for k in ntr) and all(len(occ[k]) == 2 for k in nte), '제시 횟수가 1(train) · 2(test)가 아님'
    rte = np.array([sorted(occ[k]) for k in nte])   # [104, 2, (회차, 회차 안 위치)] 회차 번호 순
    return dict(ntr=ntr, nte=nte, ytr=y[tr], yte=y[te], rtr=np.array([occ[k][0][0] for k in ntr]), ptr=np.array([occ[k][0][1] for k in ntr]), rte=rte,
                X={'raw': (raw[tr], raw[te]), 'vit': (vit[tr], vit[te]), 'sem': (sem_tr, sem_te)}, vit_pick=[b['layer'], b['pool']],
                nrun_trials={r: sum(1 for v in occ.values() for (rr, _) in v if rr == r) for r in range(1, NR + 1)})

def zfit(X): m = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0; return m, sd
def rownorm(Z): Z = Z - Z.mean(1, keepdims=True); return Z / np.linalg.norm(Z, axis=1, keepdims=True)
def pctl(null, q=95): return float(np.percentile(null, q))
def pval(obs, null): return float((1 + np.sum(np.asarray(null) >= obs)) / (1 + len(null)))

def run_stats(X, r):
    st = {}
    for q in np.unique(r): m, sd = zfit(X[r == q]); st[int(q)] = (m, sd)
    return st
def normalize(X, r, st, kind):   # 행마다 자기 회차 통계
    if kind == 'none': return X
    M = np.stack([st[int(q)][0] for q in r]); out = X - M
    return out if kind == 'mean' else out / np.stack([st[int(q)][1] for q in r])
def normalize_glob(X, st, kind):   # 회차 모름: train 통계(전체 평균 · 회차 표준편차 평균)
    if kind == 'none': return X
    mg = np.mean([v[0] for v in st.values()], 0); out = X - mg
    return out if kind == 'mean' else out / np.mean([v[1] for v in st.values()], 0)
def normalize_two(X, r2, st, kind):   # 회차 앎: 두 제시 회차 통계 평균
    if kind == 'none': return X
    M = np.stack([(st[int(a)][0] + st[int(b)][0]) / 2 for a, b in r2]); out = X - M
    return out if kind == 'mean' else out / np.stack([(st[int(a)][1] + st[int(b)][1]) / 2 for a, b in r2])

def excess_same_run(C, y, r, rng, nperm, cat_same=True):
    a, b = np.triu_indices(len(y), 1); m = (y[a] == y[b]) if cat_same else (y[a] != y[b]); a, b = a[m], b[m]; s = C[a, b]
    def stat(rr): same = rr[a] == rr[b]; return s[same].mean() - s[~same].mean()
    obs = stat(r); null = []
    for _ in range(nperm):
        rp = r.copy()
        for c in np.unique(y): idx = np.where(y == c)[0]; rp[idx] = rng.permutation(r[idx])
        null.append(stat(rp))
    return {'excess': float(obs), 'null95': pctl(null), 'p': pval(obs, null), 'n_same_pairs': int(np.sum(r[a] == r[b])), 'n_pairs': int(len(a))}

def group_folds(groups, n=8, seed=0):
    u = np.random.RandomState(seed).permutation(np.unique(groups))
    return [np.isin(groups, g) for g in np.array_split(u, n)]
def krr_folds(K, test_masks):
    base = np.trace(K) / len(K); F = []
    for te in test_masks:
        tri, tei = np.where(~te)[0], np.where(te)[0]; ev, U = np.linalg.eigh(K[np.ix_(tri, tri)]); KsU = K[np.ix_(tei, tri)] @ U
        F.append((tri, tei, [(KsU / (ev + l * base)) @ U.T for l in LAMS]))
    return F
def krr_pred(F, Y):   # Y [n, m] → 예측 [len(LAMS), n, m]
    P = np.zeros((len(LAMS),) + Y.shape)
    for tri, tei, H in F:
        ym = Y[tri].mean(0)
        for li, h in enumerate(H): P[li][tei] = ym + h @ (Y[tri] - ym)
    return P
def colcorr(P, Y):
    Pc = P - P.mean(-2, keepdims=True); Yc = Y - Y.mean(0)
    return (Pc * Yc).sum(-2) / np.sqrt((Pc ** 2).sum(-2) * (Yc ** 2).sum(0) + 1e-12)

def kern(X):   # 전체 train 통계로 표준화(정답 안 씀) → 선형 커널
    m, sd = zfit(X); Z = (X - m) / sd; return Z @ Z.T / Z.shape[1]

def prep(Xa, ya, Xb, k):
    if k and k < Xa.shape[1]:
        Fv, _ = f_classif(Xa, ya); idx = np.argsort(-np.nan_to_num(Fv))[:k]; Xa, Xb = Xa[:, idx], Xb[:, idx]
    m, sd = zfit(Xa); Xa = (Xa - m) / sd; Xb = (Xb - m) / sd
    if Xa.shape[1] > Xa.shape[0]:   # train 행 공간으로(같은 L2 로지스틱 문제)
        ev, U = np.linalg.eigh(Xa @ Xa.T); kp = ev > ev.max() * 1e-9; U, ev = U[:, kp], ev[kp]
        Xb = (Xb @ Xa.T) @ U / np.sqrt(ev); Xa = U * np.sqrt(ev)
    return Xa.astype(np.float64), Xb.astype(np.float64)
def fitC(Xa, ya, Xb, C): return LogisticRegression(C=C, max_iter=3000).fit(Xa, ya).predict(Xb)
def cv_task(Xtr, ytr, rtr, te, kind, mode, k):
    tri = ~te; st = run_stats(Xtr[tri], rtr[tri]); Xa = normalize(Xtr[tri], rtr[tri], st, kind)
    if mode == 'A': Xb = normalize_glob(Xtr[te], st, kind)
    else: stb = run_stats(Xtr[te], rtr[te]); Xb = normalize(Xtr[te], rtr[te], stb, kind)
    Xa, Xb = prep(Xa, ytr[tri], Xb, k)
    return {C: int((fitC(Xa, ytr[tri], Xb, C) == ytr[te]).sum()) for C in CS}
def test_task(Xtr, Xte, ytr, rtr, r2, kind, mode, k, C):
    st = run_stats(Xtr, rtr); Xa = normalize(Xtr, rtr, st, kind)
    Xb = normalize_glob(Xte, st, kind) if mode == 'A' else normalize_two(Xte, r2, st, kind)
    Xa, Xb = prep(Xa, ytr, Xb, k); return fitC(Xa, ytr, Xb, C).tolist()

R = json.load(open(f'{A.out}/ms1.json')) if os.path.exists(f'{A.out}/ms1.json') else {}
T0 = time.time()
for s in A.subs:
    D = load(s); rng = np.random.RandomState(0); Rs = R.setdefault(s, {}); Rs['vit_pick'] = D['vit_pick']
    ytr, rtr, ptr, rte = D['ytr'], D['rtr'], D['ptr'], D['rte']
    if 'a' in A.parts:   # (a) 회차 × 범주
        cnt = np.zeros((NR, NC), int)
        for q, c in zip(rtr, ytr): cnt[q - 1, c] += 1
        chi2, p, _, _ = chi2_contingency(cnt); n = cnt.sum()
        nullc = []
        for _ in range(A.nperm):
            rp = rng.permutation(rtr); cp = np.zeros((NR, NC), int); np.add.at(cp, (rp - 1, ytr), 1); nullc.append(chi2_contingency(cp)[0])
        tcnt = np.zeros(NR, int)
        for k in range(len(rte)):
            for q, _ in rte[k]: tcnt[q - 1] += 1
        Rs['a'] = {'count': cnt.tolist(), 'test_presentations_per_run': tcnt.tolist(), 'chi2': float(chi2), 'p_asym': float(p), 'p_perm': pval(chi2, nullc),
                   'cramers_v': float(np.sqrt(chi2 / (n * (min(NR, NC) - 1)))), 'max_share_per_cat': (cnt.max(0) / cnt.sum(0)).tolist(),
                   'train_per_run': cnt.sum(1).tolist(), 'test_same_run_twice': int(np.sum(rte[:, 0, 0] == rte[:, 1, 0])),
                   'test_gap_median': float(np.median(rte[:, 1, 0] - rte[:, 0, 0]))}
        print(f'MS1 {s} (a) χ² {chi2:.1f} p_perm {Rs["a"]["p_perm"]:.3f} V {Rs["a"]["cramers_v"]:.3f} | {time.time() - T0:.0f}s', flush=True)
    if any(x in A.parts for x in 'bce'):
        for f in FEATS:
            Xtr, Xte = D['X'][f]; m, sd = zfit(Xtr); Ztr = rownorm((Xtr - m) / sd); Zte = rownorm((Xte - m) / sd); C = Ztr @ Ztr.T
            Rf = Rs.setdefault(f, {})
            if 'b' in A.parts:   # (b)
                a_, b_ = np.triu_indices(len(ytr), 1); sc = ytr[a_] == ytr[b_]
                Rf['b'] = {'same_cat': excess_same_run(C, ytr, rtr, rng, A.nperm, True), 'diff_cat': excess_same_run(C, ytr, rtr, rng, A.nperm, False),
                           'cat_signal': float(C[a_[sc], b_[sc]].mean() - C[a_[~sc], b_[~sc]].mean())}
                # 정규화 뒤 남은 같은 회차 초과(같은 범주 쌍): 회차 통계는 그 회차 train 물체 전체
                st = run_stats(Xtr, rtr)
                for kind in ('mean', 'z'):
                    Xn = normalize(Xtr, rtr, st, kind); mn, sn = zfit(Xn); Zn = rownorm((Xn - mn) / sn)
                    Rf['b'][f'same_cat_after_{kind}'] = excess_same_run(Zn @ Zn.T, ytr, rtr, rng, A.nperm, True)
                bb = Rf['b']; print(f'MS1 {s} (b) {f}: 같은 범주 초과 {bb["same_cat"]["excess"]:.4f} (순열95 {bb["same_cat"]["null95"]:.4f}) · 다른 범주 {bb["diff_cat"]["excess"]:.4f} · 범주 신호 {bb["cat_signal"]:.4f} · 평균 제거 뒤 {bb["same_cat_after_mean"]["excess"]:.4f} | {time.time() - T0:.0f}s', flush=True)
            if 'c' in A.parts:   # (c)
                crank = ptr.astype(float).copy()
                for q in np.unique(rtr): crank[rtr == q] -= crank[rtr == q].mean()
                K = kern(Xtr); Fd = krr_folds(K, group_folds(rtr))
                Y = np.zeros((len(ytr), A.nperm + 1)); Y[:, 0] = crank
                for i in range(A.nperm):
                    yp = crank.copy()
                    for q in np.unique(rtr): idx = np.where(rtr == q)[0]; yp[idx] = rng.permutation(crank[idx])
                    Y[:, i + 1] = yp
                rr = colcorr(krr_pred(Fd, Y), Y).max(0)   # 람다는 순열마다 똑같이 가장 좋은 것(공정한 영분포)
                Yr = np.zeros((len(ytr), A.nperm + 1)); Yr[:, 0] = rtr
                for i in range(A.nperm): Yr[:, i + 1] = (rng.permutation(np.arange(1, NR + 1)))[rtr - 1]
                rq = colcorr(krr_pred(Fd, Yr), Yr).max(0)
                # 같은 회차 · 다른 범주 쌍: 유사도 대 위치 거리(순위 상관), 회차 안 위치 순열
                a_, b_ = np.triu_indices(len(ytr), 1); mk = (rtr[a_] == rtr[b_]) & (ytr[a_] != ytr[b_]); a_, b_ = a_[mk], b_[mk]; sr = rankdata(C[a_, b_])
                def rho(pp): dr = rankdata(np.abs(pp[a_] - pp[b_])); return float(np.corrcoef(sr, dr)[0, 1])
                nd = []
                for _ in range(A.nperm):
                    pp = ptr.copy()
                    for q in np.unique(rtr): idx = np.where(rtr == q)[0]; pp[idx] = rng.permutation(ptr[idx])
                    nd.append(-rho(pp))
                Rf['c'] = {'within_run_order_r': float(rr[0]), 'null95': pctl(rr[1:]), 'p': pval(rr[0], rr[1:]),
                           'run_number_r_leave_run_out': float(rq[0]), 'run_number_null95': pctl(rq[1:]), 'run_number_p': pval(rq[0], rq[1:]),
                           'sim_vs_posdist_rho': rho(ptr), 'sim_vs_posdist_null95_of_neg': pctl(nd), 'sim_vs_posdist_p_neg': pval(-rho(ptr), nd), 'n_pairs': int(len(a_))}
                cc = Rf['c']; print(f'MS1 {s} (c) {f}: 회차 안 순서 r {cc["within_run_order_r"]:.3f} (순열95 {cc["null95"]:.3f}) · 회차 번호 r {cc["run_number_r_leave_run_out"]:.3f} (순열95 {cc["run_number_null95"]:.3f}) · 유사도-위치거리 ρ {cc["sim_vs_posdist_rho"]:.3f} | {time.time() - T0:.0f}s', flush=True)
            if 'e' in A.parts:   # (e) test npy가 첫째 · 둘째 제시 중 어느 반응에 가까운가 (다른 범주 train 물체만 비교)
                S = Zte @ Ztr.T; r1, r2 = rte[:, 0, 0], rte[:, 1, 0]; e1, e2 = [], []
                for i in range(len(rte)):
                    if r1[i] == r2[i]: continue
                    dc = D['yte'][i] != ytr; o = dc & (rtr != r1[i]) & (rtr != r2[i]); base = S[i, o].mean()
                    e1.append(S[i, dc & (rtr == r1[i])].mean() - base); e2.append(S[i, dc & (rtr == r2[i])].mean() - base)
                ref = []
                for i in range(len(ytr)):
                    dc = ytr != ytr[i]; same = dc & (rtr == rtr[i]); same[i] = False; ref.append(C[i, same].mean() - C[i, dc & (rtr != rtr[i])].mean())
                e1, e2, ref = map(np.array, (e1, e2, ref))
                bs = np.random.RandomState(1); B = [bs.randint(0, len(e1), len(e1)) for _ in range(5000)]
                ci = lambda v: [float(np.percentile([v[b].mean() for b in B], q)) for q in (2.5, 97.5)]
                # 잡음 비교: 범주 평균을 뺀 잔차의 차원별 분산(test / train). 두 번 평균이면 1보다 작아짐(추정)
                def resid_var(X, y): return float(np.mean([X[y == c].var(0, ddof=1).mean() for c in np.unique(y)]))
                Rf['e'] = {'first_excess': float(e1.mean()), 'first_ci': ci(e1), 'second_excess': float(e2.mean()), 'second_ci': ci(e2), 'n_obj': int(len(e1)),
                           'train_ref_excess': float(ref.mean()), 'resid_var_ratio_test_over_train': resid_var(Xte, D['yte']) / resid_var(Xtr, ytr)}
                ee = Rf['e']; print(f'MS1 {s} (e) {f}: 첫째 회차 초과 {ee["first_excess"]:.4f} · 둘째 {ee["second_excess"]:.4f} · train 기준 {ee["train_ref_excess"]:.4f} · 잔차분산비 {ee["resid_var_ratio_test_over_train"]:.3f} | {time.time() - T0:.0f}s', flush=True)
    if 'd' in A.parts:   # (d)
        VAR = [('none', 'A'), ('mean', 'A'), ('mean', 'B'), ('z', 'A'), ('z', 'B')]
        folds = group_folds(rtr)
        tasks = [(f, kind, mode, fi, k) for f in FEATS for kind, mode in VAR for fi in range(len(folds)) for k in (KS if f == 'raw' else [0])]
        out = Parallel(n_jobs=A.jobs)(delayed(cv_task)(D['X'][f][0], ytr, rtr, folds[fi], kind, mode, k) for f, kind, mode, fi, k in tasks)
        cv = {}
        for (f, kind, mode, fi, k), o in zip(tasks, out):
            for C, v in o.items(): cv[f'{f}|{kind}|{mode}|{k}|{C}'] = cv.get(f'{f}|{kind}|{mode}|{k}|{C}', 0) + v
        cv = {kk: v / len(ytr) for kk, v in cv.items()}
        pick = {}
        for f in FEATS:
            for kind, mode in VAR:
                best = max(((k, C) for k in (KS if f == 'raw' else [0]) for C in CS), key=lambda kc: cv[f'{f}|{kind}|{mode}|{kc[0]}|{kc[1]}'])
                pick[(f, kind, mode)] = best
        tl = list(pick.items()); preds = Parallel(n_jobs=A.jobs)(delayed(test_task)(D['X'][f][0], D['X'][f][1], ytr, rtr, rte[:, :, 0], kind, mode, k, C) for (f, kind, mode), (k, C) in tl)
        Rd = {'cv': cv, 'y_test': D['yte'].tolist(), 'names_test': D['nte'], 'res': {}}
        for ((f, kind, mode), (k, C)), pr in zip(tl, preds):
            Rd['res'][f'{f}|{kind}|{mode}'] = {'k': k, 'C': C, 'cv': cv[f'{f}|{kind}|{mode}|{k}|{C}'], 'pred': pr, 'acc': float(np.mean(np.array(pr) == D['yte']))}
        # 회차 누출: 정규화된 train 표현에서 새 판독기(커널 릿지 32회차 one-hot), 물체 5겹(회차 층화), 람다는 안쪽 4겹
        Rd['leak'] = {}
        for f in FEATS:
            Xtr = D['X'][f][0]; st = run_stats(Xtr, rtr)
            for kind in ('none', 'mean', 'z'):
                K = kern(normalize(Xtr, rtr, st, kind)); Y = np.eye(NR)[rtr - 1]; correct = 0
                for a_i, b_i in StratifiedKFold(5, shuffle=True, random_state=0).split(rtr, rtr):
                    Ki = K[np.ix_(a_i, a_i)]; inner = [np.isin(np.arange(len(a_i)), t) for _, t in StratifiedKFold(4, shuffle=True, random_state=1).split(a_i, rtr[a_i])]
                    P = krr_pred(krr_folds(Ki, inner), Y[a_i]); li = int(np.argmax([(P[l].argmax(1) == rtr[a_i] - 1).mean() for l in range(len(LAMS))]))
                    ev, U = np.linalg.eigh(Ki); base = np.trace(Ki) / len(Ki); ym = Y[a_i].mean(0)
                    pb = ym + (K[np.ix_(b_i, a_i)] @ U / (ev + LAMS[li] * base)) @ U.T @ (Y[a_i] - ym); correct += int((pb.argmax(1) == rtr[b_i] - 1).sum())
                Rd['leak'][f'{f}|{kind}'] = correct / len(rtr)
        Rs['d'] = Rd
        msg = ' · '.join(f'{f} ' + '/'.join(f'{Rd["res"][f"{f}|{kd}|{md}"]["acc"]:.3f}' for kd, md in VAR) + ' 누출 ' + '/'.join(f'{Rd["leak"][f"{f}|{kd}"]:.3f}' for kd in ('none', 'mean', 'z')) for f in FEATS)
        print(f'MS1 {s} (d) [무 / 평균A / 평균B / zA / zB] {msg} | {time.time() - T0:.0f}s', flush=True)
    json.dump(R, open(f'{A.out}/ms1.json', 'w'))
print('MS1_DONE', flush=True)
