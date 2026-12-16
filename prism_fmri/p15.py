# P-15 ⓪ 진단(CPU): p15_feat.py 출력으로 B − B / E(= 나_A − 나_B) / A − B 세 표현이 무엇을 담는지
#  1 크기: ‖E‖ / ‖B − B‖, 물체마다 corr(B − B, A − B)  (train · test)
#  2 회차: train 물체 32회차 분류 — MS-1 회차 누출과 같은 커널 릿지(전체 train 표준화 선형 커널, 물체 5겹 회차 층화, 람다 안쪽 4겹), 우연 1/32
#  3 범주: train 물체 13범주 분류 — 같은 커널 릿지, 물체 5겹 범주 층화, 우연 1/13
#  4 피험자: train 물체(7명 공유 1,300) 한 개 빼고 가까운 중심(코사인), 우연 1/7, 구간 = 물체 다시 뽑기 2,000번
#  train 물체는 자기 물체 칸(k = 자기 번호)을 세 표현 모두 0으로 (Bank에 자기 자신이 있어 생기는 뾰족값 — 물체 번호를 알려 주는 몫이라 뺌)
import os, sys, csv, glob, json, argparse, numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
W = os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++'); ANN = f'{W}/data/fMRI-Shape/annotations'
ap = argparse.ArgumentParser(); ap.add_argument('--feat', required=True); ap.add_argument('--out', required=True); ap.add_argument('--jobs', type=int, default=4); A = ap.parse_args()
B = np.load(f'{A.feat}/bank.npz'); SUBS = [str(s) for s in B['subs']]; TR = [str(s) for s in B['train']]; K = len(TR)
SYN = sorted({k.split('/')[0] for k in TR}); ycat = np.array([SYN.index(k.split('/')[0]) for k in TR])
LAMS = [1e-2, 1e-1, 1, 10, 1e2, 1e3, 1e4]
def zfit(X): m = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0; return m, sd
def kern(X): m, sd = zfit(X); Z = (X - m) / sd; return Z @ Z.T / Z.shape[1]
def krr_folds(Kx, masks):
    base = np.trace(Kx) / len(Kx); Fo = []
    for te in masks:
        tri, tei = np.where(~te)[0], np.where(te)[0]; ev, U = np.linalg.eigh(Kx[np.ix_(tri, tri)]); KsU = Kx[np.ix_(tei, tri)] @ U
        Fo.append((tri, tei, [(KsU / (ev + l * base)) @ U.T for l in LAMS]))
    return Fo
def krr_pred(Fo, Y):
    P = np.zeros((len(LAMS),) + Y.shape)
    for tri, tei, H in Fo:
        ym = Y[tri].mean(0)
        for li, h in enumerate(H): P[li][tei] = ym + h @ (Y[tri] - ym)
    return P
def krr_cls(X, lab):   # MS-1 회차 누출과 같은 절차 → 맞힌 비율, 물체별 맞음
    n = int(lab.max()) + 1; Kx = kern(X.astype(np.float64)); Y = np.eye(n)[lab]; ok = np.zeros(len(lab), bool)
    for a_i, b_i in StratifiedKFold(5, shuffle=True, random_state=0).split(lab, lab):
        Ki = Kx[np.ix_(a_i, a_i)]; inner = [np.isin(np.arange(len(a_i)), t) for _, t in StratifiedKFold(4, shuffle=True, random_state=1).split(a_i, lab[a_i])]
        P = krr_pred(krr_folds(Ki, inner), Y[a_i]); li = int(np.argmax([(P[l].argmax(1) == lab[a_i]).mean() for l in range(len(LAMS))]))
        ev, U = np.linalg.eigh(Ki); base = np.trace(Ki) / len(Ki); ym = Y[a_i].mean(0)
        pb = ym + (Kx[np.ix_(b_i, a_i)] @ U / (ev + LAMS[li] * base)) @ U.T @ (Y[a_i] - ym); ok[b_i] = pb.argmax(1) == lab[b_i]
    return float(ok.mean()), ok
def runs(s):
    occ = {}
    for fn in glob.glob(f'{ANN}/sub_{s[-4:]}_beh/shape_*_*.csv'):
        run = int(os.path.basename(fn)[:-4].split('_')[-1])
        for r in csv.DictReader(open(fn)):
            p = r.get('stim_path', '') or ''
            if p.endswith('.mp4'): occ.setdefault(p.split('stimuli/')[1][:-4], []).append(run)
    r = np.array([occ[k][0] for k in TR]); assert r.min() >= 1 and r.max() <= 32; return r - 1
V = {}; SIZE = {}
for s in SUBS:
    d = np.load(f'{A.feat}/{s}.npz'); V[s] = {}
    for sp in ('train', 'test'):
        mB, oT, mA = d[f'{sp}_mineB'].astype(np.float64), d[f'{sp}_oth'].astype(np.float64), d[f'{sp}_mineA'].astype(np.float64)
        if sp == 'train':
            for M in (mB, oT, mA): np.fill_diagonal(M, 0.0)
        BB, E, AB = mB - oT, mA - mB, mA - oT
        nr = lambda X: np.linalg.norm(X, axis=1)
        cc = np.array([np.corrcoef(BB[i], AB[i])[0, 1] for i in range(len(BB))])
        SIZE.setdefault(s, {})[sp] = {'E_over_BB': float(np.mean(nr(E) / nr(BB))), 'norm_BB': float(nr(BB).mean()), 'norm_E': float(nr(E).mean()), 'norm_AB': float(nr(AB).mean()),
                                      'corr_BB_AB': float(cc.mean()), 'corr_BB_AB_median': float(np.median(cc)), 'norm_mineA': float(nr(mA).mean()), 'norm_mineB': float(nr(mB).mean()),
                                      'w_ent': float(d[f'{sp}_w_ent'].mean())}
        if sp == 'train': V[s] = {'BB': BB.astype(np.float32), 'E': E.astype(np.float32), 'AB': AB.astype(np.float32)}
    print(f'P15 {s} 크기 train ‖E‖/‖B−B‖ {SIZE[s]["train"]["E_over_BB"]:.2f} · corr {SIZE[s]["train"]["corr_BB_AB"]:.3f} | test {SIZE[s]["test"]["E_over_BB"]:.2f} · {SIZE[s]["test"]["corr_BB_AB"]:.3f}', flush=True)
VER = ('BB', 'E', 'AB'); RUN = {s: runs(s) for s in SUBS}
tasks = [(s, v, t) for s in SUBS for v in VER for t in ('run', 'cat')]
res = Parallel(n_jobs=A.jobs)(delayed(krr_cls)(V[s][v], RUN[s] if t == 'run' else ycat) for s, v, t in tasks)
CLS = {}
for (s, v, t), (acc, _) in zip(tasks, res): CLS.setdefault(t, {}).setdefault(v, {})[s] = acc
for t in ('run', 'cat'):
    for v in VER: print(f'P15 {t} {v}: ' + ' '.join(f'{CLS[t][v][s]:.3f}' for s in SUBS) + f' | 평균 {np.mean(list(CLS[t][v].values())):.3f}', flush=True)
# 피험자 맞히기: 한 개 빼고 가까운 중심(코사인)
SID = {}
rng = np.random.default_rng(0)
for v in VER:
    X = np.stack([V[s][v] for s in SUBS]).astype(np.float64)                      # [7, K, K]
    X = X / np.linalg.norm(X, axis=-1, keepdims=True).clip(1e-12)
    Ssum = X.sum(1)                                                               # [7, K(dim)]
    ok = np.zeros((len(SUBS), K), bool)
    for si in range(len(SUBS)):
        x = X[si]                                                                 # [K obj, dim]
        C = np.broadcast_to(Ssum, (K,) + Ssum.shape).copy()                       # [obj, 7, dim]
        C[:, si] -= x; C[:, si] /= (K - 1); others = [j for j in range(len(SUBS)) if j != si]; C[:, others] /= K
        C /= np.linalg.norm(C, axis=-1, keepdims=True).clip(1e-12)
        ok[si] = np.einsum('od,osd->os', x, C).argmax(1) == si
    per = ok.mean(1); boots = [ok[:, idx].mean() for idx in (rng.integers(0, K, K) for _ in range(2000))]
    SID[v] = {'acc': float(ok.mean()), 'lo': float(np.percentile(boots, 2.5)), 'hi': float(np.percentile(boots, 97.5)), 'per_subject': {s: float(p) for s, p in zip(SUBS, per)}}
    print(f'P15 피험자 {v}: {ok.mean():.3f} [{SID[v]["lo"]:.3f}, {SID[v]["hi"]:.3f}] · ' + ' '.join(f'{p:.3f}' for p in per), flush=True)
T = np.load(f'{A.feat}/tokens.npz'); TOK = {k: {'per_subject': [float(x) for x in T[k].mean(1)], 'mean': float(T[k].mean())} for k in T.files}
json.dump({'size': SIZE, 'cls': CLS, 'subject_id': SID, 'tokens': TOK, 'chance': {'run': 1 / 32, 'cat': 1 / 13, 'subject': 1 / 7}, 'subs': SUBS}, open(f'{A.out}/p15.json', 'w'), ensure_ascii=False, indent=1)
print('P15_DIAG_DONE', flush=True)
