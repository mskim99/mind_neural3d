# -*- coding: utf-8 -*-
# A14 S1 분석 (CPU): 평가 eval.json들 → 범주 안 r(생성 s₁ · s₂, 자극 s₁ · s₂) · Δr = r(진짜) − r(섞기) · 감시(전경 비율 · 밝기 · 채도)
#  모드 select: --runs 이름=eval.json … → 세트마다 r(시드 0) 표 + 규칙으로 고른 s_A (진짜 모델마다: 범주 안 r 평균(s₁ · s₂) 최대, 전경 비율 ≥ Base의 0.95배)
#  모드 final: --pairs 진짜이름:섞기이름 … --runs 이름@시드=eval.json … → 시드별 r · 시드 평균 s로 r · Δr 95 % 구간(범주 층화 물체 다시 뽑기 5,000번)
import sys, json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('mode', choices=['select', 'final']); p.add_argument('--runs', nargs='+', required=True); p.add_argument('--pairs', nargs='*', default=[]); p.add_argument('--out', required=True)
a = p.parse_args()


def load(f):
    O = json.load(open(f))['obj']; return {u: v for u, v in O.items() if v['s12'] is not None}


def rwithin(S, T, C):
    x, y = S.copy(), T.copy()
    for c in set(C): x[C == c] -= x[C == c].mean(); y[C == c] -= y[C == c].mean()
    return float(np.corrcoef(x, y)[0, 1])


def stats(O, U=None):
    U = U or sorted(O); S = np.array([O[u]['s12'] for u in U]); T = np.array([O[u]['stim'] for u in U]); C = np.array([O[u]['cat'] for u in U])
    return {'n': len(U), 'r_s1': rwithin(S[:, 0], T[:, 0], C), 'r_s2': rwithin(S[:, 1], T[:, 1], C), 'cover': float(np.mean([O[u]['cover'] for u in U])),
            'bright': float(np.mean([O[u]['bright'] for u in U if O[u]['bright']])), 'sat': float(np.mean([O[u]['sat'] for u in U if O[u]['sat']]))}


OUT = {}
if a.mode == 'select':
    R = {e.split('=')[0]: stats(load(e.split('=', 1)[1])) for e in a.runs}
    for k, v in R.items(): print(f'[sel] {k:22s} r s1 {v["r_s1"]:+.3f} · s2 {v["r_s2"]:+.3f} · 전경 {v["cover"]:.3f} · 밝기 {v["bright"]:.1f} · 채도 {v["sat"]:.3f}', flush=True)
    base = R.get('base'); pick = {}
    for fam in sorted({k.rsplit('_sA', 1)[0] for k in R if '_sA' in k}):
        cand = [(k, v) for k, v in R.items() if k.startswith(fam + '_sA') and (base is None or v['cover'] >= 0.95 * base['cover'])]
        if cand: k, v = max(cand, key=lambda kv: (kv[1]['r_s1'] + kv[1]['r_s2']) / 2); pick[fam] = float(k.rsplit('_sA', 1)[1])
    print('[pick]', json.dumps(pick), flush=True); OUT = {'runs': R, 'pick': pick}
else:
    RUNS = {}
    for e in a.runs:
        k, f = e.split('=', 1); nm, sd = k.split('@'); RUNS.setdefault(nm, {})[sd] = load(f)
    PER = {nm: {sd: stats(O) for sd, O in d.items()} for nm, d in RUNS.items()}
    for nm, d in PER.items():
        for sd, v in d.items(): print(f'[seed] {nm:12s} {sd} r s1 {v["r_s1"]:+.3f} · s2 {v["r_s2"]:+.3f} · 전경 {v["cover"]:.3f} · 밝기 {v["bright"]:.1f} · 채도 {v["sat"]:.3f}', flush=True)
    MEAN = {}
    for nm, d in RUNS.items():
        U = sorted(set.intersection(*[set(O) for O in d.values()])); MEAN[nm] = ({u: {'s12': np.mean([d[s][u]['s12'] for s in d], 0).tolist(), 'stim': d[next(iter(d))][u]['stim'], 'cat': d[next(iter(d))][u]['cat'],
                                                 'cover': float(np.mean([d[s][u]['cover'] for s in d])), 'bright': float(np.mean([d[s][u]['bright'] or 0 for s in d])), 'sat': float(np.mean([d[s][u]['sat'] or 0 for s in d]))} for u in U})
    AV = {nm: stats(M) for nm, M in MEAN.items()}
    for nm, v in AV.items(): print(f'[mean] {nm:12s} r s1 {v["r_s1"]:+.3f} · s2 {v["r_s2"]:+.3f} (시드 평균 s)', flush=True)
    rg = np.random.default_rng(0); DR = {}
    for pr in a.pairs:
        x, y = pr.split(':'); U = sorted(set(MEAN[x]) & set(MEAN[y])); C = np.array([MEAN[x][u]['cat'] for u in U]); byc = {c: np.where(C == c)[0] for c in set(C)}
        def dr(idx):
            o = {}
            for j, s in enumerate(('s1', 's2')):
                Sx = np.array([MEAN[x][U[i]]['s12'][j] for i in idx]); Sy = np.array([MEAN[y][U[i]]['s12'][j] for i in idx]); T = np.array([MEAN[x][U[i]]['stim'][j] for i in idx]); Cc = C[idx]
                o[s] = rwithin(Sx, T, Cc) - rwithin(Sy, T, Cc)
            return o
        d0 = dr(np.arange(len(U))); bs = []
        for _ in range(5000): bs.append(dr(np.concatenate([rg.choice(v, len(v)) for v in byc.values()])))
        DR[pr] = {s: [d0[s], float(np.percentile([b[s] for b in bs], 2.5)), float(np.percentile([b[s] for b in bs], 97.5))] for s in ('s1', 's2')}
        DR[pr]['per_seed'] = {sd: {s: PER[x][sd][f'r_{s}'] - PER[y][sd][f'r_{s}'] for s in ('s1', 's2')} for sd in PER[x] if sd in PER[y]}
        print(f'[Δr] {pr}: s1 {d0["s1"]:+.3f} [{DR[pr]["s1"][1]:+.3f}, {DR[pr]["s1"][2]:+.3f}] · s2 {d0["s2"]:+.3f} [{DR[pr]["s2"][1]:+.3f}, {DR[pr]["s2"][2]:+.3f}] · 시드별 {json.dumps(DR[pr]["per_seed"])}', flush=True)
    OUT = {'per_seed': PER, 'seed_mean': AV, 'delta_r': DR}
json.dump(OUT, open(a.out, 'w'), indent=1, ensure_ascii=False); print('A14_S1_ANA_DONE', a.out)
