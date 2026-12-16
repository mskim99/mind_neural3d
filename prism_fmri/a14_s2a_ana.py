# -*- coding: utf-8 -*-
# A14 S2a 분석 (CPU): 판독값을 넣은 생성의 범주 안 r(생성 s₁ · s₂ ↔ 자극 s₁ · s₂) · Δr = 진짜 − 섞기 (피험자별 · 3명 합침) · 오라클 대비 비율
#  시드 평균: 물체(피험자별)마다 시드 42 · 43 · 44 생성 s를 평균. 3명 합침: (피험자, 물체)를 단위로 범주 안 r — 범주는 물체 범주
#  95 %: 범주 층화로 물체 ID를 다시 뽑기(같은 물체의 피험자 · 시드는 함께 따라감) 5,000번
# 사용: python a14_s2a_ana.py --E <s2a/eval> --oracle <s1/eval> --subs 1,6,8 --out <json>
import os, json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--E', required=True); p.add_argument('--oracle', required=True); p.add_argument('--subs', default='1,6,8'); p.add_argument('--out', required=True)
a = p.parse_args(); SUBS = a.subs.split(','); SEEDS = ('42', '43', '44')
def load(d):
    f = f'{d}/eval.json'
    return {u: v for u, v in json.load(open(f))['obj'].items() if v['s12'] is not None} if os.path.exists(f) else None
def smean(name, root, seeds=SEEDS):
    R = [load(f'{root}/{name}_s{sd}') for sd in seeds]; R = [r for r in R if r]
    if not R: return None
    U = set.intersection(*[set(r) for r in R]); return {u: {'s': np.mean([r[u]['s12'] for r in R], 0), 'stim': np.array(R[0][u]['stim']), 'cat': R[0][u]['cat']} for u in U}, len(R)
def rw(S, T, C):
    S, T = S.copy(), T.copy()
    for c in set(C): m = C == c; S[m] -= S[m].mean(); T[m] -= T[m].mean()
    return float(np.corrcoef(S, T)[0, 1])
def pair_units(Ms):   # Ms: [(진짜 dict, 섞기 dict)] → 단위 배열
    rows = []
    for k, (X, Y) in enumerate(Ms):
        for u in sorted(set(X) & set(Y)): rows.append((u, X[u]['cat'], X[u]['s'], Y[u]['s'], X[u]['stim']))
    return rows
rg = np.random.default_rng(0)
def delta(rows):
    U = np.array([r[0] for r in rows]); C = np.array([r[1] for r in rows]); SX = np.array([r[2] for r in rows]); SY = np.array([r[3] for r in rows]); T = np.array([r[4] for r in rows])
    f = lambda idx: {s: rw(SX[idx, j], T[idx, j], C[idx]) - rw(SY[idx, j], T[idx, j], C[idx]) for j, s in enumerate(('s1', 's2'))} | {f'r_true_{s}': rw(SX[idx, j], T[idx, j], C[idx]) for j, s in enumerate(('s1', 's2'))}
    d0 = f(np.arange(len(U))); ids = sorted(set(U)); idc = {}
    for u, c in zip(U, C): idc.setdefault(c, set()).add(u)
    pos = {u: np.where(U == u)[0] for u in ids}; bs = []
    for _ in range(5000):
        pick = np.concatenate([rg.choice(sorted(v), len(v)) for v in idc.values()]); bs.append(f(np.concatenate([pos[u] for u in pick])))
    return {s: [d0[s], float(np.percentile([b[s] for b in bs], 2.5)), float(np.percentile([b[s] for b in bs], 97.5))] for s in ('s1', 's2')} | {k: d0[k] for k in d0 if k.startswith('r_true')} | {'n_units': len(U)}
OUT = {}
ORX, _ = smean('rd_true', a.oracle); ORY, _ = smean('rd_shuf', a.oracle); OD = delta(pair_units([(ORX, ORY)])); OUT['oracle'] = OD
print(f'[oracle] Δr s1 {OD["s1"][0]:+.3f} [{OD["s1"][1]:+.3f}, {OD["s1"][2]:+.3f}] · s2 {OD["s2"][0]:+.3f}', flush=True)
B, _ = smean('base', a.oracle); OUT['base_r'] = {s: rw(np.array([B[u]['s'][j] for u in sorted(B)]), np.array([B[u]['stim'][j] for u in sorted(B)]), np.array([B[u]['cat'] for u in sorted(B)])) for j, s in enumerate(('s1', 's2'))}
def report(tag, pairs):
    Ms = []
    for x, y in pairs:
        X = smean(x, a.E); Y = smean(y, a.E)
        if X and Y: Ms.append((X[0], Y[0]))
    if not Ms: return
    D = delta(pair_units(Ms)); D['ratio_oracle'] = {s: D[s][0] / OD[s][0] if abs(OD[s][0]) > 1e-6 else None for s in ('s1', 's2')}; OUT[tag] = D
    print(f'[Δr] {tag:14s} s1 {D["s1"][0]:+.3f} [{D["s1"][1]:+.3f}, {D["s1"][2]:+.3f}] (오라클 대비 {D["ratio_oracle"]["s1"]:.2f}) · s2 {D["s2"][0]:+.3f} [{D["s2"][1]:+.3f}, {D["s2"][2]:+.3f}] · r 진짜 s1 {D["r_true_s1"]:.3f} s2 {D["r_true_s2"]:.3f} · 단위 {D["n_units"]}', flush=True)
for sn in SUBS: report(f'cx{sn}', [(f'cx{sn}_true', f'cx{sn}_shuf')])
report('cx_all', [(f'cx{sn}_true', f'cx{sn}_shuf') for sn in SUBS])
report('head1', [('head1_true', 'head1_shuf')])
def report1(tag, pairs, seed):   # 시드 42 하나 (s_A 8 · 원값)
    Ms = []
    for x, y in pairs:
        X = load(f'{a.E}/{x}_s{seed}'); Y = load(f'{a.E}/{y}_s{seed}')
        if X and Y: Ms.append(({u: {'s': np.array(v['s12']), 'stim': np.array(v['stim']), 'cat': v['cat']} for u, v in X.items()}, {u: {'s': np.array(v['s12']), 'stim': np.array(v['stim']), 'cat': v['cat']} for u, v in Y.items()}))
    if not Ms: return
    D = delta(pair_units(Ms)); OUT[tag] = D
    print(f'[Δr1] {tag:14s} s1 {D["s1"][0]:+.3f} [{D["s1"][1]:+.3f}, {D["s1"][2]:+.3f}] · s2 {D["s2"][0]:+.3f} [{D["s2"][1]:+.3f}, {D["s2"][2]:+.3f}] (시드 42만)', flush=True)
report1('cx_all_sA4_seed42', [(f'cx{sn}_true', f'cx{sn}_shuf') for sn in SUBS], '42')
report1('cx_all_sA8_seed42', [(f'sA8_cx{sn}_true', f'sA8_cx{sn}_shuf') for sn in SUBS], '42')
report1('cx_all_raw_seed42', [(f'cx{sn}_raw', f'cx{sn}_rawshuf') for sn in SUBS], '42')
json.dump(OUT, open(a.out, 'w'), indent=1, default=float); print('A14_S2A_ANA_DONE', flush=True)
