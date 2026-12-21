# A24 표 · 그림: 선행 논문 지표로 본 Appearance 켬 · 끔 (npz 21개 → 표 json + 그림)
import argparse, glob, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--inp', required=True)  # npz 폴더
ap.add_argument('--out', required=True)  # tab.json
ap.add_argument('--fig', default='')
ap.add_argument('--B', type=int, default=5000)
args = ap.parse_args()

MET = [('dists', 'DISTS', -1), ('dtex', 'DISTS texture 항', -1), ('dstr', 'DISTS structure 항', -1),
       ('alex2', 'AlexNet(2) 2-way', 1), ('alex5', 'AlexNet(5) 2-way', 1), ('pixcorr', 'PixCorr', 1),
       ('sifid', 'SIFID', -1), ('dists_stim', 'DISTS (기준=자극 프레임)', -1)]
SUBS = [1, 2, 3, 5, 6, 7, 8]
D = {}
for f in glob.glob(f'{args.inp}/*.npz'):
    z = np.load(f, allow_pickle=True)
    D[(int(z['sub']), str(z['role']))] = z
uids = None
V = {}  # (sub, role, met) -> [104]
for s in SUBS:
    for r in ['base', 'all', 'noA']:
        z = D[(s, r)]
        u = list(z['uids'])
        if uids is None: uids = u
        assert u == uids
        for m, _, _ in MET:
            V[(s, r, m)] = z[m].mean(1)

rng = np.random.default_rng(0)
N = len(uids)
idx = rng.integers(0, N, size=(args.B, N))
out = {'names': {f'{s}:{r}': str(D[(s, r)]['name']) for s in SUBS for r in ['base', 'all', 'noA']},
       'mean': {}, 'pair': {}, 'per_sub': {}, 'verdict': {}}
for m, lab, sgn in MET:
    out['mean'][m] = {r: float(np.mean([V[(s, r, m)].mean() for s in SUBS])) for r in ['base', 'all', 'noA']}
    out['per_sub'][m] = {str(s): {r: float(V[(s, r, m)].mean()) for r in ['base', 'all', 'noA']} for s in SUBS}
    out['pair'][m] = {}
    for a, b in [('all', 'noA'), ('all', 'base')]:
        d = np.mean([V[(s, a, m)] - V[(s, b, m)] for s in SUBS], 0)  # 물체별 7명 평균 차
        bs = d[idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ps = {str(s): float((V[(s, a, m)] - V[(s, b, m)]).mean()) for s in SUBS}
        ngood = int(sum(1 for v in ps.values() if v * sgn > 0))
        out['pair'][m][f'{a}-{b}'] = {'d': float(d.mean()), 'lo': float(lo), 'hi': float(hi), 'per_sub': ps, 'n_good': ngood}
    p = out['pair'][m]['all-noA']
    good_out = (p['lo'] * sgn > 0) and (p['hi'] * sgn > 0)
    bad_out = (p['lo'] * sgn < 0) and (p['hi'] * sgn < 0)
    out['verdict'][m] = 'good' if (good_out and p['n_good'] >= 5) else ('good_ci_only' if good_out else ('bad' if bad_out else 'zero'))
out['labels'] = {m: lab for m, lab, _ in MET}
out['better'] = {m: ('↓' if sgn < 0 else '↑') for m, _, sgn in MET}
json.dump(out, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

for m, lab, sgn in MET:
    mm = out['mean'][m]; p = out['pair'][m]['all-noA']; q = out['pair'][m]['all-base']
    print(f'{lab:24s} base {mm["base"]:.4f} all {mm["all"]:.4f} noA {mm["noA"]:.4f} | all-noA {p["d"]:+.4f} [{p["lo"]:+.4f},{p["hi"]:+.4f}] {p["n_good"]}/7 {out["verdict"][m]} | all-base {q["d"]:+.4f} [{q["lo"]:+.4f},{q["hi"]:+.4f}] {q["n_good"]}/7')

if args.fig:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, axs = plt.subplots(2, 4, figsize=(16, 7))
    for ax, (m, lab, sgn) in zip(axs.flat, MET):
        p = out['pair'][m]['all-noA']
        vals = [p['per_sub'][str(s)] for s in SUBS]
        cols = ['#2a6fdb' if v * sgn > 0 else '#c9643b' for v in vals]
        ax.bar([str(s) for s in SUBS], vals, color=cols)
        ax.axhline(0, color='k', lw=0.8)
        ax.axhline(p['d'], color='gray', ls='--', lw=1)
        ax.axhspan(p['lo'], p['hi'], color='gray', alpha=0.15)
        ax.set_title(f'{lab} ({out["better"][m]} 좋음)\n7명 평균 {p["d"]:+.4f} [{p["lo"]:+.4f}, {p["hi"]:+.4f}]', fontsize=10)
        ax.set_xlabel('피험자')
    fig.suptitle('All − w/o Appearance 짝 차 (파랑 = 좋은 방향, 회색 띠 = 7명 평균의 95% 구간)', fontsize=12)
    fig.tight_layout()
    fig.savefig(args.fig, dpi=130)
