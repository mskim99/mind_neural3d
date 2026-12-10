# G-23 (CPU, 분석만): 전체 피험자 지표 하락 — FINAL-7(12-06) vs 현재 구성(G-20k) · 기준(형상 모듈 없음) · 조합(G-20cs)
#  1 피험자 단위 8지표 차이 + Semantic 정확도와 상관  2 물체 네 칸(Semantic 범주 맞음 × 현재 CLIP 맞음) CD 차이 몫 · 크게 나빠진 물체
#  3 범주 단위  4 생성기 · 인코더 몫(FINAL-7 → 기준) vs 형상 모듈 몫(기준 → 현재) vs 조합 — 피험자 1 · 3 · 5, 범주 맞은 물체만도
# 사용: python g23_an.py --out /home/oem/jhj/MinD-3D++/prism_g23
import os, json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
W = '/home/oem/jhj/MinD-3D++'; V = '/home/oem/jhj/fair_eval/fair_eval/out'; I4 = f'{W}/prism_g23/in4090'
TE = [l.strip() for l in open(f'{W}/data/fMRI-Shape/annotations/core_test_list.txt') if l.strip()]; U = [k.split('/')[1] for k in TE]; C = [k.split('/')[0] for k in TE]; CI = dict(zip(U, C))
CATS = sorted(set(C)); NM = dict(zip(CATS, ['airplane', 'bench', 'cabinet', 'car', 'chair', 'monitor', 'lamp', 'loudspeaker', 'rifle', 'sofa', 'table', 'telephone', 'boat']))
SUBS = [1, 2, 3, 5, 6, 7, 8]; rng = np.random.default_rng(0)
def f7dir(n): return f'{V}/a4_s{n}_p1' if n in (1, 6) else f'{V}/final7_s{n}_p1'
def f7clip(n): return f'{W}/prism_a4/clip/s{n}_p1.json' if n in (1, 6) else f'{W}/prism_final7/clip/s{n}_p1.json'
def curdist(n): return f'{V}/g20k_s3_b06/dist_perobj.csv' if n == 1 else (f'{V}/g20k_s{n}/dist_perobj.csv' if n in (3, 6, 8) else f'{I4}/s{n}/MinD-3D++/prism_g20k/s{n}/out/dist_perobj.csv')
def curclip(n): return f'{W}/prism_g20k/clip/s3_b06.json' if n == 1 else (f'{W}/prism_g20k/all/clip/sub-000{n}.json' if n in (3, 6, 8) else f'{I4}/s{n}/MinD-3D++/prism_g20k/s{n}/clip/s3_b06.json')
def comp(n): return f'{W}/prism_g19c/infer_test/sub-0001_keep/components.npz' if n == 1 else (f'{W}/prism_g20k/in/sub-000{n}/components.npz' if n in (3, 5, 6, 8) else f'{I4}/s{n}/MinD-3D++/prism_g20k/s{n}/infer/sub-000{n}_keep/components.npz')
BASE = {1: f'{V}/a18_s3_b06', 3: f'{V}/g22_s3', 5: f'{V}/g22_s5'}; BASECLIP = {1: f'{W}/prism_a18/clip/s3_b06.json', 3: f'{W}/prism_g22/sub-0003/clip/set.json', 5: f'{W}/prism_g22/sub-0005/clip/set.json'}
COMBO = {1: f'{V}/g20cs_mix'}; COMBOCLIP = {1: f'{W}/prism_g20k/clip_cs/g20cs.json'}
CURVAL = {1: f'{V}/g20k_s3_b06/values.txt', 3: f'{V}/g20k_s3/values.txt', 6: f'{V}/g20k_s6/values.txt', 8: f'{V}/g20k_s8/values.txt'}
def dist(path):
    D = {}
    for l in open(path).read().splitlines()[1:]:
        u, s, cd, emd = l.split(',')[:4]; D.setdefault(u, []).append((float(cd), float(emd)))
    return {u: np.mean(v, 0) for u, v in D.items()}
def clip(path): J = json.load(open(path, encoding='utf-8')); return {u: J[u]['pred'] == CI[u] for u in U}
def vals(path):
    R = {}
    for l in open(path).read().splitlines():
        k, *v = l.split('\t')
        if v:
            try: R[k] = float(v[0])
            except ValueError: pass
    m = {'2way': 'R2|2way', '10way': 'R2|10way', 'LPIPS': 'R2|LPIPS', 'PSNR': 'R2|PSNR', 'SSIM': 'R2|SSIM', 'CD': 'CD', 'EMD': 'EMD', 'FPD': 'FPD'}
    return {k: R.get(v) for k, v in m.items()}
def sem(n):
    c = np.load(comp(n), allow_pickle=True); cls = [str(x) for x in c['classes']]; nm = [str(x).split('/')[-1] for x in c['name']]
    return {u: cls[int(cp)] for u, cp in zip(nm, c['cls_pred'])}
def f7sem(n):   # FINAL-7 문장 범주(= S-3 Semantic 예측)
    for pth in (f'{W}/prism_final7/json/s{n}_p1.json', f'{W}/prism_a4/json/s{n}_p1.json'):
        if os.path.exists(pth):
            J = json.load(open(pth)); J = J[list(J)[0]] if len(J) == 1 else J; inv = {v: k for k, v in NM.items()}; out = {}
            for u, d in J.items():
                w = d['plus'].split(' with ')[0].replace('a ', '', 1).replace('an ', '', 1).strip(); out[u] = inv.get(w)
            return out
    return None
R = {'subjects': {}}
D7, DC, CL7, CLC, SEM = {}, {}, {}, {}, {}
for n in SUBS:
    D7[n] = dist(f'{f7dir(n)}/dist_perobj.csv'); DC[n] = dist(curdist(n)); CL7[n] = clip(f7clip(n)); CLC[n] = clip(curclip(n)); SEM[n] = sem(n)
    v7 = vals(f'{f7dir(n)}/values.txt'); vc = vals(CURVAL[n]) if n in CURVAL else None
    f7s = f7sem(n); agree = float(np.mean([f7s[u] == SEM[n][u] for u in U])) if f7s else None
    R['subjects'][n] = {'sem_acc': float(np.mean([SEM[n][u] == CI[u] for u in U])), 'sem_agree_f7': agree, 'f7_vals': v7, 'cur_vals': vc,
                        'cd_f7': float(np.mean([D7[n][u][0] for u in U])), 'cd_cur': float(np.mean([DC[n][u][0] for u in U])),
                        'emd_f7': float(np.mean([D7[n][u][1] for u in U])), 'emd_cur': float(np.mean([DC[n][u][1] for u in U])),
                        'clip_f7': int(sum(CL7[n].values())), 'clip_cur': int(sum(CLC[n].values()))}
# 2 물체 네 칸
cells = {}; big = []; tot = 0.0
for n in SUBS:
    for u in U:
        d = DC[n][u][0] - D7[n][u][0]; tot += d; key = ('S' if SEM[n][u] == CI[u] else 's') + ('C' if CLC[n][u] else 'c')
        cells.setdefault(key, []).append((n, u, DC[n][u][0], d))
        if d >= 0.5: big.append((n, u, NM[CI[u]], round(float(D7[n][u][0]), 3), round(float(DC[n][u][0]), 3), round(float(d), 3), SEM[n][u] == CI[u], bool(CLC[n][u])))
R['cells'] = {k: {'n': len(v), 'cd_cur': float(np.mean([x[2] for x in v])), 'd_mean': float(np.mean([x[3] for x in v])), 'share_of_total_d': float(sum(x[3] for x in v) / tot)} for k, v in cells.items()}
R['total_d_sum'] = tot; R['n_obj'] = len(SUBS) * len(U)
R['big_worse'] = {'n': len(big), 'share_of_total_d': float(sum(b[5] for b in big) / tot), 'list': sorted(big, key=lambda b: -b[5])}
improved = sum(1 for n in SUBS for u in U if DC[n][u][0] - D7[n][u][0] <= -0.5); R['big_better_n'] = improved
# 3 범주
cat = {}
for c in CATS:
    ds = [(DC[n][u][0] - D7[n][u][0]) for n in SUBS for u in U if CI[u] == c]
    cat[NM[c]] = {'cd_f7': float(np.mean([D7[n][u][0] for n in SUBS for u in U if CI[u] == c])), 'cd_cur': float(np.mean([DC[n][u][0] for n in SUBS for u in U if CI[u] == c])),
                  'd_mean': float(np.mean(ds)), 'share': float(sum(ds) / tot), 'clip_f7': int(sum(CL7[n][u] for n in SUBS for u in U if CI[u] == c)), 'clip_cur': int(sum(CLC[n][u] for n in SUBS for u in U if CI[u] == c)),
                  'sem_acc': float(np.mean([SEM[n][u] == c for n in SUBS for u in U if CI[u] == c]))}
R['category'] = cat; R['top5_share'] = sorted(cat, key=lambda k: -cat[k]['share'])[:5]
# 상관 (7점)
sa = np.array([R['subjects'][n]['sem_acc'] for n in SUBS]); dcd = np.array([R['subjects'][n]['cd_cur'] - R['subjects'][n]['cd_f7'] for n in SUBS]); dcl = np.array([R['subjects'][n]['clip_cur'] - R['subjects'][n]['clip_f7'] for n in SUBS])
R['corr'] = {'semacc_vs_dCD': float(np.corrcoef(sa, dcd)[0, 1]), 'semacc_vs_dCLIP': float(np.corrcoef(sa, dcl)[0, 1])}
# 4 분해 (1 · 3 · 5)
dec = {}
for n in (1, 3, 5):
    DB = dist(f'{BASE[n]}/dist_perobj.csv'); CB = clip(BASECLIP[n]); ok = [u for u in U if SEM[n][u] == CI[u]]
    row = {'vals_f7': vals(f'{f7dir(n)}/values.txt'), 'vals_base': vals(f'{BASE[n]}/values.txt'), 'vals_cur': vals(CURVAL[n]) if n in CURVAL else None}
    for nm_, DD in (('f7', D7[n]), ('base', DB), ('cur', DC[n])):
        row[f'cd_{nm_}'] = float(np.mean([DD[u][0] for u in U])); row[f'cd_{nm_}_semok'] = float(np.mean([DD[u][0] for u in ok])); row[f'cd_{nm_}_semx'] = float(np.mean([DD[u][0] for u in U if u not in ok]))
    row['clip'] = {'f7': int(sum(CL7[n].values())), 'base': int(sum(CB.values())), 'cur': int(sum(CLC[n].values()))}
    if n in COMBO:
        DX = dist(f'{COMBO[n]}/dist_perobj.csv'); row['cd_combo'] = float(np.mean([DX[u][0] for u in U])); row['cd_combo_semok'] = float(np.mean([DX[u][0] for u in ok])); row['vals_combo'] = None
    row['n_semok'] = len(ok); dec[n] = row
R['decomp'] = dec
# 물체별 표 (실패 유형 세기용)
per = {n: {u: {'cat': NM[CI[u]], 'sem_ok': SEM[n][u] == CI[u], 'sem_pred': NM.get(SEM[n][u]), 'clip_cur': bool(CLC[n][u]), 'clip_f7': bool(CL7[n][u]), 'cd_f7': float(D7[n][u][0]), 'cd_cur': float(DC[n][u][0])} for u in U} for n in SUBS}
json.dump({'summary': R, 'per': per}, open(f'{a.out}/g23_an.json', 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps({k: R[k] for k in ('cells', 'total_d_sum', 'top5_share', 'corr', 'big_better_n')}, indent=1)); print('big_worse', R['big_worse']['n'], R['big_worse']['share_of_total_d'])
for n in SUBS: print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in R['subjects'][n].items() if k not in ('f7_vals', 'cur_vals')})
for n, r in dec.items(): print('dec', n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith('vals')})
print('G23_AN_DONE')
