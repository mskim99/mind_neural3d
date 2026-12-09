# G-18 (12-09, 상한): seed 후보 8개의 1단계 점유 → Uni3D(점유 규칙) → 고르기 ⓐ seed 42 ⓑ GT 점유 임베딩과 cos 최대(상한) ⓒ 같은 GT category train 평균(train 검증 104 제외)과 cos 최대 + N = 4 판
#  채점: GT 1단계 IoU(고정 축 · 위축 90° 회전 최대), 표면 점 CD ×100(점유 칸 표면, [0,1]³, 축 고정, 정규화 없음), 연결 성분 수 · 빈 형상, 후보끼리 평균 IoU, ⓑ ≠ seed 42 비율, 짝차 부트스트랩 95 %
# 사용 (MinD-3D++ venv): python g18_score.py <Uni3D> <shape_targets> <train104.txt> <gt emb npz> <seed 폴더 접두(…/seed)> <seeds 쉼표> <out json>
import sys, os, json, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g18_uni3d import load_encoder, occ_points, embed, gt_occ, load_occ, surface
U3, TG, LST, GE, SP, SEEDS, O = sys.argv[1:8]; SEEDS = [int(s) for s in SEEDS.split(',')]
keys = [l.strip() for l in open(LST) if l.strip()]; U = [k.split('/')[1] for k in keys]; C = [k.split('/')[0] for k in keys]
Z = np.load(GE); gn = [str(x) for x in Z['name']]; gi = {k: i for i, k in enumerate(gn)}; GEm = Z['emb'] / (np.linalg.norm(Z['emb'], axis=1, keepdims=True) + 1e-9)
held = set(keys); cm = {}
for c in set(C):
    ii = [i for i, k in enumerate(gn) if k.split('/')[0] == c and k not in held and Z['ok'][i]]; v = GEm[ii].mean(0); cm[c] = v / np.linalg.norm(v)
enc = load_encoder(U3)
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1)); rot = lambda g, o: max(iou(g, np.rot90(o, k, axes=(0, 1))) for k in range(4))
def cd(a, b):
    pa, pb = surface(a) / 64.0, surface(b) / 64.0
    if len(pa) == 0 or len(pb) == 0: return float('nan')
    ta, tb = torch.from_numpy(pa).float().cuda(), torch.from_numpy(pb).float().cuda(); d = torch.cdist(ta, tb)
    return float((d.min(1).values.mean() + d.min(0).values.mean()) * 100)
R = {'per': {}, 'seeds': SEEDS}
for n, (k, u, c) in enumerate(zip(keys, U, C)):
    G = gt_occ(TG, u); O_ = [load_occ(f'{SP}{s}/{u}/occ.npy') for s in SEEDS]
    E = embed(enc, [occ_points(o, seed=0) for o in O_]); E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    tg = GEm[gi[k]]; sb = E @ tg; sc = E @ cm[c]
    pick = {'a': 0, 'b': int(np.argmax(sb)), 'c': int(np.argmax(sc)), 'b4': int(np.argmax(sb[:4])), 'c4': int(np.argmax(sc[:4]))}
    m = [{'iou': iou(G, o), 'rot': rot(G, o), 'cd': cd(G, o), 'cc': int(ndimage.label(o, np.ones((3, 3, 3)))[1]), 'n': int(o.sum())} for o in O_]
    div = float(np.mean([iou(O_[i], O_[j]) for i in range(len(O_)) for j in range(i + 1, len(O_))]))
    R['per'][u] = {'cat': c, 'pick': pick, 'cand': m, 'cos_gt': sb.round(4).tolist(), 'cos_cat': sc.round(4).tolist(), 'div': round(div, 4), 'oracle_iou_best': int(np.argmax([x['iou'] for x in m]))}
    if (n + 1) % 26 == 0: print(f'[{n + 1}/{len(keys)}]', flush=True)
P = R['per']; rng = np.random.default_rng(0)
def col(rule, key): return np.array([P[u]['cand'][P[u]['pick'][rule]][key] for u in U], float)
S = {}
for rule in ('a', 'b', 'c', 'b4', 'c4'):
    S[rule] = {k: round(float(np.nanmean(col(rule, k))), 4) for k in ('iou', 'rot', 'cd', 'cc')}; S[rule]['empty'] = int((col(rule, 'n') == 0).sum())
    if rule != 'a':
        for k in ('iou', 'rot', 'cd'):
            d = col(rule, k) - col('a', k); d = d[~np.isnan(d)]; bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            S[rule][f'd_{k}'] = round(float(d.mean()), 4); S[rule][f'd_{k}_ci95'] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
S['b']['pick_not42'] = round(float(np.mean([P[u]['pick']['b'] != 0 for u in U])), 3); S['c']['pick_not42'] = round(float(np.mean([P[u]['pick']['c'] != 0 for u in U])), 3)
S['b_eq_c'] = round(float(np.mean([P[u]['pick']['b'] == P[u]['pick']['c'] for u in U])), 3); S['diversity_iou'] = round(float(np.mean([P[u]['div'] for u in U])), 4)
S['oracle_best_iou'] = round(float(np.mean([P[u]['cand'][P[u]['oracle_iou_best']]['iou'] for u in U])), 4)
R['summary'] = S; json.dump(R, open(O, 'w'), indent=0); print('G18_SUMMARY', json.dumps(S, ensure_ascii=False), flush=True)
