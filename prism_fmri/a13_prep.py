# -*- coding: utf-8 -*-
# A13 준비 (총괄 인계 12-16 · 12-18 갱신, 사용자 14:59): 피험자 1 test 104마다 2단계 조건으로 쓸 train 자극 그림 고르기 (train 그림만, test 그림 · GT 렌더 · 9번 안 씀)
#  (가) 예측 범주(Base 문장 prism_s3/s1/prompt_text.json)의 train 물체 중 무작위 4개 — 물체마다 seed = uid 앞 8자리(16진) 고정
#  (나) Semantic 예측(prism_s3/s1/components.npz 'clip', CLIP 공간 1024)과 코사인이 가장 큰 train 물체 1개 — train 그림 임베딩 = data/shape_targets/clipimg/<uid>.npy (Semantic 학습 정답과 같은 것)
#  (다) (가) 4장 각각 프레임 0 전경(min RGB < 235) 화소 k-means(k 3, Lab) 최대 군집 중심 → 기본 색 11개 중 Lab 거리 가장 가까운 이름 → 문장 "a {색} {c}"
# 출력 <out>/picks.json, <out>/train_frames/<uid>/0.png(쓰는 train 그림 링크), <out>/prompt_col<j>.json (j 0 ~ 3), <out>/sp_list.json (세트 → {test: train})
import os, sys, json, numpy as np, cv2
FR, OUT = sys.argv[1], sys.argv[2]   # FR = data/shape_targets 폴더, OUT
W = '/home/oem/jhj/MinD-3D++'; DR = f'{W}/data/fMRI-Shape/annotations'
TR = [l.strip().split('/') for l in open(f'{DR}/core_train_list.txt') if l.strip()]; TE = [l.strip().split('/') for l in open(f'{DR}/core_test_list.txt') if l.strip()]
TEU = {u for _, u in TE}; TR = [(c, u) for c, u in TR if u not in TEU and os.path.exists(f'{FR}/frames/{u}/0.png')]
NAME = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor', '03636649': 'lamp',
        '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone', '04530566': 'boat'}
INV = {v: k for k, v in NAME.items()}
P = json.load(open(f'{W}/prism_s3/s1/prompt_text.json', encoding='utf-8'))
pc = lambda s: INV[s.split(' ', 1)[1]]
COL = {'black': (0, 0, 0), 'white': (255, 255, 255), 'gray': (128, 128, 128), 'red': (220, 20, 20), 'orange': (255, 140, 0), 'yellow': (255, 220, 0), 'green': (30, 160, 50),
       'blue': (30, 80, 220), 'purple': (130, 50, 170), 'pink': (255, 150, 190), 'brown': (130, 80, 30)}
lab = lambda rgb: cv2.cvtColor(np.array(rgb, np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) - np.array([0, 128, 128], np.float32)
CL = lab(list(COL.values()))
def color_of(u):
    im = cv2.cvtColor(cv2.imread(f'{FR}/frames/{u}/0.png'), cv2.COLOR_BGR2RGB); px = im[im.min(2) < 235]
    if len(px) < 50: return None, None
    L = lab(px); rg = np.random.default_rng(0); C = L[rg.choice(len(L), 3, replace=False)]
    for _ in range(20):
        lb = np.argmin(((L[:, None] - C[None]) ** 2).sum(-1), 1); C = np.array([L[lb == j].mean(0) if (lb == j).any() else C[j] for j in range(3)])
    big = np.bincount(lb, minlength=3).argmax(); c = C[big]; return list(COL)[int(np.argmin(((CL - c) ** 2).sum(-1)))], [float(x) for x in c]
Z = np.load(f'{W}/prism_s3/s1/components.npz'); SC = {str(n).split('/')[-1]: Z['clip'][i] for i, n in enumerate(Z['name'])}
TU = [u for _, u in TR]; CI = np.stack([np.load(f'{FR}/clipimg/{u}.npy').astype(np.float32) for u in TU]); CI /= np.linalg.norm(CI, axis=1, keepdims=True)
byc = {}
for c, u in TR: byc.setdefault(c, []).append(u)
PK = {}; used = set(); colcache = {}
for c0, u in TE:
    if u not in P: continue
    c = pc(P[u]); rg = np.random.default_rng(int(u[:8], 16)); ga = [byc[c][i] for i in rg.choice(len(byc[c]), 4, replace=False)]
    s = SC[u] / np.linalg.norm(SC[u]); nb = TU[int(np.argmax(CI @ s))]
    cols = []
    for t in ga:
        if t not in colcache: colcache[t] = color_of(t)
        cols.append(colcache[t][0])
    PK[u] = {'pred_cat': c, 'gt_cat': c0, 'ga': ga, 'nb': nb, 'nb_cos': float(np.max(CI @ s)), 'nb_cat': dict(TR)[nb] if False else next(cc for cc, uu in TR if uu == nb), 'col': cols, 'col_lab': [colcache[t][1] for t in ga]}
    used.update(ga + [nb])
os.makedirs(f'{OUT}/train_frames', exist_ok=True)
for t in used:
    os.makedirs(f'{OUT}/train_frames/{t}', exist_ok=True); d = f'{OUT}/train_frames/{t}/0.png'
    if not os.path.exists(d): os.symlink(f'{FR}/frames/{t}/0.png', d)
for j in range(4):
    pj = {}
    for u, v in PK.items():
        col = v['col'][j]; c = NAME[v['pred_cat']]; pj[u] = (f'an {col} {c}' if col[0] in 'aeiou' else f'a {col} {c}') if col else P[u]
    json.dump(pj, open(f'{OUT}/prompt_col{j}.json', 'w'), indent=0)
json.dump({**{f'ga{j}': {u: v['ga'][j] for u, v in PK.items()} for j in range(4)}, 'nb': {u: v['nb'] for u, v in PK.items()}}, open(f'{OUT}/sp_list.json', 'w'), indent=0)
json.dump(PK, open(f'{OUT}/picks.json', 'w'), indent=1)
from collections import Counter
print('test', len(PK), '| train 그림', len(used), '| (나) 예측 범주와 같은 범주', sum(v['nb_cat'] == v['pred_cat'] for v in PK.values()), '| 색', dict(Counter(c for v in PK.values() for c in v['col'])), flush=True); print('A13_PREP_DONE')
