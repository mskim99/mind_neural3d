# -*- coding: utf-8 -*-
# G-3 ㉯ · ㉰ 구조 수치 (로컬): 64³ 점유(디코더 > 0, np.packbits)에서
#  점유 칸 수 · 속 채움 비율 = 점유 칸 / (64³ − 바깥에서 닿는 빈 칸)  (바깥 = 격자 경계에 닿은 빈 칸의 6-연결 덩어리, flood fill)
#  → 1이면 속이 꽉 참, 작을수록 속 빈 껍데기. 구조: GT(zgt 디코드) · 고정(S-3 1번 토큰, 1단계) · A(ft_A, 1단계), train 차 20 GT
# 사용: python -I -X utf8 g3_an.py
import os, json, numpy as np
from scipy import ndimage
S = r'C:\Users\jinsw712\Desktop\Files\EEG\.보고 자료\261202_결과모음\_src\G-3\prism_g3'
L = r'C:\Users\jinsw712\Desktop\Files\EEG\mind_neural3d\prism_fmri\g3'
CAT = dict(l.split() for l in open(L + r'\g3_test16_cat.tsv') if l.strip()); TR = [l.strip() for l in open(L + r'\g3_train_car20.txt') if l.strip()]
def occ(d, u): return np.unpackbits(np.load(f'{S}/{d}/occ/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
def stat(o):
    lab, _ = ndimage.label(~o)   # 6-연결
    b = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    outside = np.isin(lab, b[b > 0]); solid = 64 ** 3 - outside.sum(); n = int(o.sum())
    return n, (n / solid if solid else float('nan')), int(solid - n)   # 점유 · 속 채움 비율 · 갇힌 빈 칸
R = {}
for u, c in CAT.items():
    R[u] = {'cat': c, **{m: dict(zip(('n', 'fill', 'hole'), stat(occ(d, u)))) for m, d in (('gt', 'ss_gt'), ('fixed', 'ss_fixed'), ('A', 'ss_A'))}}
    g, a = occ('ss_gt', u), occ('ss_A', u); f = occ('ss_fixed', u)
    R[u]['iou_A_gt'] = float((g & a).sum() / max((g | a).sum(), 1)); R[u]['iou_fixed_gt'] = float((g & f).sum() / max((g | f).sum(), 1))
T = {u: {'cat': 'car(train)', 'gt': dict(zip(('n', 'fill', 'hole'), stat(occ('ss_gt_train', u))))} for u in TR}
tab = {}
for c in ['car', 'chair', 'sofa', 'cabinet', 'lamp']:
    rr = [r for r in R.values() if r['cat'] == c]
    tab[c] = {m: {k: float(np.mean([r[m][k] for r in rr])) for k in ('n', 'fill', 'hole')} for m in ('gt', 'fixed', 'A')} | {'n_obj': len(rr), 'iou_A_gt': float(np.mean([r['iou_A_gt'] for r in rr])), 'iou_fixed_gt': float(np.mean([r['iou_fixed_gt'] for r in rr]))}
tab['car(train) GT'] = {'gt': {k: float(np.mean([r['gt'][k] for r in T.values()])) for k in ('n', 'fill', 'hole')}, 'n_obj': len(T)}
for c, v in tab.items():
    print(f"{c:14s} n={v['n_obj']:2d} | " + ' | '.join(f"{m} 점유 {v[m]['n']:.0f} 속채움 {v[m]['fill']:.3f}" for m in ('gt', 'fixed', 'A') if m in v) + (f" | IoU(GT) 고정 {v['iou_fixed_gt']:.3f} A {v['iou_A_gt']:.3f}" if 'iou_A_gt' in v else ''))
print('차 물체별 (GT · 고정 · A 속 채움):')
for u, r in R.items():
    if r['cat'] == 'car': print(' ', u[:8], round(r['gt']['fill'], 3), round(r['fixed']['fill'], 3), round(r['A']['fill'], 3), '| 점유', r['gt']['n'], r['fixed']['n'], r['A']['n'])
json.dump({'per_obj': R, 'train_car': T, 'by_cat': tab}, open(S + r'\..\g3_an.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
