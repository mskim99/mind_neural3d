# -*- coding: utf-8 -*-
# G-4 ㉯ (로컬): 피험자 1 test 104, λ 0.25 대 얼린(S-3 조향 있음) · A(G-2) — 8지표 + "다른 물체" 비율 (g2_an.py와 같은 셈: Semantic 범주 맞음 중 생성 CLIP 범주 ≠ 정답, 약한 범주 뺀 값 · 포함 값)
# 사용: python -I -X utf8 g4b_an.py
import json, numpy as np
B = r'C:\Users\jinsw712\Desktop\Files\EEG\.보고 자료\261201_결과모음\_src'; G = B + r'\G-2'; G4 = r'C:\Users\jinsw712\Desktop\Files\EEG\.보고 자료\261202_결과모음\_src\G-4'
TE = [l.strip() for l in open(r'C:\Users\jinsw712\Desktop\Files\EEG\DataSet\MinD-3D++\fMRI-Shape\annotations\core_test_list.txt') if l.strip()]
TRUE = {k.split('/')[-1]: k.split('/')[0] for k in TE}; CATS = sorted(set(TRUE.values()))
GT = json.load(open(B + r'\G-1\clip\gt.json')); WEAK = {c for c in CATS if np.mean([GT[u]['pred'] == c for u in TRUE if TRUE[u] == c]) < 0.5}
def vals(p):
    v = {}
    for line in open(p, encoding='utf-8'):
        q = line.split()
        if len(q) >= 2:
            try: v[q[0]] = float(q[1])
            except ValueError: pass
    return v
KEYS = ('R2|2way', 'R2|10way', 'R2|LPIPS', 'R2|PSNR', 'R2|SSIM', 'CD', 'EMD', 'FPD')
V = {'fixed': vals(G + r'\fair_eval_ref\out\yaw_s3st_s1\values.txt'), 'A': vals(G + r'\fair_eval_ref\out\yaw_g2A_s01\values.txt'), 'm025': vals(G4 + r'\fair_eval_ref\out\yaw_g4m025_s01\values.txt')}
Cp = np.load(B + r'\S-3\prism_s3\s1\components.npz'); cu = [str(x).split('/')[-1] for x in Cp['name']]; cls, pred = np.array(Cp['cls']), np.array(Cp['cls_pred'])
n2s = {int(c): TRUE[u] for u, c in zip(cu, cls) if u in TRUE}
C = {'fixed': json.load(open(G + r'\prism_g2\clip\s3st_s01.json')), 'A': json.load(open(G + r'\prism_g2\clip\g2A_s01.json')), 'm025': json.load(open(G4 + r'\prism_g4\clip\g4m025_s01.json'))}
rows = [dict(uid=u, true=t, sem_ok=n2s[int(pred[cu.index(u)])] == t, **{m: C[m][u]['pred'] for m in C}) for u, t in TRUE.items()]
def rate(m, ex):
    rr = [r for r in rows if r['sem_ok'] and not (ex and r['true'] in WEAK)]; n = sum(r[m] != r['true'] for r in rr); return n, len(rr), n / len(rr)
OUT = {'v8': V, 'other_excl_weak': {m: rate(m, True) for m in C}, 'other_all': {m: rate(m, False) for m in C}, 'gen_acc': {m: float(np.mean([r[m] == r['true'] for r in rows])) for m in C},
       'fixed_vs_fixedgen': {m: dict(fixed=sum(r['sem_ok'] and r['fixed'] != r['true'] and r[m] == r['true'] for r in rows), broken=sum(r['sem_ok'] and r['fixed'] == r['true'] and r[m] != r['true'] for r in rows)) for m in ('A', 'm025')}}
print('8지표'); [print(f'  {k:10s}', ' · '.join(f'{m} {V[m][k]:.4f}' for m in V)) for k in KEYS]
print('다른 물체 (약한 범주 뺌)', {m: f'{a}/{b} ({c:.3f})' for m, (a, b, c) in OUT['other_excl_weak'].items()})
print('다른 물체 (포함)', {m: f'{a}/{b} ({c:.3f})' for m, (a, b, c) in OUT['other_all'].items()})
print('생성 범주 정확도', {m: round(v, 3) for m, v in OUT['gen_acc'].items()}, '| 고쳐짐 · 망가짐', OUT['fixed_vs_fixedgen'], '| 약한 범주', WEAK)
json.dump(OUT, open(G4 + r'\g4b_an.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
