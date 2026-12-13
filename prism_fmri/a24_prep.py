# -*- coding: utf-8 -*-
# A-24 생성 입력 (12-14 총괄 인계, 사용자 확인 02:27): A-22 범주 안 섞기 대조를 피험자 6 · 8로 — 세밀함 α만 바꾼 조향 세트 다섯
#  바탕 = G-33 얼린 원본과 같은 문장 · 조향(prism_s3/s<k>: 바탕 "a {예측 범주}" + 세밀함 쌍 하나, 밝기 쌍 없음)
#  none = α 0 (조향 없음) · br = 갈래 값 그대로(steer.json α = 0.5 × clip(머리 z, ±2)) · brsh = br α를 예측 범주 안에서 섞음
#  cx = 피질 원 신호 값(a22_read.py ㉠: train에서만 맞춘 커널 릿지) → α = 0.5 × clip(z, ±2) · cxsh = cx α를 예측 범주 안에서 섞음
#  섞는 묶음 = 문장의 예측 범주(GT 범주 아님, 인계 "섞는 짝은 예측값만으로"), seed 0 순열 — A-22는 GT 범주 안에서 섞었음 (다른 점)
# 사용: python a24_prep.py <steer.json> <prompt_text.json> <a22_sub-000k.npz> <출력 폴더>
import sys, json, copy, numpy as np
SJ, PJ, NZ, O = sys.argv[1:5]
S = json.load(open(SJ, encoding='utf-8')); P = json.load(open(PJ, encoding='utf-8')); z = np.load(NZ, allow_pickle=True)
names = [str(k).split('/')[-1] for k in z['name_te']]; assert set(names) == set(S) == set(P), '이름 안 맞음'
A_br = {u: float(S[u]['alpha']) for u in names}; A_cx = {u: round(0.5 * float(np.clip(v, -2, 2)), 4) for u, v in zip(names, z['z_cx_te'])}
def shuf(A):
    rng = np.random.default_rng(0); R = {}
    for c in sorted(set(P.values())):
        g = [u for u in names if P[u] == c]; pm = [g[i] for i in rng.permutation(len(g))]
        for u, v in zip(g, pm): R[u] = A[v]
    return R
def put(A):
    R = {}
    for u in names:
        r = copy.deepcopy(S[u]); r['alpha'] = A[u]; r['z'] = round(A[u] / 0.5, 4); R[u] = r
    return R
runs = {'none': put({u: 0.0 for u in names}), 'br': put(A_br), 'brsh': put(shuf(A_br)), 'cx': put(A_cx), 'cxsh': put(shuf(A_cx))}
json.dump(runs, open(f'{O}/runs_a24.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
open(f'{O}/names.txt', 'w').write('\n'.join(names) + '\n')
ab, ac = np.array([A_br[u] for u in names]), np.array([A_cx[u] for u in names]); sb, sc = shuf(A_br), shuf(A_cx)
print(f'A24_PREP 예측 범주 {len(set(P.values()))}개 | 갈래 |α| {np.abs(ab).mean():.3f} · 피질 |α| {np.abs(ac).mean():.3f} · r(피질, 갈래) {np.corrcoef(ab, ac)[0, 1]:.3f}'
      f' | 섞음 r 갈래 {np.corrcoef(ab, [sb[u] for u in names])[0, 1]:.3f} · 피질 {np.corrcoef(ac, [sc[u] for u in names])[0, 1]:.3f}')
