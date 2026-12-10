# -*- coding: utf-8 -*-
# A-22 ① 생성 입력 (12-11): 기준 조향표(a18_s3_b06: 세밀함 갈래 0 + 밝기 쌍 ① β 0.6)에서 세밀함 α만 바꾼 세트
#  br   = 갈래 값 그대로 (5090에서 다시 생성 — 다른 세트와 같은 서버 · 같은 토큰)
#  cx   = 피질 원 신호 값 z_cx → α = 0.5 × clip(z, ±2) (지금 모델의 세밀함 조향 식 그대로, f1_steer_json k 0.5)
#  cxsh = cx α를 정답 범주 안에서 섞음 (seed 0, 분포 같고 물체 대응만 깨짐)
#  knob = 고른 물체 몇 개에 α −1 · +1 (손잡이 끝값 = 0.5 × ±2; α 0 = AB-3 Appearance 끔 세트)
# 사용: python a22_prep.py <runs_s3_b06_0.6.json> <a22_sub-0001.npz> <출력 폴더> [knob 물체 수 per 범주 개수=6]
import sys, json, copy, numpy as np
RJ, NZ, O = sys.argv[1:4]; NK = int(sys.argv[4]) if len(sys.argv) > 4 else 6
B = json.load(open(RJ, encoding='utf-8'))['s3_b06']; z = np.load(NZ, allow_pickle=True)
names = [str(k).split('/')[-1] for k in z['name_te']]; cat = [str(c) for c in z['cat_te']]; zc = z['z_cx_te']
A = {u: round(0.5 * float(np.clip(v, -2, 2)), 4) for u, v in zip(names, zc)}
rng = np.random.default_rng(0); SH = {}
for c in sorted(set(cat)):
    g = [u for u, cc in zip(names, cat) if cc == c]; pm = [g[i] for i in rng.permutation(len(g))]
    for u, v in zip(g, pm): SH[u] = A[v]
def put(alpha):
    R = {}
    for u in B:
        r = copy.deepcopy(B[u]); r['branches'][0]['alpha'] = alpha[u]; r['branches'][0]['z'] = round(alpha[u] / 0.5, 4); R[u] = r
    return R
runs = {'br': copy.deepcopy(B), 'cx': put(A), 'cxsh': put(SH)}
json.dump(runs, open(f'{O}/runs_a22.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
# 손잡이 예시: 정답 세밀함(y_te_raw, 전체 표준화 s₁) 가운데쯤 물체를 범주마다 하나씩, 물체 수 많은 범주부터 NK개 (생성 결과를 보고 고르지 않음)
yr = z['y_te_raw']; ok = z['ok_te']; byc = {}
for u, c, y, k in zip(names, cat, yr, ok):
    if k: byc.setdefault(c, []).append((y, u))
pick = []
for c in sorted(byc, key=lambda c: -len(byc[c]))[:NK]:
    g = sorted(byc[c]); pick.append(g[len(g) // 2][1])
kn = {f'knob_{t}': {u: put({**{x: 0.0 for x in B}, u: s})[u] for u in pick} for t, s in (('m1', -1.0), ('p1', 1.0))}
json.dump(kn, open(f'{O}/runs_knob.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
open(f'{O}/knob_names.txt', 'w').write('\n'.join(pick) + '\n')
al = np.array(list(A.values())); hb = np.array([B[u]['branches'][0]['alpha'] for u in names])
print(f'A22_PREP cx α {al.min():.2f} ~ {al.max():.2f} |α| {np.abs(al).mean():.3f} · 갈래 |α| {np.abs(hb).mean():.3f} · r(cx α, 갈래 α) {np.corrcoef(al, hb)[0, 1]:.3f} | 섞음 r(cx, cxsh) {np.corrcoef(al, [SH[u] for u in names])[0, 1]:.3f} | 손잡이 {pick}')
