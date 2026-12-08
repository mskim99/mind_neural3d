# A-19 생성 준비 (12-08): A-19 모델 추론 components.npz → 문장 "a {예측 category}" + 쌍 1 세밀함 조향(α = 0.5 × clip(app[0], ±2), 밝기 성분 뺌) + 밝기 쌍 β_i
#  β_i = L*⁻¹(예측 렌더 밝기_i), L*(β)는 5090 A-18 곡선(점 사이 선형 보간), 0 ~ 1.2에서 자름. 예측 렌더 밝기 = bri × train sd + train 평균 (a19_target 척도)
# 사용: python a19_prep.py <components.npz> <bri_target.json> <beta_curve.json> <출력 폴더>
import sys, json, numpy as np
C, TJ, BJ, O = sys.argv[1:5]
NM = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
      '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}   # E-2 · P-10과 같은 낱말
d = np.load(C, allow_pickle=True); cl = [str(c) for c in d['classes']]; T = json.load(open(TJ)); B = json.load(open(BJ))
bx, by = np.array(B['beta'], float), np.array(B['L'], float); o = np.argsort(by)
pt, st, info = {}, {}, {}
for n, cp, ap, br in zip(d['name'], d['cls_pred'], d['app'], d['bri']):
    u = str(n).split('/')[-1]; an = NM[cl[int(cp)]]; cat = an.split(' ', 1)[1]; z = float(ap[0]); L = float(br) * T['train_sd'] + T['train_mean']
    beta = float(np.clip(np.interp(L, by[o], bx[o]), 0, 1.2)); pt[u] = an
    st[u] = {'branches': [{'plus': f'{an} with fine surface details and patterns', 'minus': f'{an} with a smooth plain surface', 'alpha': round(0.5 * float(np.clip(z, -2, 2)), 4), 'z': round(z, 4), 'ortho_to': 1},
                          {'plus': f'a light-colored {cat}', 'minus': f'a dark-colored {cat}', 'alpha': round(beta, 4)}]}
    info[u] = {'bri_z': round(float(br), 4), 'L_pred': round(L, 2), 'beta': round(beta, 4)}
json.dump(pt, open(f'{O}/prompt_text.json', 'w'), indent=0); json.dump({'a19': st}, open(f'{O}/steer_runs.json', 'w'), indent=0); json.dump(info, open(f'{O}/beta_i.json', 'w'), indent=0)
b = np.array([v['beta'] for v in info.values()]); Lp = np.array([v['L_pred'] for v in info.values()])
print(f'A19_PREP {len(info)} · 예측 렌더 L* {Lp.mean():.1f} ± {Lp.std():.1f} ({Lp.min():.1f} ~ {Lp.max():.1f}) · β_i {b.mean():.3f} ± {b.std():.3f} ({b.min():.3f} ~ {b.max():.3f})')
