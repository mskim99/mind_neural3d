# -*- coding: utf-8 -*-
# 11-30 V-18b: 이미지 쌍 조향에 쓸 학습 물체 프레임 목록 (로컬, CPU) → data/v18b/pairs.json — test 물체는 쓰지 않음 (누설)
#  ⑤ s5: 범주마다 학습 물체 K개 (train 목록 순서에서 고르게), 물체마다 자극 프레임 1장 (뷰 i mod 6 = 영상 0 · 32 · … · 160 프레임을 돌아가며)
#        → 서버에서 같은 프레임의 고주파 강조판(sharp) 대 흐림판(blur)
#  ⑥ s6: 범주마다 학습 물체 중 정답 세부 값(app_target app[:,0] = PC1, 범주 평균 뺌 · σ) 상위 K개 대 하위 K개, 프레임 0
#  항목 = "<uid>/<뷰>" (서버 $TGT/frames/<uid>/<뷰>.png)
# 사용: python -I v18b_pairs.py --app …/F-1/app_target.npz --train …/core_train_list.txt --out data/v18b/pairs.json [--K 8]
import json, argparse, numpy as np
p = argparse.ArgumentParser()
p.add_argument('--app', required=True); p.add_argument('--train', required=True); p.add_argument('--out', required=True); p.add_argument('--K', type=int, default=8)
a = p.parse_args()
A = np.load(a.app); key = [str(k) for k in A['keys']]; PC1 = dict(zip(key, A['app'][:, 0].astype(float))); OK = dict(zip(key, A['ok'].astype(bool)))
TR = [l.strip() for l in open(a.train) if l.strip()]
R = {'_': f'V-18b 학습 물체 프레임 쌍, K={a.K}, test 물체 없음', 's5': {}, 's6': {}}
for syn in sorted({k.split('/')[0] for k in TR}):
    L = [k for k in TR if k.startswith(syn + '/') and OK.get(k, False)]
    idx = np.linspace(0, len(L) - 1, a.K).round().astype(int)
    R['s5'][syn] = [f"{L[j].split('/')[1]}/{i % 6}" for i, j in enumerate(idx)]
    S = sorted(L, key=lambda k: PC1[k])
    R['s6'][syn] = {'plus': [f"{k.split('/')[1]}/0" for k in S[::-1][:a.K]], 'minus': [f"{k.split('/')[1]}/0" for k in S[:a.K]],
                    'pc1_plus': round(float(np.mean([PC1[k] for k in S[::-1][:a.K]])), 3), 'pc1_minus': round(float(np.mean([PC1[k] for k in S[:a.K]])), 3), 'n_train': len(L)}
    print(syn, len(L), R['s6'][syn]['pc1_plus'], R['s6'][syn]['pc1_minus'])
assert not {x.split('/')[0] for x in sum([v for v in R['s5'].values()], [])} & {l.strip().split('/')[1] for l in open(a.train.replace('train', 'test')) if l.strip()}, 'test 물체 섞임'
json.dump(R, open(a.out, 'w'), indent=1); print('saved', a.out)
