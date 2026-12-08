# G-14 준비 (12-08 총괄 인계, 사용자 확인 13:09): test 물체마다 P-10 sem_vec cos 최대 train 물체(같은 피험자 1번 예측) 검색 + 대조(예측 category 안 train 무작위, seed 0)
#  → --ss_init json 세트 (z = 그 train 물체 GT 구조 잠재 prism_v4/zgt), 검색 표 json
# 사용: python g14_prep.py <feat sub-0001.npz> <P-10 components.npz> <zgt 폴더> <출력 폴더>
import sys, os, json, numpy as np
F, C, Z, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True)
f = np.load(F); c = np.load(C, allow_pickle=True)
ntr = [str(x) for x in f['name_tr']]; nte = [str(x) for x in f['name_te']]
ok = np.array([os.path.exists(f'{Z}/{k.split("/")[1]}.npy') for k in ntr]); ntr = [k for k, m in zip(ntr, ok) if m]
Str = f['sem_tr'][ok].astype(np.float64); Ste = f['sem_te'].astype(np.float64)
Str /= np.linalg.norm(Str, axis=1, keepdims=True); Ste /= np.linalg.norm(Ste, axis=1, keepdims=True); cos = Ste @ Str.T
cls = [str(x) for x in c['classes']]; pred = {str(n).split('/')[1]: cls[int(p)] for n, p in zip(c['name'], c['cls_pred'])}
ctr = np.array([k.split('/')[0] for k in ntr]); rng = np.random.default_rng(0); T = {}; S = {'r07': {}, 'r05': {}, 'c05': {}}
for i, k in enumerate(nte):
    gc, u = k.split('/'); j = int(cos[i].argmax()); pc = pred[u]; ru = ntr[j].split('/')[1]
    pool = np.where(ctr == pc)[0]; jr = int(rng.choice(pool)); rr = ntr[jr].split('/')[1]
    T[u] = {'gt_cat': gc, 'pred_cat': pc, 'ret': ru, 'ret_cat': ctr[j], 'cos': round(float(cos[i, j]), 4), 'ret_eq_pred': bool(ctr[j] == pc), 'ret_eq_gt': bool(ctr[j] == gc), 'rand': rr}
    S['r07'][u] = {'z': f'{Z}/{ru}.npy', 't0': 0.7}; S['r05'][u] = {'z': f'{Z}/{ru}.npy', 't0': 0.5}; S['c05'][u] = {'z': f'{Z}/{rr}.npy', 't0': 0.5}
for k, v in S.items(): json.dump(v, open(f'{O}/ssinit_{k}.json', 'w'), indent=0)
json.dump(T, open(f'{O}/retrieval.json', 'w'), indent=0)
n = len(T); print(f'G14_PREP test {n} · train {len(ntr)} (빠짐 {int((~ok).sum())}) · 검색 category = 예측 category {sum(v["ret_eq_pred"] for v in T.values())}/{n} · = GT category {sum(v["ret_eq_gt"] for v in T.values())}/{n} · 예측 category 정확도 {sum(v["pred_cat"] == v["gt_cat"] for v in T.values())}/{n} · cos 평균 {np.mean([v["cos"] for v in T.values()]):.3f}')
