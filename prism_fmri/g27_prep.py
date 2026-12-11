# G-27 ⓪ (12-12): 학습 · 검증 물체 목록 — core_train 중 GT 구조 잠재가 있는 것, test 104와 겹침 0 확인, 범주별 10 %(반올림, 최소 1)를 검증으로 (seed 0)
# 사용: python g27_prep.py <annotations 폴더> <zgt 폴더> <out 폴더>
import sys, os, json
import numpy as np
A, Z, O = sys.argv[1:4]; os.makedirs(O, exist_ok=True)
rd = lambda f: [l.strip() for l in open(os.path.join(A, f)) if l.strip()]
tr, te = rd('core_train_list.txt'), rd('core_test_list.txt')
tru, teu = {k.split('/')[1] for k in tr}, {k.split('/')[1] for k in te}
ov = tru & teu; assert not ov, f'train · test 겹침 {len(ov)}'
noz = [k for k in tr if not os.path.exists(f'{Z}/{k.split("/")[1]}.npy')]
keep = [k for k in tr if k not in noz]
byc = {}
for k in keep: byc.setdefault(k.split('/')[0], []).append(k.split('/')[1])
rg = np.random.default_rng(0); val, trn, per = [], [], {}
for c in sorted(byc):
    us = sorted(byc[c]); nv = max(1, int(round(len(us) * 0.1))); p = rg.permutation(len(us))
    v = sorted(us[i] for i in p[:nv]); val += v; trn += [u for u in us if u not in v]; per[c] = [len(us), nv]
open(f'{O}/train_uids.txt', 'w').write('\n'.join(trn) + '\n'); open(f'{O}/val_uids.txt', 'w').write('\n'.join(val) + '\n')
open(f'{O}/test_uids.txt', 'w').write('\n'.join(k.split('/')[1] for k in te) + '\n')
S = {'core_train': len(tr), 'core_test': len(te), 'overlap': len(ov), 'no_zgt': [k for k in noz], 'train': len(trn), 'val': len(val), 'per_cat_n_val': per}
json.dump(S, open(f'{O}/split.json', 'w'), indent=1)
print('G27_PREP', json.dumps({k: v for k, v in S.items() if k != 'per_cat_n_val'}, ensure_ascii=False), flush=True)
