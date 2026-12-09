# G-19f: 1단계 점유에서 가장 큰 연결 성분만 남김(26-이웃, g19_score.py와 같은 연결) → <set>_lcc/<uid>/occ.npy (+ guide.json 복사)
# 사용: python g19f_clean.py <set 폴더> ...
import sys, os, shutil, json, numpy as np
from scipy import ndimage
for d in sys.argv[1:]:
    o2 = d.rstrip('/') + '_lcc'; n_cc, n_empty, removed = [], 0, []
    for u in sorted(os.listdir(d)):
        f = f'{d}/{u}/occ.npy'
        if not os.path.exists(f): continue
        o = np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool); lab, n = ndimage.label(o, np.ones((3, 3, 3))); n_cc.append(n)
        if n == 0: n_empty += 1; k = o
        else: sz = ndimage.sum(o, lab, range(1, n + 1)); k = lab == (int(np.argmax(sz)) + 1); removed.append(float(1 - k.sum() / o.sum()))
        os.makedirs(f'{o2}/{u}', exist_ok=True); np.save(f'{o2}/{u}/occ.npy', np.packbits(k.reshape(-1)))
        if os.path.exists(f'{d}/{u}/guide.json'): shutil.copy(f'{d}/{u}/guide.json', f'{o2}/{u}/guide.json')
    print(os.path.basename(d), json.dumps({'n': len(n_cc), 'cc_mean': round(float(np.mean(n_cc)), 2), 'multi_cc': int(sum(x > 1 for x in n_cc)), 'empty': n_empty, 'removed_frac_mean': round(float(np.mean(removed)), 4)}), flush=True)
