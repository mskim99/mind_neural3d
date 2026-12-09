# G-19: 가이던스 목표 json — own = 그 물체 GT 점유 Uni3D(상한), other = 같은 category 다른 train 물체(train 검증 104 밖, seed 0) Uni3D(대조)
# 사용: python g19_prep.py <gt emb npz> <train104.txt> <out 폴더>
import sys, os, json, numpy as np
GE, LST, O = sys.argv[1:4]; os.makedirs(f'{O}/emb', exist_ok=True); Z = np.load(GE); names = [str(x) for x in Z['name']]; gi = {k: i for i, k in enumerate(names)}
keys = [l.strip() for l in open(LST) if l.strip()]; held = set(keys); rng = np.random.default_rng(0); own, oth, info = {}, {}, {}
for k in keys:
    c, u = k.split('/'); np.save(f'{O}/emb/{u}_own.npy', Z['emb'][gi[k]]); own[u] = f'{O}/emb/{u}_own.npy'
    pool = [n for i, n in enumerate(names) if n.split('/')[0] == c and n not in held and Z['ok'][i]]; o = pool[rng.integers(len(pool))]
    np.save(f'{O}/emb/{u}_other.npy', Z['emb'][gi[o]]); oth[u] = f'{O}/emb/{u}_other.npy'; info[u] = o
json.dump(own, open(f'{O}/guide_own.json', 'w'), indent=0); json.dump(oth, open(f'{O}/guide_other.json', 'w'), indent=0); json.dump(info, open(f'{O}/other_pick.json', 'w'), indent=0)
print('G19_PREP', len(own), file=sys.stderr)
