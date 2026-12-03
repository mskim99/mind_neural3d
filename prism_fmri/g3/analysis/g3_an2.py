# -*- coding: utf-8 -*-
# G-3 보충: 속 채움 비율이 '껍데기가 새는지'를 재는지 확인 — 점유를 1칸 닫기(binary_closing) 한 뒤 속 채움 비율 + 바깥 표면 6-이웃 중 빈 칸 비율
import numpy as np, json
from scipy import ndimage
S = r'C:\Users\jinsw712\Desktop\Files\EEG\.보고 자료\261202_결과모음\_src\G-3\prism_g3'
L = r'C:\Users\jinsw712\Desktop\Files\EEG\mind_neural3d\prism_fmri\g3'
CAT = dict(l.split() for l in open(L + r'\g3_test16_cat.tsv') if l.strip())
def occ(d, u): return np.unpackbits(np.load(f'{S}/{d}/occ/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
def fill(o):
    lab, _ = ndimage.label(~o); b = np.unique(np.concatenate([x.ravel() for x in (lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[:, :, 0], lab[:, :, -1])]))
    solid = 64 ** 3 - np.isin(lab, b[b > 0]).sum(); return o.sum() / solid
def comps(o): return ndimage.label(o, structure=np.ones((3, 3, 3)))[1]
out = {}
for c in ['car', 'chair', 'sofa', 'cabinet', 'lamp']:
    us = [u for u, k in CAT.items() if k == c]; out[c] = {}
    for m, d in (('gt', 'ss_gt'), ('fixed', 'ss_fixed'), ('A', 'ss_A')):
        os_ = [occ(d, u) for u in us]
        out[c][m] = dict(fill_closed=float(np.mean([fill(ndimage.binary_closing(o, iterations=1)) for o in os_])), n_comp=float(np.mean([comps(o) for o in os_])))
    print(c, ' | '.join(f"{m} 닫은 뒤 속채움 {v['fill_closed']:.3f} 덩어리 {v['n_comp']:.1f}" for m, v in out[c].items()))
json.dump(out, open(S + r'\..\g3_an2.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
