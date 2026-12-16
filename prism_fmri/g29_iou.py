# G-29 (12-12): g27_iou.py와 같은 계산을 GT 두 종류(원래 GT · 겉면 GT)로. 1단계 점유 = <폴더>/<uid>/occ.npy 또는 <폴더>/<uid>.npy (packbits 64³, TRELLIS 좌표)
#  GT 64³(packbits)는 g14_iou.py · g27_iou.py와 같은 축 변환. 자기 GT 비율 = 같은 범주 다른 test GT 7개와 양자택일(같으면 0.5)
# 사용: python g29_iou.py <out.json> <test_list.txt(synset/uid)> <원래 GT 폴더> <겉면 GT 폴더> 이름=<폴더> ...
import sys, os, json
import numpy as np
from scipy import ndimage
O, TL, T0, T1 = sys.argv[1:5]; SETS = dict(x.split('=', 1) for x in sys.argv[5:])
ld = lambda f: np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
K = [l.strip() for l in open(TL) if l.strip()]; U = [k.split('/')[1] for k in K]; CAT = {k.split('/')[1]: k.split('/')[0] for k in K}
GT = {g: {u: np.flip(ld(f'{T}/{u}.npy').transpose(0, 2, 1), axis=1) for u in U} for g, T in (('orig', T0), ('surf', T1))}
def occ(d, u):
    for f in (f'{d}/{u}/occ.npy', f'{d}/{u}.npy'):
        if os.path.exists(f): return ld(f)
R = {}
for n, d in SETS.items():
    r = {}
    for u in U:
        o = occ(d, u)
        if o is None: continue
        oth = [v for v in U if v != u and CAT[v] == CAT[u]]; e = {'cat': CAT[u], 'n': int(o.sum()), 'cc': int(ndimage.label(o, np.ones((3, 3, 3)))[1])}
        for g, G in GT.items():
            s = iou(G[u], o); w = [1.0 if s > iou(G[v], o) else 0.5 if s == iou(G[v], o) else 0.0 for v in oth]
            e[f'iou_{g}'] = round(s, 4); e[f'self_{g}'] = round(float(np.mean(w)), 4)
        r[u] = e
    R[n] = r
    if not r: print(f'{n}: 없음', flush=True); continue
    m = lambda k: float(np.mean([v[k] for v in r.values()]))
    print(f'{n}: {len(r)}개 · IoU 원래 {m("iou_orig"):.4f} 겉면 {m("iou_surf"):.4f} · 자기 GT 비율 원래 {m("self_orig"):.4f} 겉면 {m("self_surf"):.4f} · 덩어리 {m("cc"):.2f} · 칸 {m("n"):.0f} · 빈 {sum(v["n"] == 0 for v in r.values())}', flush=True)
json.dump(R, open(O, 'w'), indent=0)
