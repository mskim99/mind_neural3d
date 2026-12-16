# G-27 관문 A · B (12-12): 1단계 점유(<폴더>/<uid>.npy packbits 64³, TRELLIS 좌표) vs GT 64³(shape_targets/voxels, g14_iou.py와 같은 축 변환)
#  IoU · 위축 90° 회전 최대 · 덩어리 수(26-이웃) · 칸 수 + "자기 GT가 같은 범주 다른 test GT보다 가까운 비율"(다른 GT 7개와 양자택일, 같으면 0.5)
#  --comp가 있으면 Semantic 범주를 맞힌 물체만 따로
# 사용: python g27_iou.py <out.json> <test_list.txt(synset/uid)> <voxels 폴더> [--comp components.npz] 이름=<폴더> ...
import sys, os, json
import numpy as np
from scipy import ndimage
args = sys.argv[1:]; comp = None
if '--comp' in args: i = args.index('--comp'); comp = args[i + 1]; del args[i:i + 2]
O, TL, T = args[:3]; SETS = dict(x.split('=', 1) for x in args[3:])
ld = lambda f: np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
K = [l.strip() for l in open(TL) if l.strip()]; U = [k.split('/')[1] for k in K]; CAT = {k.split('/')[1]: k.split('/')[0] for k in K}
G = {u: np.flip(ld(f'{T}/{u}.npy').transpose(0, 2, 1), axis=1) for u in U}
OK = None
if comp:
    c = np.load(comp, allow_pickle=True); nm = [str(x).split('/')[-1] for x in c['name']]
    OK = {u: bool(p == t) for u, p, t in zip(nm, c['cls_pred'], c['cls'])}
R = {}
for n, d in SETS.items():
    r = {}
    for u in U:
        f = f'{d}/{u}.npy'
        if not os.path.exists(f): continue
        o = ld(f); s = iou(G[u], o); oth = [v for v in U if v != u and CAT[v] == CAT[u]]
        w = [1.0 if s > iou(G[v], o) else 0.5 if s == iou(G[v], o) else 0.0 for v in oth]
        r[u] = {'iou': round(s, 4), 'iou_rot': round(max(iou(G[u], np.rot90(o, k, axes=(0, 1))) for k in range(4)), 4), 'n': int(o.sum()),
                'cc': int(ndimage.label(o, np.ones((3, 3, 3)))[1]), 'self_win': round(float(np.mean(w)), 4) if w else None, 'cat': CAT[u], 'cat_ok': OK.get(u) if OK else None}
    R[n] = r
    if not r: continue
    m = lambda key, sub=None: float(np.mean([v[key] for u, v in r.items() if (sub is None or sub(v)) and v[key] is not None]))
    line = f'{n}: {len(r)}개 · IoU {m("iou"):.4f} · 회전 최대 {m("iou_rot"):.4f} · 자기 GT 비율 {m("self_win"):.4f} · 덩어리 {m("cc"):.2f} · 칸 {m("n"):.0f} · 빈 {sum(v["n"] == 0 for v in r.values())}'
    if OK:
        k = sum(1 for v in r.values() if v['cat_ok'])
        line += f' | 범주 맞힘 {k}개: IoU {m("iou", lambda v: v["cat_ok"]):.4f} · 자기 GT 비율 {m("self_win", lambda v: v["cat_ok"]):.4f}'
    print(line, flush=True)
json.dump(R, open(O, 'w'), indent=0)
