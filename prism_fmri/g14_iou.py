# G-14: 1단계 점유(<세트>/<uid>/occ.npy, TRELLIS 좌표) vs GT 64³(shape_targets/voxels, G-11 · E-2와 같은 축 변환) IoU(+ 위축 90° 회전 최대) · 덩어리 수(26-이웃 연결 성분) · 칸 수
# 사용 (meshgen venv): python g14_iou.py <out.json> 이름=<폴더 패턴, {u} = uid> ...
import sys, os, json, numpy as np
from scipy import ndimage
W = os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++'); T = W + '/data/shape_targets/voxels'
ld = lambda f: np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
O = sys.argv[1]; SETS = dict(x.split('=', 1) for x in sys.argv[2:]); R = {}
U = [l.strip().split('/')[1] for l in open(W + '/data/fMRI-Shape/annotations/core_test_list.txt') if l.strip()]
for n, pat in SETS.items():
    r = {}
    for u in U:
        f = pat.format(u=u)
        if not os.path.exists(f): continue
        o = ld(f); g = np.flip(ld(f'{T}/{u}.npy').transpose(0, 2, 1), axis=1)
        r[u] = {'iou': round(iou(g, o), 4), 'iou_rot': round(max(iou(g, np.rot90(o, k, axes=(0, 1))) for k in range(4)), 4), 'n': int(o.sum()), 'cc': int(ndimage.label(o, np.ones((3, 3, 3)))[1])}
    R[n] = r
    if r: print(f'{n}: {len(r)}개 · IoU {np.mean([v["iou"] for v in r.values()]):.4f} · 회전 최대 {np.mean([v["iou_rot"] for v in r.values()]):.4f} · 덩어리 평균 {np.mean([v["cc"] for v in r.values()]):.2f} · 칸 {np.mean([v["n"] for v in r.values()]):.0f} · 빈 형상 {sum(v["n"] == 0 for v in r.values())}', flush=True)
json.dump(R, open(O, 'w'), indent=0)
