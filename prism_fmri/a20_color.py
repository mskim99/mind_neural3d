# A-20: GLB baseColor 텍스처(0이 아닌 화소)의 평균 L* · 평균 채도 C*(√(a*² + b*²)) · 평균 a* · b*(색상각) — sRGB → CIELAB D65
# 사용 (meshgen venv): python a20_color.py <out.json> <이름=gen 폴더> ... [--names 목록]
import sys, os, glob, json, numpy as np, trimesh
args = [x for x in sys.argv[2:] if not x.startswith('--names')]; NF = [x.split('=', 1)[1] for x in sys.argv[2:] if x.startswith('--names=')]
names = [l.strip() for l in open(NF[0]) if l.strip()] if NF else None
def lab(glb):
    s = trimesh.load(glb, force='scene'); px = []
    for g in s.geometry.values():
        t = getattr(getattr(g.visual, 'material', None), 'baseColorTexture', None)
        if t is not None: q = np.asarray(t.convert('RGB')).reshape(-1, 3).astype(np.float64) / 255; px.append(q[q.sum(1) > 0])
    c = np.concatenate(px); lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]); xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116); L = 116 * f[:, 1] - 16; A = 500 * (f[:, 0] - f[:, 1]); B = 200 * (f[:, 1] - f[:, 2])
    return {'L': round(float(L.mean()), 2), 'C': round(float(np.sqrt(A ** 2 + B ** 2).mean()), 2), 'a': round(float(A.mean()), 2), 'b': round(float(B.mean()), 2)}
R = {}
for spec in args:
    n, d = spec.split('=', 1); r = {}
    for f in sorted(glob.glob(f'{d}/*/*.glb')):
        u = os.path.basename(os.path.dirname(f))
        if names is None or u in names: r[u] = lab(f)
    R[n] = r; print(n, len(r), 'L*', round(np.mean([v['L'] for v in r.values()]), 2), 'C*', round(np.mean([v['C'] for v in r.values()]), 2), file=sys.stderr, flush=True)
json.dump(R, open(sys.argv[1], 'w'), indent=0)
