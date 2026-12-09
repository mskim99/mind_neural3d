# A-21 색 측정: <세트>/<uid>/{0..5}.png (RGBA, --snap_alpha) 전경(알파 > 0.95) 픽셀 → CIELAB(D65) 평균 L* · C* = √(a² + b²) 평균 · hue = atan2(평균 b*, 평균 a*) · 평균 Lab(ΔE00용) · 기존 채도(max − min RGB 평균)
# 사용: python a21_color.py <out json> 이름=폴더 ... [--names 목록]
import sys, os, glob, json, numpy as np
from PIL import Image
def lab(rgb):
    c = rgb / 255.0; lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]); xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116); return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)
args = [x for x in sys.argv[2:] if not x.startswith('--names=')]; NF = [x.split('=', 1)[1] for x in sys.argv[2:] if x.startswith('--names=')]
names = [l.strip().split('/')[-1] for l in open(NF[0]) if l.strip()] if NF else None; R = {}
for spec in args:
    n, d = spec.split('=', 1); r = {}
    for od in sorted(glob.glob(f'{d}/*/')):
        u = os.path.basename(od.rstrip('/'))
        if names is not None and u not in names: continue
        px = []
        for f in sorted(glob.glob(f'{od}[0-9].png')):
            im = np.asarray(Image.open(f).convert('RGBA')).astype(np.float64); m = im[..., 3] > 242; px.append(im[m][:, :3])
        if not px: continue
        p = np.concatenate(px); L = lab(p); C = np.sqrt(L[:, 1] ** 2 + L[:, 2] ** 2)
        r[u] = {'L': round(float(L[:, 0].mean()), 2), 'C': round(float(C.mean()), 2), 'a': round(float(L[:, 1].mean()), 2), 'b': round(float(L[:, 2].mean()), 2),
                'hue': round(float(np.degrees(np.arctan2(L[:, 2].mean(), L[:, 1].mean()))), 1), 'sat': round(float((p.max(1) - p.min(1)).mean()), 2), 'npx': int(len(p))}
    R[n] = r; print(n, len(r), 'L*', round(np.mean([v['L'] for v in r.values()]), 2) if r else None, 'C*', round(np.mean([v['C'] for v in r.values()]), 2) if r else None, file=sys.stderr, flush=True)
json.dump(R, open(sys.argv[1], 'w'), indent=0)
