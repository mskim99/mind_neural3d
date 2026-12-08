# A-17 (12-08): 렌더 폴더(<root>/<이름>/0..5.png)의 물체 영역 평균 L* — logs/bright_sets.py의 obj_stats와 같은 계산 (알파 > 127, 6뷰 평균)
# 사용: python a17_lstat.py <렌더 폴더> [--json out.json]  →  "LSTAT <평균> <물체 수>"
import os, sys, json, numpy as np
from PIL import Image
def lab_L(rgb):
    c = rgb / 255.0; c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    Y = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
    f = np.where(Y > 216 / 24389, np.cbrt(Y), (24389 / 27 * Y + 16) / 116); return 116 * f - 16
def obj_L(d):
    Ls = []
    for v in range(6):
        p = os.path.join(d, f'{v}.png')
        if not os.path.exists(p): continue
        im = np.asarray(Image.open(p).convert('RGBA')).astype(np.float32); a = im[..., 3] > 127
        if a.sum() < 50:
            a = im[..., :3].min(-1) < 250
            if a.sum() < 50: continue
        Ls.append(lab_L(im[..., :3][a]).mean())
    return float(np.mean(Ls)) if Ls else None
R = sys.argv[1]; per = {}
for k in sorted(os.listdir(R)):
    if os.path.isdir(os.path.join(R, k)):
        v = obj_L(os.path.join(R, k))
        if v is not None: per[k] = v
if '--json' in sys.argv: json.dump(per, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=0)
print(f'LSTAT {np.mean(list(per.values())):.3f} {len(per)}', flush=True)
