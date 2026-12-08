# A-20 요약: 쌍 · β별 8개 평균 L* · C* · 색상각 변화(P-10 대비) + 텍스처 미리보기(P-10 · A-18 β1 · 후보)
import sys, json, math, numpy as np, trimesh
from PIL import Image
A, W = sys.argv[1:3]; R = json.load(open(f'{A}/color_t8.json')); P = R['p10']
hue = lambda v: math.degrees(math.atan2(v['b'], v['a']))
Lp = np.mean([v['L'] for v in P.values()]); Cp = np.mean([v['C'] for v in P.values()]); S = {}
for k, r in R.items():
    L = np.mean([v['L'] for v in r.values()]); C = np.mean([v['C'] for v in r.values()]); dh = np.mean([abs((hue(r[u]) - hue(P[u]) + 180) % 360 - 180) for u in r])
    S[k] = {'L': round(L, 2), 'dL': round(L - Lp, 2), 'C': round(C, 2), 'C_ratio': round(C / Cp, 3), 'dhue': round(dh, 1)}; print(k, S[k], file=sys.stderr)
json.dump(S, open(f'{A}/color_t8_summary.json', 'w'), indent=0)
U = [l.strip() for l in open(f'{A}/t8.txt') if l.strip()]
dirs = [('p10', f'{W}/prism_p10/gen'), ('p4_b1', f'{W}/prism_a18/gen/s1_b1'), ('p2_b1', f'{A}/gen/p2_b1'), ('p3_b1', f'{A}/gen/p3_b1'), ('p2_b05', f'{A}/gen/p2_b05')]
rows = []
for n, d in dirs:
    ims = []
    for u in U:
        g = list(trimesh.load(f'{d}/{u}/{u}.glb', force='scene').geometry.values())[0]; ims.append(np.asarray(g.visual.material.baseColorTexture.convert('RGB').resize((160, 160))))
    rows.append(np.concatenate(ims, 1))
Image.fromarray(np.concatenate(rows, 0)).save(f'{A}/t8_tex.png'); print('saved', file=sys.stderr)
