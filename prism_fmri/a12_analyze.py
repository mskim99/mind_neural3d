# -*- coding: utf-8 -*-
# A12 · A11 분석 (CPU): 평가 번들 출력(out/<이름>)에서 8지표 · 물체별 CD 짝 차 · 평균 밝기 · 채도 · CLIP 범주
#  평균 밝기 = R2 0번 뷰 전경(알파 > 127) RGB 평균 0 ~ 255 (A06 식), 채도 = 같은 화소 (max − min RGB) / 255 평균 (G-20s), C* = CIELAB √(a² + b²) 평균
#  짝 차 = 물체별 (세트 − 기준), 95 % 구간 = 물체 다시 뽑기 5,000번. CD 물체 값 = dist_perobj.csv의 seed 평균
# 사용: python a12_analyze.py --fe <fair_eval/out> --clip 이름=clip.json … --sets 이름=out이름 … --pairs 가-나 … --out <json>
import os, csv, json, argparse, numpy as np
from PIL import Image
p = argparse.ArgumentParser(); p.add_argument('--fe', required=True); p.add_argument('--sets', nargs='+', required=True); p.add_argument('--clip', nargs='*', default=[])
p.add_argument('--pairs', nargs='*', default=[]); p.add_argument('--out', required=True); p.add_argument('--keys', required=True); p.add_argument('--ann', required=True)
a = p.parse_args()
keys = [l.strip() for l in open(a.keys) if l.strip()]
SYN = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}


def srgb2lab(rgb):
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883]); f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def boot(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]; rg = np.random.default_rng(0); b = d[rg.integers(0, len(d), (5000, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int((d < 0).sum()), int(len(d))]


R = {}
for s in a.sets:
    nm, on = s.split('='); O = f'{a.fe}/{on}'; v = {}
    for l in open(f'{O}/values.txt'):
        t = l.strip().split('\t')
        if len(t) == 2:
            try: v[t[0]] = float(t[1])
            except ValueError: pass
    cd = {}
    for r in csv.DictReader(open(f'{O}/dist_perobj.csv')): cd.setdefault(r['uid'], []).append(float(r['CD']))
    cd = {u: float(np.mean(x)) for u, x in cd.items()}
    br, sat, C = {}, {}, {}
    for u in keys:
        f = f'{O}/render_R2/{u}/0.png'
        if not os.path.exists(f): continue
        x = np.asarray(Image.open(f).convert('RGBA')).astype(np.float32); m = x[..., 3] > 127
        if not m.any(): continue
        rgb = x[..., :3][m]; br[u] = float(rgb.mean()); sat[u] = float(((rgb.max(1) - rgb.min(1)) / 255).mean())
        lab = srgb2lab(rgb[::4] / 255); C[u] = float(np.sqrt(lab[:, 1] ** 2 + lab[:, 2] ** 2).mean())
    R[nm] = {'vals': {k: v.get(k) for k in ('R2|2way', 'R2|10way', 'R2|LPIPS', 'R2|PSNR', 'R2|SSIM', 'CD', 'EMD', 'FPD')}, 'cd': cd, 'br': br, 'sat': sat, 'C': C,
             'bright': float(np.mean(list(br.values()))), 'satm': float(np.mean(list(sat.values()))), 'Cm': float(np.mean(list(C.values())))}
cat = {}
for e in a.clip:
    nm, f = e.split('='); J = json.load(open(f)); R[nm]['clipacc'] = float(np.mean([J[u]['pred'] == SYN[u] for u in keys if u in J]))
for nm in R:
    print(f"[set] {nm} | " + ' · '.join(f'{k.split("|")[-1]} {v:.4f}' for k, v in R[nm]['vals'].items() if v is not None) + (f" · CLIP {R[nm]['clipacc']:.3f}" if 'clipacc' in R[nm] else '') + f" | 밝기 {R[nm]['bright']:.1f} · 채도 {R[nm]['satm']:.3f} · C* {R[nm]['Cm']:.2f}", flush=True)
OUT = {'sets': {nm: {k: R[nm][k] for k in ('vals', 'bright', 'satm', 'Cm', 'clipacc') if k in R[nm]} for nm in R}, 'pairs': {}}
for pr in a.pairs:
    x, y = pr.split('-'); U = [u for u in keys if u in R[x]['cd'] and u in R[y]['cd']]
    OUT['pairs'][pr] = {'CD': boot([R[x]['cd'][u] - R[y]['cd'][u] for u in U]), 'bright': boot([R[x]['br'][u] - R[y]['br'][u] for u in U if u in R[x]['br'] and u in R[y]['br']]),
                        'sat': boot([R[x]['sat'][u] - R[y]['sat'][u] for u in U if u in R[x]['sat'] and u in R[y]['sat']]), 'C': boot([R[x]['C'][u] - R[y]['C'][u] for u in U if u in R[x]['C'] and u in R[y]['C']])}
    print(f'[pair] {pr} ' + ' | '.join(f'{k} {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]' for k, v in OUT['pairs'][pr].items()), flush=True)
OUT['perobj'] = {nm: {'br': R[nm]['br'], 'sat': R[nm]['sat'], 'C': R[nm]['C'], 'cd': R[nm]['cd']} for nm in R}
json.dump(OUT, open(a.out, 'w'), indent=1, ensure_ascii=False); print('A12_ANALYZE_DONE', a.out)
