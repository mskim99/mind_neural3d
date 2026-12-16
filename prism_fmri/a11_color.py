# -*- coding: utf-8 -*-
# A11 색 · 다양성 지표 (12-16, CPU): 정성용 0번 뷰 렌더(1024², RGBA, 자극 카메라 = 거리 1.5 · FOV 56 · 고도 30 · 방위 0)와 색 있는 자극 프레임 0을 비교
#  전경: 렌더 = 알파 > 127, 자극 프레임 = 흰 배경 문턱 min(RGB) < 235 (trellis_tools dino 기본과 같음). 256²로 줄여 셈 (렌더는 bilinear, 알파도 같이)
#  ① 채도 = 전경 화소 (max − min RGB) / 255 평균 (G-20s · A-21의 "기존 채도"), C* = √(a*² + b*²) 평균 (A-21, sRGB → CIELAB D65)
#  ② 범주 색 분포 거리 = 범주마다 생성물 전경 화소를 모은 64칸 RGB 히스토그램(4 × 4 × 4, A-23 색 히스토그램과 같은 칸) ↔ 같은 범주 train 자극 프레임 0 전경 화소 히스토그램,
#     |차| 합(0 ~ 2). 13 범주 평균. (GT 렌더 R2는 회색 메시라 색 정답으로 못 씀 — A-23 한계 1)
#  ③ 자극 색 오차 = 물체마다 생성물 전경 평균 Lab ↔ 그 물체 test 자극 프레임 0 전경 평균 Lab의 ΔE76
#  ④ 다양성 = 같은 물체 외형 시드 K개(형상 같음) 사이: 평균 Lab의 쌍별 ΔE76 평균 · 평균 색상(hue, a*b* 각도)의 원형 퍼짐(1 − 평균 결과 길이)
#  짝 차 = 물체(또는 범주) 다시 뽑기 5,000번 95 % 구간
# 사용: python a11_color.py --out <json> --frames <shape_targets/frames> --ann <annotations 폴더> --sets 이름=렌더폴더 … [--div 이름=렌더폴더1,렌더폴더2,… …]
import os, sys, glob, json, argparse, numpy as np
from PIL import Image
p = argparse.ArgumentParser()
p.add_argument('--out', required=True); p.add_argument('--frames', required=True); p.add_argument('--ann', required=True)
p.add_argument('--sets', nargs='*', default=[]); p.add_argument('--div', nargs='*', default=[]); p.add_argument('--pairs', nargs='*', default=[])   # 짝 차 '가-나'
p.add_argument('--res', type=int, default=256); p.add_argument('--boot', type=int, default=5000)
a = p.parse_args()
R = a.res


def srgb2lab(rgb):   # rgb [N, 3] 0 ~ 1 → Lab (D65)
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def fg_render(f):
    im = Image.open(f).convert('RGBA').resize((R, R), Image.BILINEAR); x = np.asarray(im).astype(np.float32) / 255
    m = x[..., 3] > 0.5; rgb = x[..., :3][m]
    return rgb


def fg_frame(f):
    im = Image.open(f).convert('RGB').resize((R, R), Image.BILINEAR); x = np.asarray(im).astype(np.float32) / 255
    m = x.min(-1) < 235 / 255; return x[m]


def hist64(rgb):
    if len(rgb) == 0: return np.zeros(64)
    q = np.clip((rgb * 4).astype(int), 0, 3); h = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64).astype(float); return h / h.sum()


def stats(rgb):
    lab = srgb2lab(rgb); return {'sat': float((rgb.max(1) - rgb.min(1)).mean()), 'C': float(np.sqrt(lab[:, 1] ** 2 + lab[:, 2] ** 2).mean()), 'lab': lab.mean(0), 'L': float(lab[:, 0].mean())}


cat = {}
for sp in ('train', 'test'):
    for l in open(f'{a.ann}/core_{sp}_list.txt'):
        if l.strip(): s_, u = l.strip().split('/'); cat[u] = s_
TEST = [l.strip().split('/')[1] for l in open(f'{a.ann}/core_test_list.txt') if l.strip()]
TRAIN = [l.strip().split('/')[1] for l in open(f'{a.ann}/core_train_list.txt') if l.strip()]
CATS = sorted({cat[u] for u in TEST})
# train 자극 프레임 0 범주 히스토그램 (색 분포 정답) · test 자극 프레임 0 평균 Lab
HT = {c: np.zeros(64) for c in CATS}; NT = {c: 0 for c in CATS}
for u in TRAIN:
    f = f'{a.frames}/{u}/0.png'
    if not os.path.exists(f) or cat[u] not in HT: continue
    rgb = fg_frame(f)
    if len(rgb): HT[cat[u]] += hist64(rgb) * len(rgb); NT[cat[u]] += len(rgb)
HT = {c: h / max(h.sum(), 1e-9) for c, h in HT.items()}
STIM = {}
for u in TEST:
    f = f'{a.frames}/{u}/0.png'
    if os.path.exists(f): rgb = fg_frame(f); STIM[u] = stats(rgb) if len(rgb) else None
print(f'[ref] train 자극 프레임 범주 {len(HT)} · 화소 {sum(NT.values())} · test 자극 {sum(v is not None for v in STIM.values())}', flush=True)


def find(d, u):
    g = sorted(glob.glob(f'{d}/{u}*/0.png')); return g[0] if g else None


def load_set(d):
    S, H = {}, {c: np.zeros(64) for c in CATS}
    for u in TEST:
        f = find(d, u)
        if f is None: continue
        rgb = fg_render(f)
        if len(rgb) == 0: continue
        S[u] = stats(rgb); H[cat[u]] += hist64(rgb) * len(rgb)
    H = {c: h / max(h.sum(), 1e-9) for c, h in H.items()}
    return S, H


def boot(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; rg = np.random.default_rng(0)
    if len(x) == 0: return [float('nan')] * 3
    b = x[rg.integers(0, len(x), (a.boot, len(x)))].mean(1); return [float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


OUT = {'sets': {}, 'pairs': {}, 'div': {}, 'div_pairs': {}}
SS = {}
for e in a.sets:
    nm, d = e.split('='); S, H = load_set(d); SS[nm] = (S, H)
    cd = {c: float(np.abs(H[c] - HT[c]).sum()) for c in CATS}
    de = {u: float(np.linalg.norm(S[u]['lab'] - STIM[u]['lab'])) for u in S if STIM.get(u) is not None}
    OUT['sets'][nm] = {'n': len(S), 'sat': float(np.mean([v['sat'] for v in S.values()])), 'C': float(np.mean([v['C'] for v in S.values()])), 'L': float(np.mean([v['L'] for v in S.values()])),
                       'catdist': float(np.mean(list(cd.values()))), 'catdist_by': cd, 'stim_dE': float(np.mean(list(de.values()))), '_de': de}
    print(f'[set] {nm} n {len(S)} 채도 {OUT["sets"][nm]["sat"]:.3f} C* {OUT["sets"][nm]["C"]:.2f} L* {OUT["sets"][nm]["L"]:.1f} 범주색거리 {OUT["sets"][nm]["catdist"]:.3f} 자극ΔE {OUT["sets"][nm]["stim_dE"]:.2f}', flush=True)
OUT['ref_stim'] = {'sat': float(np.mean([v['sat'] for v in STIM.values() if v])), 'C': float(np.mean([v['C'] for v in STIM.values() if v])), 'L': float(np.mean([v['L'] for v in STIM.values() if v]))}
for pr in a.pairs:
    x, y = pr.split('-'); A, B = OUT['sets'][x], OUT['sets'][y]; Sx, Sy = SS[x][0], SS[y][0]; U = [u for u in Sx if u in Sy]
    OUT['pairs'][pr] = {'sat': boot([Sx[u]['sat'] - Sy[u]['sat'] for u in U]), 'C': boot([Sx[u]['C'] - Sy[u]['C'] for u in U]),
                        'stim_dE': boot([A['_de'][u] - B['_de'][u] for u in U if u in A['_de'] and u in B['_de']]),
                        'catdist': boot([A['catdist_by'][c] - B['catdist_by'][c] for c in CATS])}
    print(f'[pair] {pr}', json.dumps({k: [round(v, 4) for v in w] for k, w in OUT['pairs'][pr].items()}), flush=True)


def circ_spread(labs):
    ang = np.arctan2(labs[:, 2], labs[:, 1]); return float(1 - np.abs(np.exp(1j * ang).mean()))


DV = {}
for e in a.div:
    nm, ds = e.split('='); ds = ds.split(','); per = {}
    for u in TEST:
        L_ = [stats(fg_render(f))['lab'] for f in (find(d, u) for d in ds) if f is not None and len(fg_render(f))]
        if len(L_) < 2: continue
        L_ = np.array(L_); pw = [np.linalg.norm(L_[i] - L_[j]) for i in range(len(L_)) for j in range(i + 1, len(L_))]
        per[u] = {'dE': float(np.mean(pw)), 'hue': circ_spread(L_), 'C': float(np.sqrt(L_[:, 1] ** 2 + L_[:, 2] ** 2).mean())}
    DV[nm] = per
    byc = {c: float(np.mean([v['dE'] for u, v in per.items() if cat[u] == c])) for c in CATS}
    OUT['div'][nm] = {'n': len(per), 'k': len(ds), 'dE': float(np.mean([v['dE'] for v in per.values()])), 'hue': float(np.mean([v['hue'] for v in per.values()])), 'dE_by_cat': byc}
    print(f'[div] {nm} 물체 {len(per)} · 시드 {len(ds)} · 쌍별 ΔE {OUT["div"][nm]["dE"]:.2f} · hue 퍼짐 {OUT["div"][nm]["hue"]:.3f}', flush=True)
if len(DV) == 2:
    x, y = list(DV); U = [u for u in DV[x] if u in DV[y]]
    OUT['div_pairs'][f'{x}-{y}'] = {'dE': boot([DV[x][u]['dE'] - DV[y][u]['dE'] for u in U]), 'hue': boot([DV[x][u]['hue'] - DV[y][u]['hue'] for u in U])}
    print('[divpair]', json.dumps(OUT['div_pairs']), flush=True)
for v in OUT['sets'].values(): v.pop('_de', None)
json.dump(OUT, open(a.out, 'w'), indent=1, ensure_ascii=False); print('A11_COLOR_DONE', a.out, flush=True)
