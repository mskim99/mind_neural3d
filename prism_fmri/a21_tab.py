# -*- coding: utf-8 -*-
# A21 표 (12-20): 새 피험자 AP(sub-0009, 104) · APAC(sub-0011, 220) × 전체(7명 섞기 Perceptive 켬) · Perceptive 끔
#  AP = 8지표 + CLIP 범주 + 밝기 · 채도 (a19_tab.py와 같은 식), APAC = CD · EMD · FPD + CD 학습 범주 안(52) · 밖(168)
#  짝 차 = 물체별 CD · EMD(dist_perobj.csv 시드 행 평균) 전체 − 끔, 95 % 구간 = 물체 bootstrap 5,000회
# 사용: python a21_tab.py --out <json>
import json, glob, argparse, numpy as np
from PIL import Image
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); a = p.parse_args()
FE = '/home/oem/jhj/fair_eval/fair_eval'; W = '/home/oem/jhj/MinD-3D++'; A = f'{W}/prism_a21'
AN = f'{W}/data/fMRI-Shape/annotations'
CORE = {l.strip().split('/')[0] for l in open(f'{AN}/core_test_list.txt') if l.strip()}
APCAT = {l.strip().split('/')[1][:30]: l.strip().split('/')[0] for l in open(f'{AN}/core_test_list.txt') if l.strip()}
ACCAT = {l.strip().split('/')[1][:30]: l.strip().split('/')[0] for l in open(f'{AN}/apac_sub0011_list.txt') if l.strip()}
KEYS = ['R2|2way', 'R2|10way', 'R2|LPIPS', 'R2|PSNR', 'R2|SSIM', 'CD', 'EMD', 'FPD']
def vals(n):
    d = dict(l.rstrip('\n').split('\t')[:2] for l in open(f'{FE}/out/{n}/values.txt') if '\t' in l); return {k: float(d[k]) for k in KEYS if k in d}
def clip(s):
    C = json.load(open(f'{A}/pp/{s}/eval/clip/A21_{s}.json')); ok = [C[u]['pred'] == APCAT[u[:30]] for u in C if u[:30] in APCAT]; return float(np.mean(ok)), int(np.sum(ok)), len(ok)
def color(n):
    B, S = [], []
    for f in sorted(glob.glob(f'{FE}/out/{n}/render_R2/*/[0-5].png')):
        x = np.asarray(Image.open(f).convert('RGBA')).astype(np.float32); m = x[..., 3] > 127
        if m.sum() < 50: continue
        rgb = x[..., :3][m] / 255.0; B.append(float((rgb @ np.array([0.299, 0.587, 0.114])).mean() * 255))
        mx, mn = rgb.max(1), rgb.min(1); S.append(float(np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0).mean()))
    return float(np.mean(B)), float(np.mean(S))
def perobj(n):
    D = {}
    for l in list(open(f'{FE}/out/{n}/dist_perobj.csv'))[1:]:
        u, _, cd, emd = l.split(',')[:4]; D.setdefault(u[:30], []).append((float(cd), float(emd)))
    return {u: np.mean(v, 0) for u, v in D.items()}
rng = np.random.default_rng(0)
def boot(d):
    d = np.asarray(d); b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    return {'mean': float(d.mean()), 'lo': float(np.percentile(b, 2.5)), 'hi': float(np.percentile(b, 97.5)), 'n': len(d), 'better': int((d < -1e-9).sum()), 'worse': int((d > 1e-9).sum())}
R = {'sets': {}, 'pair': {}}; PO = {}
for s in ('ap_full', 'ap_offP', 'apac_full', 'apac_offP'):
    n = f'A21_{s}'; v = vals(n); PO[s] = perobj(n); R['sets'][s] = {'name': n, **v}
    if s.startswith('ap_'):
        acc, k, nn = clip(s); br, sat = color(n); R['sets'][s].update(clip=acc, clip_k=k, clip_n=nn, bright=br, sat=sat)
    else:
        for g, f in (('in', lambda u: ACCAT[u] in CORE), ('out', lambda u: ACCAT[u] not in CORE)):
            us = [u for u in PO[s] if f(u)]; R['sets'][s][f'CD_{g}'] = float(np.mean([PO[s][u][0] for u in us])); R['sets'][s][f'n_{g}'] = len(us)
    print(s, json.dumps(R['sets'][s], ensure_ascii=False), flush=True)
for x, cat in (('ap', APCAT), ('apac', ACCAT)):
    F, O = PO[f'{x}_full'], PO[f'{x}_offP']; us = [u for u in F if u in O]
    groups = {'all': us}
    if x == 'apac': groups.update(inn=[u for u in us if cat[u] in CORE], out=[u for u in us if cat[u] not in CORE])
    for g, gu in groups.items():
        for j, m in enumerate(('CD', 'EMD')):
            R['pair'][f'{x}|{g}|{m}'] = boot([F[u][j] - O[u][j] for u in gu])
    # 범주별 CD 짝 차 (AP만, 참고)
    if x == 'ap':
        for c in sorted(set(cat.values())):
            gu = [u for u in us if cat[u] == c]; R['pair'][f'ap|cat_{c}|CD'] = boot([F[u][0] - O[u][0] for u in gu])
for k, v in R['pair'].items(): print(f'[짝 차] {k} {v["mean"]:+.3f} [{v["lo"]:+.3f}, {v["hi"]:+.3f}] n {v["n"]} 나아짐 {v["better"]} 나빠짐 {v["worse"]}', flush=True)
R['perobj'] = {s: {u: [float(t) for t in v] for u, v in PO[s].items()} for s in PO}
json.dump(R, open(a.out, 'w'), indent=1, ensure_ascii=False); print('A21_TAB_DONE', flush=True)
