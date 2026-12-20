# -*- coding: utf-8 -*-
# A19 표 (12-20): a14_s3_tab.py 그대로 · 피험자 7명 × base · full · noA · noS · noP (+ full_s2 5090판 대조)
# 원판 설명 — A14 S3 8지표 표 (5090, venv): 피험자 1 · 6 · 8 × Base · A14 · A14 섞기 (시드 42, 모두 생성 뒤 밝기 후처리 판)
#  세트 이름(fair_eval/out): Base 1 a12_Rnb · 6 A14S3_base_s6(5090에서 다시 만든 Base) · 8 A15_nb_s8 / A14 = A14S3_a14_s<k> / 섞기 = A14S3_shuf_s<k>
#  CLIP 범주 = d1_clip json(없으면 render_R2로 만듦), 밝기 · 채도 = render_R2 6뷰 물체 화소(a15_ana.py와 같은 식)
#  CD 짝 차 = dist_perobj.csv 물체별 CD(시드 행 평균) 차, 95% 구간 = 물체 bootstrap 5,000회 (3명 합침은 피험자 × 물체 312개 단위)
# 사용: python a14_s3_tab.py --out <json>
import os, json, glob, argparse, subprocess, numpy as np
from PIL import Image
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); a = p.parse_args()
FE = '/home/oem/jhj/fair_eval/fair_eval'; W = '/home/oem/jhj/MinD-3D++'; CL = f'{W}/prism_a15/clip_all'; os.makedirs(CL, exist_ok=True)
CAT = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(f'{FE}/core_test_list.txt') if l.strip()}
SUBS = '1235678'; NAME = {}
for s in SUBS:
    NAME[(s, 'base')] = 'a12_Rnb' if s == '1' else f'A15_nb_s{s}'
    NAME[(s, 'full')] = f'A14S3_a14_s{s}' if s in '168' else (f'A19_x_full_s{s}' if s in '235' else f'A19_full_s{s}')
    for c in ('noA', 'noS', 'noP'): NAME[(s, c)] = f'A19_x_{c}_s{s}' if s in '235' else f'A19_{c}_s{s}'
NAME[('2', 'full5090')] = 'A19_full_s2'
KEYS = ['R2|2way', 'R2|10way', 'R2|LPIPS', 'R2|PSNR', 'R2|SSIM', 'CD', 'EMD', 'FPD']
def vals(n):
    d = dict(l.rstrip('\n').split('\t')[:2] for l in open(f'{FE}/out/{n}/values.txt') if '\t' in l); return {k: float(d[k]) for k in KEYS if k in d}
def clip(n):
    c = glob.glob(f'{W}/prism_a14/s3/pp/*/eval_nb/clip/{n}.json') + glob.glob(f'{CL}/{n}.json') + glob.glob(f'{W}/prism_a1*/**/clip/{n}.json', recursive=True)
    if not c:
        subprocess.run(f'cd /home/oem/jhj/meshgen_tools && source mg_guard.sh > /dev/null && HF_HUB_OFFLINE=1 python {W}/prism_a19/code/prism_fmri/d1_clip.py --out {CL} --dirs {n}={FE}/out/{n}/render_R2', shell=True, executable='/bin/bash', check=True, stdout=subprocess.DEVNULL)
        c = [f'{CL}/{n}.json']
    C = json.load(open(c[0])); ok = [C[u]['pred'] == CAT[k] for k in CAT for u in C if u.startswith(k[:30])]; return float(np.mean(ok)), len(ok)
def color(n):
    B, S = [], []
    for f in sorted(glob.glob(f'{FE}/out/{n}/render_R2/*/[0-5].png')):
        x = np.asarray(Image.open(f).convert('RGBA')).astype(np.float32); m = x[..., 3] > 127
        if m.sum() < 50: continue
        rgb = x[..., :3][m] / 255.0; B.append(float((rgb @ np.array([0.299, 0.587, 0.114])).mean() * 255))
        mx, mn = rgb.max(1), rgb.min(1); S.append(float(np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0).mean()))
    return float(np.mean(B)), float(np.mean(S))
def cdobj(n):
    D = {}
    for l in list(open(f'{FE}/out/{n}/dist_perobj.csv'))[1:]:
        u, _, cd = l.split(',')[:3]; D.setdefault(u[:30], []).append(float(cd))
    return {u: float(np.mean(v)) for u, v in D.items()}
rng = np.random.default_rng(0)
def boot(d):
    d = np.asarray(d); b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]; return [float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
R = {'sets': {}, 'cd_pair': {}}
CDO = {}
for (s, t), n in sorted(NAME.items()):
    v = vals(n); acc, nn = clip(n); br, sat = color(n); CDO[(s, t)] = cdobj(n)
    R['sets'][f'{t}_s{s}'] = {'name': n, **v, 'clip': acc, 'clip_n': nn, 'bright': br, 'sat': sat}
    print(f'[{s}] {t:4s} {n:14s} ' + ' '.join(f'{k.split("|")[-1]} {v[k]:.4f}' for k in KEYS) + f' CLIP {acc:.3f} 밝기 {br:.1f} 채도 {sat:.3f}', flush=True)
for A, B in (('full', 'base'), ('noA', 'full'), ('noS', 'full'), ('noP', 'full'), ('full5090', 'full')):
    allD = []
    for s in SUBS:
        if (s, A) not in CDO or (s, B) not in CDO: continue
        x, y = CDO[(s, A)], CDO[(s, B)]; d = [x[u] - y[u] for u in x if u in y]; allD += d
        R['cd_pair'][f'{A}-{B}|s{s}'] = boot(d) + [len(d)]
    if A != 'full5090': R['cd_pair'][f'{A}-{B}|all'] = boot(allD) + [len(allD)]
    print(f'[CD 짝 차] {A}-{B} ' + ' · '.join(f'{k.split("|")[1]} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]' for k, v in R['cd_pair'].items() if k.startswith(f'{A}-{B}|')), flush=True)
json.dump(R, open(a.out, 'w'), indent=1, ensure_ascii=False); print('A19_TAB_DONE', flush=True)
