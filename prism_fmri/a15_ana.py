# -*- coding: utf-8 -*-
# A15 ① 표 (5090, venv): 피험자별 12-14 Base(밝기 보정 전, 5090에서 잰 것) 대 새 Base(생성 뒤 재질 밝기 × k) — 8지표 · CLIP 범주 · R2 렌더 밝기 · 채도
#  세트 이름(fair_eval/out): 보정 전 = 1 a03_base_s42 · 7 · 8 g33_s<k>_lora · 2 · 3 · 5 · 6 A15_b0_s<k> / 새 Base = 1 a12_Rnb · 그 밖 A15_nb_s<k>
#  CLIP = d1_clip.py json(없으면 이 스크립트가 render_R2로 만듦, 6뷰 평균), 정답 범주 = core_test_list
#  밝기 · 채도 = render_R2 6뷰 물체 화소(min RGB < 250 아닌 알파 > 0) — 밝기 = 명도(0.299R + 0.587G + 0.114B) 평균, 채도 = HSV S 평균
# 사용: python a15_ana.py --out <json>
import os, json, glob, argparse, subprocess, numpy as np
from PIL import Image
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--subs', default='1,2,3,5,6,7,8'); a = p.parse_args()
FE = '/home/oem/jhj/fair_eval/fair_eval'; W = '/home/oem/jhj/MinD-3D++'; CL = f'{W}/prism_a15/clip_all'; os.makedirs(CL, exist_ok=True)
CAT = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(f'{FE}/core_test_list.txt') if l.strip()}
def old(s): return {'1': 'a03_base_s42', '7': 'g33_s7_lora', '8': 'g33_s8_lora'}.get(s, f'A15_b0_s{s}')
def new(s): return 'a12_Rnb' if s == '1' else f'A15_nb_s{s}'
KEYS = ['R2|2way', 'R2|10way', 'R2|LPIPS', 'R2|PSNR', 'R2|SSIM', 'CD', 'EMD', 'FPD']
def vals(n):
    f = f'{FE}/out/{n}/values.txt'
    if not os.path.exists(f): return None
    d = dict(l.rstrip('\n').split('\t')[:2] for l in open(f) if '\t' in l); return {k: float(d[k]) for k in KEYS if k in d}
def clip(n):
    f = f'{CL}/{n}.json'
    if not os.path.exists(f):
        subprocess.run(f'cd /home/oem/jhj/meshgen_tools && source mg_guard.sh > /dev/null && HF_HUB_OFFLINE=1 python {W}/prism_a15/code/prism_fmri/d1_clip.py --out {CL} --dirs {n}={FE}/out/{n}/render_R2', shell=True, executable='/bin/bash', check=True, stdout=subprocess.DEVNULL)
    C = json.load(open(f)); ok = [C[u]['pred'] == CAT[k] for k in CAT for u in C if u.startswith(k[:30])]; return float(np.mean(ok)), len(ok)
def color(n):
    B, S = [], []
    for f in sorted(glob.glob(f'{FE}/out/{n}/render_R2/*/[0-5].png')):
        x = np.asarray(Image.open(f).convert('RGBA')).astype(np.float32); m = x[..., 3] > 127
        if m.sum() < 50: continue
        rgb = x[..., :3][m] / 255.0; B.append(float((rgb @ np.array([0.299, 0.587, 0.114])).mean() * 255))
        mx, mn = rgb.max(1), rgb.min(1); S.append(float(np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0).mean()))
    return float(np.mean(B)), float(np.mean(S))
R = {}
for s in a.subs.split(','):
    R[s] = {}
    for tag, n in (('old', old(s)), ('new', new(s))):
        v = vals(n)
        if v is None: print(f'[{s}] {tag} {n} 없음', flush=True); continue
        acc, nn = clip(n); br, sat = color(n); R[s][tag] = {'name': n, **v, 'clip': acc, 'clip_n': nn, 'bright': br, 'sat': sat}
        print(f'[{s}] {tag:3s} {n:14s} ' + ' '.join(f'{k.split("|")[-1]} {v[k]:.4f}' for k in KEYS if k in v) + f' CLIP {acc:.3f} 밝기 {br:.1f} 채도 {sat:.3f}', flush=True)
json.dump(R, open(a.out, 'w'), indent=1); print('A15_ANA_DONE', flush=True)
