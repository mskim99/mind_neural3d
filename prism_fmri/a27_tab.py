# -*- coding: utf-8 -*-
# A27 표 (12-21): 피험자 1 · 시드 42 — Base · 외형 값 = 평균 · 갈래 값(A27) · 피질 값 (모두 밝기 후처리 뒤 R2)
#  8지표 + CLIP 범주 + 밝기 · 채도 (a19_tab.py와 같은 식), CD 짝 차 (dist_perobj.csv), 물체별 생성 s₁ · s₂ (a19_ana obj_stats와 같은 식: R2 6뷰 흰 배경 → tex_np → a9 표준화)
#  정성 재료: R2 0번 뷰 384² (qpack/<열>/<uid>.png) + 자극 0번 프레임 · GT 0번 뷰
import os, sys, json, glob, argparse, subprocess, numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from a14_tex import tex_np
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--qpack', required=True); a = p.parse_args()
FE = '/home/oem/jhj/fair_eval/fair_eval'; W = '/home/oem/jhj/MinD-3D++'; CL = f'{W}/prism_a15/clip_all'
CAT = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(f'{FE}/core_test_list.txt') if l.strip()}
NAME = {'base': 'a12_Rnb', 'mean': 'A19_noA_s1', 'head': 'A27_head_s1', 'cortex': 'A14S3_a14_s1'}
KEYS = ['R2|2way', 'R2|10way', 'R2|LPIPS', 'R2|PSNR', 'R2|SSIM', 'CD', 'EMD', 'FPD']
Z = np.load(f'{W}/prism_a9/app_target_global.npz'); s12 = lambda t: (((t - Z['mt']) / Z['sdt']) @ Z['Vt'][:2].T - Z['mp']) / Z['sdp']
def vals(n):
    d = dict(l.rstrip('\n').split('\t')[:2] for l in open(f'{FE}/out/{n}/values.txt') if '\t' in l); return {k: float(d[k]) for k in KEYS if k in d}
def clip(n):
    c = glob.glob(f'{W}/prism_a14/s3/pp/*/eval_nb/clip/{n}.json') + glob.glob(f'{CL}/{n}.json') + glob.glob(f'{W}/prism_a1*/**/clip/{n}.json', recursive=True) + glob.glob(f'{W}/prism_a27/**/clip/{n}.json', recursive=True)
    if not c:
        subprocess.run(f'cd /home/oem/jhj/meshgen_tools && source mg_guard.sh > /dev/null && HF_HUB_OFFLINE=1 python {W}/prism_a27/code/prism_fmri/d1_clip.py --out {CL} --dirs {n}={FE}/out/{n}/render_R2', shell=True, executable='/bin/bash', check=True, stdout=subprocess.DEVNULL)
        c = [f'{CL}/{n}.json']
    C = json.load(open(c[0])); ok = [C[u]['pred'] == CAT[k] for k in CAT for u in C if u.startswith(k[:30])]; return float(np.mean(ok)), int(np.sum(ok)), len(ok)
def white(f):
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if im.ndim == 3 and im.shape[2] == 4: al = im[..., 3:].astype(np.float32) / 255; im = (im[..., :3] * al + 255 * (1 - al)).round().astype(np.uint8)
    return im
def objs(n):
    B, S, T = [], [], {}
    root = f'{FE}/out/{n}/render_R2'
    for u in sorted(os.listdir(root)):
        tt = []
        for k in range(6):
            f = f'{root}/{u}/{k}.png'
            if not os.path.exists(f): continue
            x = np.asarray(Image.open(f).convert('RGBA')).astype(np.float32); m = x[..., 3] > 127
            if m.sum() >= 50:
                rgb = x[..., :3][m] / 255.0; B.append(float((rgb @ np.array([0.299, 0.587, 0.114])).mean() * 255))
                mx, mn = rgb.max(1), rgb.min(1); S.append(float(np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0).mean()))
            r_ = tex_np(np.ascontiguousarray(white(f)))
            if r_ is not None: tt.append(r_[0])
        if len(tt) >= 4: T[u[:30]] = s12(np.mean(tt, 0)).tolist()
    return float(np.mean(B)), float(np.mean(S)), T
def cdobj(n):
    D = {}
    for l in list(open(f'{FE}/out/{n}/dist_perobj.csv'))[1:]:
        u, _, cd = l.split(',')[:3]; D.setdefault(u[:30], []).append(float(cd))
    return {u: float(np.mean(v)) for u, v in D.items()}
rng = np.random.default_rng(0)
def boot(d):
    d = np.asarray(d); b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    return {'mean': float(d.mean()), 'lo': float(np.percentile(b, 2.5)), 'hi': float(np.percentile(b, 97.5)), 'n': len(d)}
R = {'names': NAME, 'sets': {}, 'cd_pair': {}, 'gen_s': {}}; CDO = {}
for t, n in NAME.items():
    v = vals(n); acc, k, nn = clip(n); br, sat, T = objs(n); CDO[t] = cdobj(n); R['gen_s'][t] = T
    R['sets'][t] = {'name': n, **v, 'clip': acc, 'clip_k': k, 'clip_n': nn, 'bright': br, 'sat': sat}
    print(t, n, ' '.join(f'{kk.split("|")[-1]} {v[kk]:.4f}' for kk in KEYS if kk in v), f'CLIP {k}/{nn} 밝기 {br:.1f} 채도 {sat:.3f}', flush=True)
for A_, B_ in (('head', 'cortex'), ('head', 'mean'), ('head', 'base'), ('cortex', 'mean')):
    us = sorted(set(CDO[A_]) & set(CDO[B_])); R['cd_pair'][f'{A_}-{B_}'] = boot([CDO[A_][u] - CDO[B_][u] for u in us])
    print(f'[CD 짝] {A_}-{B_} {R["cd_pair"][f"{A_}-{B_}"]}', flush=True)
H, C_ = R['gen_s']['head'], R['gen_s']['cortex']
us = sorted(set(H) & set(C_)); R['diff10'] = sorted(us, key=lambda u: -abs(H[u][0] - C_[u][0]))[:10]
R['cdobj'] = CDO
# 정성 재료
os.makedirs(a.qpack, exist_ok=True)
def put(src, dst):
    if os.path.exists(dst) or not os.path.exists(src): return
    im = Image.open(src).convert('RGBA'); im.thumbnail((384, 384)); im.save(dst)
full = {u[:30]: u for u in os.listdir(f'{FE}/out/{NAME["head"]}/render_R2')}
for col in list(NAME) + ['stim', 'gt']:
    os.makedirs(f'{a.qpack}/{col}', exist_ok=True)
    for u30, u in full.items():
        src = {'stim': f'{W}/data/shape_targets/frames/{u}/0.png', 'gt': f'{FE}/gt_render/R2/{u}/0.png'}.get(col, f'{FE}/out/{NAME.get(col, "")}/render_R2/{u}/0.png')
        put(src, f'{a.qpack}/{col}/{u}.png')
with open(f'{a.qpack}/list.txt', 'w') as f:
    for u30, u in sorted(full.items()):
        c = [CAT[k] for k in CAT if k.startswith(u30) or u.startswith(k)]; f.write(f'{c[0]}/{u}\n')
json.dump({str(k).split('/')[-1][:30]: Z['app'][i].astype(float).tolist() for i, k in enumerate(Z['keys']) if Z['ok'][i] and str(k).split('/')[-1][:30] in full},
          open(os.path.join(os.path.dirname(a.out), 'stim_s.json'), 'w'))
json.dump(R, open(a.out, 'w'), indent=1, ensure_ascii=False); print('A27_TAB_DONE', flush=True)
