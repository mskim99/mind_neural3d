# -*- coding: utf-8 -*-
# A-1 ㉮ (12-01): 넣기 상한 조건 json — 정답 값(자극 영상, a1_targets.py)으로 만듦, 피험자의 F-3 외형 문장("a {예측 범주}") 위에
#  ⓑ b_scalar : 물체 전체 고주파 → α = k × clip(s, ±2) (F-3 · V-10과 같은 문장 쌍 · 식, s = 범주 평균 뺀 PC1 / train σ)
#  ⓒ c_part   : 부위(높이 4칸, 위 칸부터) α_p = k × clip(s_p, ±2), s_p = 칸 PC1(같은 PCA) − 칸 · 범주 train 평균, / 물체 전체와 같은 train σ
#  ⓓ d_partcol: ⓒ + 부위마다 기본 문장 "a {칸 색 단어} {범주}" (part_prompts)
#  ⓔ e_wholecol: 문장 = "a {물체 전체 색 단어} {범주}" (prompt json 따로) + ⓑ와 같은 α (문장 쌍도 색 들어간 문장 위에)
# 사용: python a1_steer_json.py --targets stim.npz --prompt <F-3 text/sNN/prompt.json> --out <dir>
import json, os, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--targets', required=True); p.add_argument('--prompt', required=True); p.add_argument('--out', required=True)
p.add_argument('--k', type=float, default=0.5); p.add_argument('--ann', default=r'C:\Users\jinsw712\Desktop\Files\EEG\DataSet\MinD-3D++\fMRI-Shape\annotations')
p.add_argument('--plus', default='{an} with fine surface details and patterns'); p.add_argument('--minus', default='{an} with a smooth plain surface')
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
lst = lambda s: [l.strip() for l in open(os.path.join(a.ann, f'core_{s}_list.txt')) if l.strip()]
cat = lambda k: k.split('/')[0]
Z = np.load(a.targets); KZ = {str(k): i for i, k in enumerate(Z['keys'])}; TR = [k for k in lst('train') if k in KZ]; TE = [k for k in lst('test') if k in KZ]; CL = sorted({cat(k) for k in TR})
WT = Z['whole_tex'].astype(np.float64); WR = Z['whole_rgb'].astype(np.float64)
it = [KZ[k] for k in TR]
cmt = {c: WT[[KZ[k] for k in TR if cat(k) == c]].mean(0) for c in CL}; rt = WT[it] - np.stack([cmt[cat(k)] for k in TR]); sdt = rt.std(0)
_, _, Vt = np.linalg.svd(rt / sdt, full_matrices=False); v1 = Vt[0] * np.sign(Vt[0].sum()); pc = lambda T: (T / sdt) @ v1
def ccen(X):
    m = {c: X[[KZ[k] for k in TR if cat(k) == c]].mean(0) for c in CL}; return X - np.stack([m[cat(k)] for k in Z['keys'].astype(str)])
hw = ccen(pc(WT)); sd = hw[it].std()
tx = Z['tex4'].astype(np.float64).copy(); m = np.isnan(tx); tx[m] = np.broadcast_to(WT[:, None], tx.shape)[m]
h4 = ccen(np.stack([pc(tx[:, b]) for b in range(4)], 1))
r4 = Z['rgb4'].astype(np.float64).copy(); m = np.isnan(r4); r4[m] = np.broadcast_to(WR[:, None], r4.shape)[m]
CW = {'red': (200, 30, 30), 'orange': (240, 140, 30), 'yellow': (240, 220, 40), 'green': (50, 160, 60), 'blue': (40, 80, 200), 'purple': (130, 50, 160),
      'pink': (240, 150, 190), 'brown': (120, 75, 40), 'black': (20, 20, 20), 'gray': (128, 128, 128), 'white': (240, 240, 240)}
WN = list(CW)
def lab(rgb):
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
PL = lab(np.array(list(CW.values())) / 255.0); word = lambda rgb: np.argmin(((lab(rgb)[..., None, :] - PL) ** 2).sum(-1), -1)
ww, w4 = word(WR), word(r4)
an = lambda w: ('an ' if w[0] in 'aeiou' else 'a ') + w
B = json.load(open(a.prompt, encoding='utf-8')); al = lambda s: round(a.k * float(np.clip(s / sd, -2, 2)), 4)
S = {n: {} for n in ('b_scalar', 'c_part', 'd_partcol', 'e_wholecol')}; PE = {}; INFO = {}
for k in TE:
    u = k.split('/')[-1]; i = KZ[k]; base = B[u]; cn = base.split(' ', 1)[1]
    pl, mi = a.plus.format(an=base), a.minus.format(an=base); pa = [al(x) for x in h4[i]]
    S['b_scalar'][u] = {'plus': pl, 'minus': mi, 'alpha': al(hw[i])}
    S['c_part'][u] = {'plus': pl, 'minus': mi, 'part_alpha': pa}
    S['d_partcol'][u] = {'plus': pl, 'minus': mi, 'part_alpha': pa, 'part_prompts': [an(WN[w]) + ' ' + cn for w in w4[i]]}
    PE[u] = an(WN[ww[i]]) + ' ' + cn
    S['e_wholecol'][u] = {'plus': a.plus.format(an=PE[u]), 'minus': a.minus.format(an=PE[u]), 'alpha': al(hw[i])}
    INFO[u] = {'key': k, 'hf_whole_s': round(float(hw[i] / sd), 3), 'hf4_s': [round(float(x / sd), 3) for x in h4[i]], 'word_whole': WN[ww[i]], 'word4': [WN[w] for w in w4[i]],
               'rgb_whole': [round(float(x), 4) for x in WR[i]], 'rgb4': [[round(float(x), 4) for x in r4[i, b]] for b in range(4)], 'area4': [round(float(x), 4) for x in Z['area4'][i]]}
for n, d in S.items(): json.dump(d, open(f'{a.out}/{n}.json', 'w'), indent=1)
json.dump(PE, open(f'{a.out}/prompt_e_wholecol.json', 'w'), indent=1); json.dump(INFO, open(f'{a.out}/gt_info.json', 'w'), indent=1)
aa = np.array([v['alpha'] for v in S['b_scalar'].values()]); pp = np.array([v['part_alpha'] for v in S['c_part'].values()])
print(f'A1_STEER {len(TE)} | ⓑ α {aa.min():.2f} ~ {aa.max():.2f} | ⓒ α_p {pp.min():.2f} ~ {pp.max():.2f} · 물체 안 칸 차 평균 {np.mean(pp.max(1) - pp.min(1)):.2f}')
print('색 단어 물체 전체 (test):', {WN[j]: int(c) for j, c in enumerate(np.bincount(ww[[KZ[k] for k in TE]], minlength=11)) if c})
print('예:', list(S['d_partcol'].items())[0])
