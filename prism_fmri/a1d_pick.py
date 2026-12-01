# -*- coding: utf-8 -*-
# A-1 ⓓ (12-01, Pro6000 소수 확인): 부위별 색을 넣으면 2단계가 부위별로 색을 바꾸는지 볼 물체 고르기 + 조향 json (로컬 CPU)
#  고르는 기준 (인계): 피험자 1번 test 중 ① Semantic 범주 맞음(Pro6000 F-3 기준 문장 = 정답 범주) ② 정답 부위(높이 4칸, 위부터) 색 단어가 칸끼리 다름
#    — 넓이 비율 --min_area(기본 0.08) 이상인 칸만 세고, 그 칸들의 색 단어가 2가지 이상. 칸 평균색 사이 가장 큰 Lab 거리가 큰 순, 범주마다 최대 --per_cat개, 모두 --n개
#    ① 범주 맞은 것을 먼저 다 넣고, --n에 모자라면 범주 틀린 것(문장은 예측 범주 이름)을 Lab 거리 순으로 채움 (12-01: 1번 범주 맞음 + 칸 색 다름이 10개뿐)
#  색 단어 · Lab 식은 a1_steer_json.py와 같음 (11색 가장 가까운 것)
#  조향 json: {uid: {"part_prompts": ["a {칸 색 단어} {범주}" × 4]}} — 고주파 조향(plus · minus · α)은 넣지 않음 (색만 봄, 인계)
# 사용: python -I a1d_pick.py --targets stim.npz --prompt <Pro6000 F-3 1번 prompt_text.json> --out data/a1d [--n 16]
import json, os, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--targets', required=True); p.add_argument('--prompt', required=True); p.add_argument('--out', required=True)
p.add_argument('--ann', default=r'C:\Users\jinsw712\Desktop\Files\EEG\DataSet\MinD-3D++\fMRI-Shape\annotations')
p.add_argument('--n', type=int, default=16); p.add_argument('--per_cat', type=int, default=6); p.add_argument('--min_area', type=float, default=0.08)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
SYN = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor', '03636649': 'lamp', '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone', '04530566': 'boat'}
CW = {'red': (200, 30, 30), 'orange': (240, 140, 30), 'yellow': (240, 220, 40), 'green': (50, 160, 60), 'blue': (40, 80, 200), 'purple': (130, 50, 160),
      'pink': (240, 150, 190), 'brown': (120, 75, 40), 'black': (20, 20, 20), 'gray': (128, 128, 128), 'white': (240, 240, 240)}
WN = list(CW)
def lab(rgb):
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
PL = lab(np.array(list(CW.values())) / 255.0); word = lambda rgb: np.argmin(((lab(rgb)[..., None, :] - PL) ** 2).sum(-1), -1)
an = lambda w: ('an ' if w[0] in 'aeiou' else 'a ') + w
Z = np.load(a.targets); KZ = {str(k): i for i, k in enumerate(Z['keys'])}; B = json.load(open(a.prompt, encoding='utf-8'))
TE = [l.strip() for l in open(os.path.join(a.ann, 'core_test_list.txt')) if l.strip()]
WR = Z['whole_rgb'].astype(np.float64); r4 = Z['rgb4'].astype(np.float64).copy(); m = np.isnan(r4); r4[m] = np.broadcast_to(WR[:, None], r4.shape)[m]; A4 = Z['area4'].astype(np.float64)
C = []
for k in TE:
    if k not in KZ: continue
    syn, u = k.split('/'); i = KZ[k]; cn = B[u].split(' ', 1)[1]
    cat_ok = cn == SYN[syn]
    w = word(r4[i]); ok = A4[i] >= a.min_area
    if ok.sum() < 2 or len(set(w[ok].tolist())) < 2: continue      # ② 칸끼리 색 단어가 다름
    L = lab(r4[i][ok]); d = float(np.sqrt(((L[:, None] - L[None]) ** 2).sum(-1)).max())
    C.append({'uid': u, 'key': k, 'cat': cn, 'word4': [WN[x] for x in w], 'area4': [round(float(x), 3) for x in A4[i]], 'rgb4': [[round(float(x), 3) for x in r] for r in r4[i]], 'lab_gap': round(d, 1), 'word_whole': WN[int(word(WR[i]))], 'cat_ok': bool(cat_ok), 'true_cat': SYN[syn]})
C.sort(key=lambda x: (not x['cat_ok'], -x['lab_gap'])); P, cnt = [], {}
for c in C:
    if cnt.get(c['cat'], 0) >= a.per_cat: continue
    P.append(c); cnt[c['cat']] = cnt.get(c['cat'], 0) + 1
    if len(P) >= a.n: break
ST = {c['uid']: {'part_prompts': [an(w) + ' ' + c['cat'] for w in c['word4']]} for c in P}
json.dump(ST, open(f'{a.out}/d_partcol_only.json', 'w'), indent=1); json.dump(P, open(f'{a.out}/picked.json', 'w'), indent=1, ensure_ascii=False)
open(f'{a.out}/names.txt', 'w', newline='\n').write('\n'.join(c['uid'] for c in P) + '\n')
print(f'A1D_PICK test {len(TE)} · 칸 색 다름 {len(C)} (범주 맞음 {sum(c["cat_ok"] for c in C)}) → 고름 {len(P)} (범주 맞음 {sum(c["cat_ok"] for c in P)}) | 예측 범주 {cnt}')
for c in P: print(' ', c['uid'][:8], c['cat'], '(정답 ' + c['true_cat'] + ')' if not c['cat_ok'] else '', c['word4'], c['area4'], c['lab_gap'])
