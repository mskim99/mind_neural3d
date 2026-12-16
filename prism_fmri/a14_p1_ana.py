# -*- coding: utf-8 -*-
# A14 P1 분석 (CPU): val 123에서 ⓐ 자극 s₁ · s₂(app_target_global, 자극 영상 10프레임) ↔ ⓑ GT SLat 디코딩 렌더(a14_p1.py) ↔ ⓒ GT 질감 메시 렌더(평가 R2 설정 6뷰)
#  ⓒ 질감 = numpy 평가식(v10_render_tex와 같음) 6뷰 평균 → 같은 s₁ · s₂ 선형
#  상관: 전체 r · 범주 안 r(범주 평균을 빼고 Pearson), 95 % 구간 = 물체 다시 뽑기 5,000번(범주 안은 범주 평균을 다시 뺌)
# 사용: python a14_p1_ana.py --b <p1_b.json> --cdir <GT 렌더 폴더> --app_npz … --ann <core_train_list.txt> --out <json>
import os, sys, json, argparse, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a14_tex import tex_np
p = argparse.ArgumentParser(); p.add_argument('--b', required=True); p.add_argument('--cdir', required=True); p.add_argument('--app_npz', required=True); p.add_argument('--ann', required=True); p.add_argument('--out', required=True)
a = p.parse_args()
Z = np.load(a.app_npz); APP = {str(k).split('/')[-1]: Z['app'][i] for i, k in enumerate(Z['keys']) if Z['ok'][i]}
s12 = lambda t: (((t - Z['mt']) / Z['sdt']) @ Z['Vt'][:2].T - Z['mp']) / Z['sdp']
cat = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}
B = json.load(open(a.b)); OB = B['obj']; C = {}
for u in OB:
    T = []
    for k in range(6):
        f = f'{a.cdir}/{u}/{k}.png'
        if not os.path.exists(f): continue
        im = cv2.imread(f, cv2.IMREAD_UNCHANGED); al = im[..., 3:4].astype(np.float32) / 255
        r_ = tex_np((im[..., :3].astype(np.float32) * al + 255 * (1 - al)).round().clip(0, 255).astype(np.uint8))
        if r_ is not None: T.append(r_[0])
    if len(T) >= 4: C[u] = s12(np.mean(T, 0))
U = [u for u in OB if OB[u]['s12'] is not None and u in APP and u in C]
A_ = np.array([APP[u] for u in U]); B_ = np.array([OB[u]['s12'] for u in U]); C_ = np.array([C[u] for u in U]); cats = np.array([cat[u] for u in U])


def within(x):
    y = x.copy()
    for c in set(cats): y[cats == c] -= y[cats == c].mean(0)
    return y


def corr(x, y, wc, idx=None):
    if idx is not None: x, y = x[idx], y[idx]
    if wc:
        cc = cats if idx is None else cats[idx]; x = x.copy(); y = y.copy()
        for c in set(cc): x[cc == c] -= x[cc == c].mean(); y[cc == c] -= y[cc == c].mean()
    return float(np.corrcoef(x, y)[0, 1])


rg = np.random.default_rng(0); OUT = {'n': len(U), 'align': B['align'], 'iou_mean': float(np.mean([OB[u]['iou'] for u in U])), 'pairs': {}}
for nm, X, Y in (('stim-decoded', A_, B_), ('stim-gtmesh', A_, C_), ('decoded-gtmesh', B_, C_)):
    for j, s in enumerate(('s1', 's2')):
        for wc in (False, True):
            r0 = corr(X[:, j], Y[:, j], wc); bs = []
            for _ in range(2000):
                idx = rg.integers(0, len(U), len(U)); bs.append(corr(X[:, j], Y[:, j], wc, idx))
            OUT['pairs'][f'{nm}|{s}|{"within" if wc else "all"}'] = [r0, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
for k, v in OUT['pairs'].items(): print(f'[r] {k:32s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]', flush=True)
print(f'[info] n {len(U)} · 방향 맞춤 {B["align"]} · 디코딩 렌더 ↔ 자극 실루엣 IoU 평균 {OUT["iou_mean"]:.3f}', flush=True)
json.dump(OUT, open(a.out, 'w'), indent=1); print('A14_P1_ANA_DONE')
