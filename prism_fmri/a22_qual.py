# -*- coding: utf-8 -*-
# A22 정성 (12-21, 로컬): a21_qual.py 확장 — AP = category 13장, 열 = 자극 · GT · 전체 · Semantic 끔 · Appearance 끔 · Perceptive 끔 (평가 R2 0번 뷰, 밝기 후처리 뒤)
#  APAC = 학습 범주 안 52개를 category 13개로 묶어 4장, 열 = GT 점구름 · 전체 · S 끔 · A 끔 · P 끔 (밝기 후처리 마지막 0번 뷰 — 방향 보정 전)
#  셀 아래 = 물체 CD (tab.json perobj)
# 사용: python a21_qual.py <_src/A21 폴더> <출력 폴더>
import os, sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
R, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True); Q = f'{R}/qpack'; T = json.load(open(f'{R}/tab.json'))['perobj']
NM = dict(zip('02691156 02828884 02933112 02958343 03001627 03211117 03636649 03691459 04090263 04256520 04379243 04401088 04530566'.split(), 'airplane bench cabinet car chair display lamp loudspeaker rifle sofa table telephone watercraft'.split()))
def img(a, f):
    im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); a.imshow(bg.convert('RGB'))
def pc(a, f):
    p = np.load(f); x, y, z = p[:, 0], p[:, 1], p[:, 2]
    # 옆에서 비스듬히 본 투영 (y 위, 방위 -60도 · 고도 20도, 보기용)
    az, el = np.deg2rad(-60), np.deg2rad(20); h = x * np.cos(az) - z * np.sin(az); dd = x * np.sin(az) + z * np.cos(az); v = y * np.cos(el) + dd * np.sin(el)
    o = np.argsort(dd); a.scatter(h[o], v[o], s=1.2, c=dd[o], cmap='Greys', vmin=dd.min() - 0.5 * np.ptp(dd), vmax=dd.max()); a.set_aspect('equal')
def sheet(kind, us, cols, title, out):
    fig, ax = plt.subplots(len(us), len(cols), figsize=(2.4 * len(cols), 2.7 * len(us) + 0.6), squeeze=False)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, fontweight='bold')
    for i, u in enumerate(us):
        for j, (d, t) in enumerate(cols):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
            f = f'{Q}/{kind}/{d}/{u}.png'
            if d == 'gt' and kind == 'apac': pc(a, f'{Q}/apac/gt/{u}.npy')
            elif os.path.exists(f): img(a, f)
            else: a.text(0.5, 0.5, '없음', ha='center', va='center', color='gray', transform=a.transAxes)
            if d in ('full', 'offS', 'offA', 'offP'):
                k = f'{kind}_{d}'; v = T[k].get(u[:30])
                if v: a.set_xlabel(f'CD {v[0]:.2f}', fontsize=8)
            if i == 0: a.set_title(t, fontsize=10, loc='left', fontweight='bold' if d == 'full' else 'normal')
        ax[i, 0].text(-0.06, 0.5, u[:8], transform=ax[i, 0].transAxes, fontsize=8, color='gray', ha='right', va='center')
    plt.tight_layout(rect=(0.03, 0, 1, 0.97)); fig.savefig(out, dpi=90); plt.close(fig)
CAT = {}
for l in open(f'{Q}/ap/list.txt'):
    if l.strip(): c, u = l.strip().split('/')[:2]; CAT[u] = c
for ci, c in enumerate(sorted(NM)):
    sheet('ap', sorted(u for u in CAT if CAT[u] == c), [('stim', '자극'), ('gt', 'GT'), ('full', '전체'), ('offS', 'Semantic 끔'), ('offA', 'Appearance 끔'), ('offP', 'Perceptive 끔')],
          f'A22 AP (피험자 9) — {NM[c]} (seed 42, 평가 R2 0번 뷰, 밝기 후처리 뒤)', f'{O}/A22_AP_정성_{ci + 1:02d}_{NM[c]}.png')
AC = {}
for l in open(f'{Q}/apac/list.txt'):
    if l.strip(): c, u = l.strip().split('/')[:2]; AC[u] = c
cats = sorted(NM)
for k in range(4):
    cs = cats[k * 4:(k + 1) * 4] if k < 3 else cats[12:]
    us = [u for c in cs for u in sorted(x for x in AC if AC[x] == c)]
    sheet('apac', us, [('gt', 'GT 점구름'), ('full', '전체'), ('offS', 'Semantic 끔'), ('offA', 'Appearance 끔'), ('offP', 'Perceptive 끔')],
          f'A22 APAC (피험자 11) 학습 범주 안 — {" · ".join(NM[c] for c in cs)} (seed 42, 밝기 후처리 0번 뷰, 방향 보정 전)', f'{O}/A22_APAC_정성_{k + 1}_{"·".join(NM[c] for c in cs)}.png')
print('done')
