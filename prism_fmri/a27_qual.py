# -*- coding: utf-8 -*-
# A27 정성 (12-21, 로컬): 피험자 1 category 13장 × 8개, 열 = 자극 · GT · Base · 외형 값 = 평균 · 갈래 값 · 피질 값 (평가 R2 0번 뷰, 밝기 후처리 뒤)
#  + 갈래 값과 피질 값이 다르게 나온 물체 10개(생성물 s₁ 차가 큰 순) 한 장. 셀 아래 = 생성물 s₁ (자극 s₁은 자극 열 아래)
# 사용: python a27_qual.py <_src/A27 폴더> <출력 폴더>
import os, sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
R, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True); Q = f'{R}/qpack'; T = json.load(open(f'{R}/tab.json', encoding='utf-8'))
ST = json.load(open(f'{R}/stim_s.json', encoding='utf-8'))   # uid[:30] → 자극 [s₁, s₂]
NM = dict(zip('02691156 02828884 02933112 02958343 03001627 03211117 03636649 03691459 04090263 04256520 04379243 04401088 04530566'.split(), 'airplane bench cabinet car chair display lamp loudspeaker rifle sofa table telephone watercraft'.split()))
COLS = [('stim', '자극'), ('gt', 'GT'), ('base', 'Base'), ('mean', '외형 값 = 평균'), ('head', '갈래 값 (A27)'), ('cortex', '피질 값 (지금 All)')]
def img(a, f):
    im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); a.imshow(bg.convert('RGB'))
def sheet(us, title, out):
    fig, ax = plt.subplots(len(us), len(COLS), figsize=(2.4 * len(COLS), 2.7 * len(us) + 0.6), squeeze=False)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, fontweight='bold')
    for i, u in enumerate(us):
        for j, (d, t) in enumerate(COLS):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
            f = f'{Q}/{d}/{u}.png'
            if os.path.exists(f): img(a, f)
            else: a.text(0.5, 0.5, '없음', ha='center', va='center', color='gray', transform=a.transAxes)
            v = ST.get(u[:30]) if d == 'stim' else (T['gen_s'].get(d, {}).get(u[:30]) if d != 'gt' else None)
            if v: a.set_xlabel(f's₁ {v[0]:+.2f} · s₂ {v[1]:+.2f}', fontsize=8)
            if i == 0: a.set_title(t, fontsize=10, loc='left', fontweight='bold' if d == 'head' else 'normal')
        ax[i, 0].text(-0.06, 0.5, u[:8], transform=ax[i, 0].transAxes, fontsize=8, color='gray', ha='right', va='center')
    plt.tight_layout(rect=(0.03, 0, 1, 0.97)); fig.savefig(out, dpi=90); plt.close(fig)
CAT = {}
for l in open(f'{Q}/list.txt'):
    if l.strip(): c, u = l.strip().split('/')[:2]; CAT[u] = c
for ci, c in enumerate(sorted(NM)):
    sheet(sorted(u for u in CAT if CAT[u] == c), f'A27 피험자 1 — {NM[c]} (seed 42, 평가 R2 0번 뷰, 밝기 후처리 뒤 · 아래 숫자 = 무늬 양 s₁ · s₂)', f'{O}/A27_정성_{ci + 1:02d}_{NM[c]}.png')
full = {u[:30]: u for u in CAT}
sheet([full[u] for u in T['diff10']], 'A27 피험자 1 — 갈래 값과 피질 값이 다르게 나온 물체 10개 (생성물 s₁ 차가 큰 순)', f'{O}/A27_정성_14_갈래값·피질값_차이큰10개.png')
print('done')
