# -*- coding: utf-8 -*-
# A14 S2a 정성 (로컬): 범주 13장, 열 = 자극 · Base · 오라클 진짜(렌더 진짜, S1) · 피질 진짜 · 피질 섞기 (피험자 1, val, seed 42, s_A 4), 칸 아래 생성 s₁ / s₂ (자극 칸은 자극 값, 피질 칸은 넣은 a 값도)
# 사용: python a14_s2a_qual.py <받은 폴더(frames/ · base/ · rd_true/ · cx1_true/ · cx1_shuf/ 각 r0 png + eval json)> <출력 폴더>
import os, sys, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
R, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
NM = dict(zip('02691156 02828884 02933112 02958343 03001627 03211117 03636649 03691459 04090263 04256520 04379243 04401088 04530566'.split(), 'airplane bench cabinet car chair display lamp loudspeaker rifle sofa table telephone watercraft'.split()))
COLS = [('frames', '자극'), ('base', 'Base'), ('rd_true', '오라클 진짜 (S1 렌더 진짜)'), ('cx1_true', '피질 진짜'), ('cx1_shuf', '피질 섞기')]
J = {c: json.load(open(f'{R}/{c}.json'))['obj'] for c, _ in COLS[1:]}
U = sorted(set.intersection(*[set(v) for v in J.values()])); cats = sorted({J['base'][u]['cat'] for u in U})
for ci, cat in enumerate(cats):
    us = [u for u in U if J['base'][u]['cat'] == cat]
    fig, ax = plt.subplots(len(us), len(COLS), figsize=(2.3 * len(COLS), 2.45 * len(us) + 0.6), squeeze=False)
    fig.suptitle(f'A14 S2a 피질 판독 a 넣기 (피험자 1) — {NM.get(cat, cat)} (val · seed 42 · s_A 4 · 칸 아래 생성 s₁ / s₂)', x=0.01, ha='left', fontsize=12, fontweight='bold')
    for i, u in enumerate(us):
        for j, (c, t) in enumerate(COLS):
            a = ax[i, j]; a.axis('off'); f = f'{R}/{c}/{u}/0.png' if c == 'frames' else f'{R}/{c}/{u}.png'
            if os.path.exists(f):
                im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); a.imshow(bg.convert('RGB'))
            if i == 0: a.set_title(t, fontsize=10, loc='left')
            if c == 'frames': s = J['base'][u]['stim']; lab = f's₁ {s[0]:+.2f} / s₂ {s[1]:+.2f}'
            else:
                s = J[c][u]['s12']; lab = f's₁ {s[0]:+.2f} / s₂ {s[1]:+.2f}' if s else '—'
                if c.startswith('cx'): lab += f'\n(넣은 a {J[c][u]["a"][0]:+.2f} / {J[c][u]["a"][1]:+.2f})'
            a.text(0.02, -0.02, lab, transform=a.transAxes, fontsize=8, va='top')
        ax[i, 0].text(-0.08, 0.5, u[:9], transform=ax[i, 0].transAxes, fontsize=8, color='gray', ha='right', va='center')
    plt.tight_layout(rect=(0.03, 0, 1, 0.98)); fig.savefig(f'{O}/A14_S2a_정성_{ci + 1:02d}_{NM.get(cat, cat)}.png', dpi=110); plt.close(fig); print(cat, len(us))
