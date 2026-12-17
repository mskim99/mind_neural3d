# -*- coding: utf-8 -*-
# A15 ① 정성 (로컬): 피험자마다 category 13장, 열 = 자극(프레임 0) · GT(R2 0번 뷰) · 12-14 Base(보정 전) · 새 Base(생성 뒤 밝기 × k), 렌더 = 평가 R2 0번 뷰
# 사용: python a15_qual_sub.py <받은 폴더/s<k>(stim/ gt/ old/ new/ <u>.png, test_list.txt)> <출력 폴더> <피험자 번호>
import os, sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
R, O, S = sys.argv[1], sys.argv[2], sys.argv[3]; os.makedirs(O, exist_ok=True)
NM = dict(zip('02691156 02828884 02933112 02958343 03001627 03211117 03636649 03691459 04090263 04256520 04379243 04401088 04530566'.split(), 'airplane bench cabinet car chair display lamp loudspeaker rifle sofa table telephone watercraft'.split()))
CAT = {}
for l in open(f'{R}/test_list.txt'):
    if l.strip(): c, u = l.strip().split('/')[:2]; CAT[u] = c
COLS = [('stim', '자극'), ('gt', 'GT'), ('old', '12-14 Base (보정 전)'), ('new', '새 Base (밝기 × k)')]
for ci, c in enumerate(sorted(NM)):
    us = sorted(u for u in CAT if CAT[u] == c)
    fig, ax = plt.subplots(len(us), len(COLS), figsize=(2.4 * len(COLS), 2.4 * len(us) + 0.6), squeeze=False)
    fig.suptitle(f'피험자 {S} — {NM[c]} (test, seed 42, 평가 R2 0번 뷰)', x=0.01, ha='left', fontsize=11, fontweight='bold')
    for i, u in enumerate(us):
        for j, (d, t) in enumerate(COLS):
            a = ax[i, j]; a.axis('off'); f = f'{R}/{d}/{u}.png'
            if os.path.exists(f):
                im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); a.imshow(bg.convert('RGB'))
            if i == 0: a.set_title(t, fontsize=10, loc='left', fontweight='bold' if d == 'new' else 'normal')
        ax[i, 0].text(-0.06, 0.5, u[:8], transform=ax[i, 0].transAxes, fontsize=8, color='gray', ha='right', va='center')
    plt.tight_layout(rect=(0.03, 0, 1, 0.97)); fig.savefig(f'{O}/A15_피험자{S}_정성_{ci + 1:02d}_{NM[c]}.png', dpi=90); plt.close(fig)
print('done', S)
