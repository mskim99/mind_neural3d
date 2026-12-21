# -*- coding: utf-8 -*-
# A28 정성 (로컬): 피험자 1 category 13장 × 8개, 열 = 자극 · GT · 7명 모델 Base · 1명 모델 판들 (평가 R2 0번 뷰, 밝기 후처리 뒤)
# 사용: python a28_qual.py <qpack 폴더> <출력 폴더> <열=제목,...>   예: s2857=1명 모델 2,857 step,s7000=1명 모델 7,000 step
import os, sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
Q, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
NM = dict(zip('02691156 02828884 02933112 02958343 03001627 03211117 03636649 03691459 04090263 04256520 04379243 04401088 04530566'.split(), 'airplane bench cabinet car chair display lamp loudspeaker rifle sofa table telephone watercraft'.split()))
COLS = [('stim', '자극'), ('gt', 'GT'), ('base', '7명 모델 (Base)')] + [tuple(kv.split('=', 1)) for kv in sys.argv[3].split(',')]
def img(a, f):
    im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); a.imshow(bg.convert('RGB'))
def sheet(us, title, out):
    fig, ax = plt.subplots(len(us), len(COLS), figsize=(2.4 * len(COLS), 2.5 * len(us) + 0.6), squeeze=False)
    fig.suptitle(title, x=0.01, ha='left', fontsize=11, fontweight='bold')
    for i, u in enumerate(us):
        for j, (d, t) in enumerate(COLS):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
            f = f'{Q}/{d}/{u}.png'
            if os.path.exists(f): img(a, f)
            else: a.text(0.5, 0.5, '없음', ha='center', va='center', color='gray', transform=a.transAxes)
            if i == 0: a.set_title(t, fontsize=10, loc='left')
        ax[i, 0].text(-0.06, 0.5, u[:8], transform=ax[i, 0].transAxes, fontsize=8, color='gray', ha='right', va='center')
    plt.tight_layout(rect=(0.03, 0, 1, 0.97)); fig.savefig(out, dpi=90); plt.close(fig)
CAT = {}
for l in open(f'{Q}/list.txt'):
    if l.strip(): c, u = l.strip().split('/')[:2]; CAT[u] = c
for ci, c in enumerate(sorted(NM)):
    sheet(sorted(u for u in CAT if CAT[u] == c), f'A28 피험자 1 — {NM[c]} (seed 42, 평가 R2 0번 뷰, 밝기 후처리 뒤)', f'{O}/A28_정성_{ci + 1:02d}_{NM[c]}.png')
print('done')
