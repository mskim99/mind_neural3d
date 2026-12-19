# -*- coding: utf-8 -*-
# A13 정성 (로컬): 피험자 1 test 104, category 13장
#  열 = 자극(프레임 0) · GT(R2 0번 뷰) · Base · (가) 0 ~ 3 · (나) · (다) 0 ~ 3, 생성 열 = 빠른 렌더(방향 보정 · 0번 뷰 · 512², 밝기 후처리 전)
#  (가) · (나) 셀 오른쪽 아래 = 조건으로 쓴 train 그림(프레임 0) 썸네일, (다) 셀 아래 = 문장 색
# 사용: python a13_qual.py <받은 폴더(stim/ gt/ r_<set>/<u>/0.png, train/<t>.png, picks.json, test_list.txt)> <출력 폴더> [생성 열 렌더 이름]
import os, sys, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
R, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
RN = sys.argv[3] if len(sys.argv) > 3 else '0번 뷰 빠른 렌더 · 밝기 후처리 전'
NM = dict(zip('02691156 02828884 02933112 02958343 03001627 03211117 03636649 03691459 04090263 04256520 04379243 04401088 04530566'.split(), 'airplane bench cabinet car chair display lamp loudspeaker rifle sofa table telephone watercraft'.split()))
PK = json.load(open(f'{R}/picks.json'))
CAT = {}
for l in open(f'{R}/test_list.txt'):
    if l.strip(): c, u = l.strip().split('/')[:2]; CAT[u] = c
COLS = [('stim', '자극'), ('gt', 'GT'), ('base', 'Base')] + [(f'ga{j}', f'(가) {j}') for j in range(4)] + [('nb', '(나)')] + [(f'dc{j}', f'(다) {j}') for j in range(4)]
def load(f):
    im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); return bg.convert('RGB')
def path(d, u): return f'{R}/{d}/{u}.png' if d in ('stim', 'gt') else f'{R}/r_{d}/{u}/0.png'
for ci, c in enumerate(sorted(NM)):
    us = sorted(u for u in CAT if CAT[u] == c)
    fig, ax = plt.subplots(len(us), len(COLS), figsize=(1.9 * len(COLS), 2.15 * len(us) + 0.7), squeeze=False)
    fig.suptitle(f'A13 피험자 1 — {NM[c]} (test, seed 42, 생성 열 = {RN}) | (가) 예측 범주 train 무작위 · (나) Semantic 최근접 train · (다) "a {{색}} {{범주}}" 문장', x=0.01, ha='left', fontsize=10, fontweight='bold')
    for i, u in enumerate(us):
        p = PK.get(u, {}); pc = NM.get(p.get('pred_cat'), '?')
        for j, (d, t) in enumerate(COLS):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
            f = path(d, u)
            if os.path.exists(f): a.imshow(load(f))
            else: a.text(0.5, 0.5, '생성 · 렌더 전', ha='center', va='center', color='gray', fontsize=8, transform=a.transAxes)
            tu, lab = None, ''
            if d.startswith('ga'): tu = p['ga'][int(d[2])]; lab = f'train {pc} {tu[:6]}'
            elif d == 'nb': tu = p['nb']; lab = f'train {NM.get(p.get("nb_cat"), "?")} {tu[:6]}'
            elif d.startswith('dc'): lab = f'"a {p["col"][int(d[2])]} {pc}"'
            elif d == 'base': lab = f'예측 {pc}'
            if tu and os.path.exists(f'{R}/train/{tu}.png'):
                ins = a.inset_axes([0.62, 0.0, 0.38, 0.38]); ins.imshow(load(f'{R}/train/{tu}.png')); ins.set_xticks([]); ins.set_yticks([])
                [sp.set_edgecolor('#999') for sp in ins.spines.values()]
            if lab: a.set_xlabel(lab, fontsize=7)
            if i == 0: a.set_title(t, fontsize=9, loc='left')
        ax[i, 0].text(-0.06, 0.5, u[:8], transform=ax[i, 0].transAxes, fontsize=8, color='gray', ha='right', va='center')
    plt.tight_layout(rect=(0.02, 0, 1, 0.97)); fig.savefig(f'{O}/A13_피험자1_정성_{ci + 1:02d}_{NM[c]}.png', dpi=80); plt.close(fig)
print('done')
