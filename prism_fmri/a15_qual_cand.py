# -*- coding: utf-8 -*-
# A15 ③ 비교 정성 후보 (로컬, 총괄 12-18 02:56 정정): 피험자 1, MinD-3D++ 저자 공개 결과 범주 맞음 ∩ 새 Base(A12 재실행 Rnb) 범주 맞음 물체를 category마다 한 장
#  열 = 자극(프레임 0) · GT(R2 0번 뷰) · MinD-3D++(R2 0번 뷰) · Ours(새 Base, R2 0번 뷰). 원래 MinD-3D Fig.5 물체는 맞으면 맨 앞(★)
#  범주 = d1_clip.py 6뷰 평균 CLIP (Base 평가와 같은 식)
# 사용: python a15_qual_cand.py <받은 폴더(stim/ gt/ mpp/ ours/ <u>.png, clip_mpp.json, clip_ours.json, test_list.txt)> <출력 폴더>
import os, sys, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
R, O = sys.argv[1], sys.argv[2]; os.makedirs(O, exist_ok=True)
NM = dict(zip('02691156 02828884 02933112 02958343 03001627 03211117 03636649 03691459 04090263 04256520 04379243 04401088 04530566'.split(), 'airplane bench cabinet car chair display lamp loudspeaker rifle sofa table telephone watercraft'.split()))
FIG5 = ['6e91124a', '1b77f2fb', '5695a98b', '336fcd76', 'b5d0ae4f']
CAT = {}
for l in open(f'{R}/test_list.txt'):
    if l.strip(): c, u = l.strip().split('/')[:2]; CAT[u] = c
CM, CO = json.load(open(f'{R}/clip_mpp.json')), json.load(open(f'{R}/clip_ours.json'))
ok = lambda C, u: u in C and C[u]['pred'] == CAT[u]
S = {'n': len(CAT), 'mpp_acc': sum(ok(CM, u) for u in CAT) / len(CAT), 'ours_acc': sum(ok(CO, u) for u in CAT) / len(CAT), 'cat': {}}
COLS = [('stim', '자극'), ('gt', 'GT'), ('mpp', 'MinD-3D++'), ('ours', 'Ours')]
for ci, c in enumerate(sorted(NM)):
    us = sorted(u for u in CAT if CAT[u] == c); both = [u for u in us if ok(CM, u) and ok(CO, u)]
    both = sorted(both, key=lambda u: (not any(u.startswith(f) for f in FIG5), u))
    S['cat'][NM[c]] = {'n': len(us), 'mpp': sum(ok(CM, u) for u in us), 'ours': sum(ok(CO, u) for u in us), 'both': both,
                      'fig5': [(u, ok(CM, u), ok(CO, u)) for u in us if any(u.startswith(f) for f in FIG5)]}
    rows = both if both else []
    fig, ax = plt.subplots(max(len(rows), 1), len(COLS), figsize=(2.4 * len(COLS), 2.5 * max(len(rows), 1) + 0.7), squeeze=False)
    fig.suptitle(f'{NM[c]} — 둘 다 범주 맞음 {len(both)} / {len(us)} (MinD-3D++ {S["cat"][NM[c]]["mpp"]} · Ours {S["cat"][NM[c]]["ours"]}, 피험자 1, ★ = MinD-3D Fig.5 물체)', x=0.01, ha='left', fontsize=11, fontweight='bold')
    for i, u in enumerate(rows):
        for j, (d, t) in enumerate(COLS):
            a = ax[i, j]; a.axis('off'); f = f'{R}/{d}/{u}.png'
            if os.path.exists(f):
                im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); a.imshow(bg.convert('RGB'))
            if i == 0: a.set_title(t, fontsize=10, loc='left', fontweight='bold' if d == 'ours' else 'normal')
        ax[i, 0].text(-0.06, 0.5, ('★ ' if any(u.startswith(f) for f in FIG5) else '') + u[:8], transform=ax[i, 0].transAxes, fontsize=8, color='gray', ha='right', va='center')
    if not rows:
        for a in ax[0]: a.axis('off')
        ax[0, 0].text(0, 0.5, '둘 다 맞은 물체 없음', fontsize=11)
    plt.tight_layout(rect=(0.03, 0, 1, 0.97)); fig.savefig(f'{O}/A15_비교후보_{ci + 1:02d}_{NM[c]}.png', dpi=100); plt.close(fig)
    print(f'{NM[c]:12s} {len(us):2d} | MinD-3D++ {S["cat"][NM[c]]["mpp"]:2d} · Ours {S["cat"][NM[c]]["ours"]:2d} · 둘 다 {len(both):2d} | Fig.5 {S["cat"][NM[c]]["fig5"]}')
json.dump(S, open(f'{O}/candidates.json', 'w'), indent=1); print(f'범주 정확도 MinD-3D++ {S["mpp_acc"]:.3f} · Ours {S["ours_acc"]:.3f}')
