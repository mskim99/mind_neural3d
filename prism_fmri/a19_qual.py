# -*- coding: utf-8 -*-
# A19 정성 (12-20): a14_s3_qual.py 그대로 · 열 = 자극 · GT · Base · 전체 · Semantic 끔 · Appearance 끔 · Perceptive 끔, 렌더 = 평가 R2 0번 뷰(밝기 후처리 뒤)
# 원판 설명 — A14 S3 정성 (로컬): 피험자마다 category 13장, 열 = 자극(프레임 0) · GT(R2 0번 뷰) · Base · A14 · A14 섞기
#  렌더 = 생성 때 찍은 Gaussian 0번 뷰(자극 카메라 yaw 90 · 고도 30, 밝기 후처리 전) — 후처리판은 나중에 바꿔 끼움
#  셀 아래: 자극 = 자극 s₁ · s₂ (a9 전체 표준화) / A14 · 섞기 = 넣은 a (판독, OOF 표준화)
# 사용: python a14_s3_qual.py <받은 폴더(app_target_global.npz, s<k>/)> <출력 폴더> <피험자 번호> [렌더 이름]
import os, sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
R, O, S = sys.argv[1], sys.argv[2], sys.argv[3]; RN = sys.argv[4] if len(sys.argv) > 4 else '평가 R2 0번 뷰, 밝기 후처리 뒤'
os.makedirs(O, exist_ok=True); D = f'{R}/s{S}'
NM = dict(zip('02691156 02828884 02933112 02958343 03001627 03211117 03636649 03691459 04090263 04256520 04379243 04401088 04530566'.split(), 'airplane bench cabinet car chair display lamp loudspeaker rifle sofa table telephone watercraft'.split()))
z = np.load(f'{R}/app_target_global.npz'); APP = {k.split('/')[1]: (v - z['mp']) / z['sdp'] for k, v, ok in zip(z['keys'], z['app'], z['ok']) if ok}
AT, AM = json.load(open(f'{D}/a_cx{S}_true.json')), json.load(open(f'{D}/a_cx{S}_mean.json'))
CAT = {}
for l in open(f'{D}/test_list.txt'):
    if l.strip(): c, u = l.strip().split('/')[:2]; CAT[u] = c
COLS = [('stim', '자극'), ('gt', 'GT'), ('base', 'Base'), ('full', '전체'), ('noS', 'Semantic 끔'), ('noA', 'Appearance 끔'), ('noP', 'Perceptive 끔')]
f2 = lambda v: f's₁ {v[0]:+.2f} · s₂ {v[1]:+.2f}'
for ci, c in enumerate(sorted(NM)):
    us = sorted(u for u in CAT if CAT[u] == c)
    fig, ax = plt.subplots(len(us), len(COLS), figsize=(2.4 * len(COLS), 2.7 * len(us) + 0.6), squeeze=False)
    fig.suptitle(f'A19 피험자 {S} — {NM[c]} (test, seed 42, {RN})', x=0.01, ha='left', fontsize=11, fontweight='bold')
    for i, u in enumerate(us):
        for j, (d, t) in enumerate(COLS):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
            f = f'{D}/{d}/{u}.png'
            if os.path.exists(f):
                im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); a.imshow(bg.convert('RGB'))
            else: a.text(0.5, 0.5, '생성 전', ha='center', va='center', color='gray', transform=a.transAxes)
            lab = {'stim': f2(APP[u]) if u in APP else '', 'full': 'a ' + f2(AT[u]) if u in AT else '', 'noA': 'a ' + f2(AM[u]) if u in AM else ''}.get(d, '')
            if lab: a.set_xlabel(lab, fontsize=7.5)
            if i == 0: a.set_title(t, fontsize=10, loc='left', fontweight='bold' if d == 'full' else 'normal')
        ax[i, 0].text(-0.06, 0.5, u[:8], transform=ax[i, 0].transAxes, fontsize=8, color='gray', ha='right', va='center')
    plt.tight_layout(rect=(0.03, 0, 1, 0.97)); fig.savefig(f'{O}/A19_피험자{S}_정성_{ci + 1:02d}_{NM[c]}.png', dpi=90); plt.close(fig)
print('done', S)
