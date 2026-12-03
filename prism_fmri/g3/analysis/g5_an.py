# -*- coding: utf-8 -*-
# G-5 ㉮ · ㉯ (로컬): 16개 × 조건 [얼린 · A(문턱 0 · CFG 5) · 문턱 −1 · 문턱 −2 · CFG 2.5 · CFG 0] 구조 수치 + 정성 그림 (g4_an.py에서 조건만 바꿈)
#  구조: 64³ 점유 덩어리 수(26-연결) · GT와 IoU · 점유 칸 수. 얼린 · A · GT = G-3 (_src/G-3/prism_g3), 문턱 · CFG = _src/G-5/prism_g5/a/<조건>
#  그림 행 = [자극 · GT · 얼린 · A · 문턱 −1 · 문턱 −2 · CFG 2.5 · CFG 0], 얼린 · A 렌더는 G-3 그림과 같은 것(G-2 평가 R2 뷰 0)
# 사용: python -I -X utf8 g5_an.py
import os, json, numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw, ImageFont
B1 = r'C:\Users\jinsw712\Desktop\Files\EEG\.보고 자료\261201_결과모음\_src'; B2 = r'C:\Users\jinsw712\Desktop\Files\EEG\.보고 자료\261202_결과모음'
G3 = B2 + r'\_src\G-3\prism_g3'; G4 = B2 + r'\_src\G-5\prism_g5\a'; Q = B1 + r'\G-1\qual'; G2 = B1 + r'\G-2\fair_eval_ref\out'
OUT = B2 + r'\G-5_미세조정_CFG·문턱_그림'; os.makedirs(OUT, exist_ok=True)
CAT = [l.split() for l in open(r'C:\Users\jinsw712\Desktop\Files\EEG\mind_neural3d\prism_fmri\g3\g3_test16_cat.tsv') if l.strip()]
ORDER = ['car', 'chair', 'sofa', 'cabinet', 'lamp']; CAT.sort(key=lambda x: (ORDER.index(x[1]), x[0]))
CONDS = [('fixed', '얼린', f'{G3}/ss_fixed'), ('A', 'A (문턱 0 · CFG 5)', f'{G3}/ss_A'), ('t1', 'A · 문턱 -1', f'{G4}/t1/ss'), ('t2', 'A · 문턱 -2', f'{G4}/t2/ss'),
         ('c25', 'A · CFG 2.5', f'{G4}/c25/ss'), ('c0', 'A · CFG 0', f'{G4}/c0/ss')]
def occ(d, u): return np.unpackbits(np.load(f'{d}/occ/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
R = {}
for u, c in CAT:
    g = occ(f'{G3}/ss_gt', u); R[u] = {'cat': c}
    for k, _, d in CONDS:
        o = occ(d, u); R[u][k] = {'n': int(o.sum()), 'comp': int(ndimage.label(o, structure=np.ones((3, 3, 3)))[1]), 'iou': float((g & o).sum() / max((g | o).sum(), 1))}
tab = {}
for grp, sel in (('car', lambda c: c == 'car'), ('other', lambda c: c != 'car')):
    rr = [r for r in R.values() if sel(r['cat'])]
    tab[grp] = {k: {m: float(np.mean([r[k][m] for r in rr])) for m in ('n', 'comp', 'iou')} | {'n_multi': int(sum(r[k]['comp'] > 1 for r in rr))} for k, _, _ in CONDS}
for grp, v in tab.items():
    print(grp); [print(f'  {k:6s} 덩어리 {x["comp"]:.2f} (2개 이상 {x["n_multi"]}) IoU {x["iou"]:.3f} 점유 {x["n"]:.0f}') for k, x in v.items()]
json.dump({'per_obj': R, 'by_group': tab}, open(B2 + r'\_src\G-5\g5a_an.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
# 그림
P = {'stim': lambda u: f'{Q}/MinD-3D++/data/shape_targets/frames/{u}/0.png', 'gt': lambda u: f'{Q}/fair_eval/fair_eval/gt_render/R2/{u}/0.png',
     'fixed': lambda u: f'{G2}/yaw_s3st_s1/render_R2/{u}/0.png', 'A': lambda u: f'{G2}/yaw_g2A_s01/render_R2/{u}/0.png'}
for k in ('t1', 't2', 'c25', 'c0'): P[k] = (lambda kk: lambda u: f'{G4}/{kk}/render/{u}/0.png')(k)
ROWS = [('stim', '자극 프레임'), ('gt', 'GT')] + [(k, t) for k, t, _ in CONDS]
CW = 200; HH = 60; LW = 230; f = ImageFont.truetype('C:/Windows/Fonts/malgun.ttf', 17); fb = ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf', 18)
def cell(p):
    if not os.path.exists(p): c = Image.new('RGB', (CW, CW), 'white'); ImageDraw.Draw(c).text((CW // 2, CW // 2), '없음', font=f, fill='red', anchor='mm'); return c
    im = Image.open(p).convert('RGBA'); w = Image.new('RGB', im.size, 'white'); w.paste(im, mask=im.split()[3]); im = w
    bb = Image.eval(im.convert('L'), lambda x: 255 if x < 250 else 0).getbbox()
    if bb: im = im.crop(bb)
    im.thumbnail((CW - 14, CW - 14), Image.LANCZOS); c = Image.new('RGB', (CW, CW), 'white'); c.paste(im, ((CW - im.width) // 2, (CW - im.height) // 2)); return c
def page(items, title, out):
    W = LW + CW * len(items); H = 34 + HH + CW * len(ROWS); cv = Image.new('RGB', (W, H), 'white'); dr = ImageDraw.Draw(cv); dr.text((10, 8), title, font=fb, fill='black'); prev = None
    for j, (u, c) in enumerate(items):
        x = LW + j * CW
        if c != prev: dr.line((x, 34, x, H), fill=(170, 170, 170), width=2); dr.text((x + 4, 38), c, font=fb, fill='black'); prev = c
        dr.text((x + 4, 62), u[:8], font=f, fill=(90, 90, 90))
        for i, (k, _) in enumerate(ROWS): cv.paste(cell(P[k](u)), (x, 34 + HH + i * CW))
    for i, (_, t) in enumerate(ROWS): dr.text((LW - 10, 34 + HH + i * CW + CW // 2), t, font=f, fill='black', anchor='rm')
    cv.save(out); print(os.path.basename(out))
page(CAT[:8], '피험자 1 test 차 8개 — 미세조정 A에서 1단계 구조 문턱 · 형상 CFG만 바꿈 (S-3 토큰 · 쌍 1 조향 · seed 42)', f'{OUT}/정성_차8개_CFG·문턱.png')
page(CAT[8:], '피험자 1 test 의자 · 소파 · 캐비닛 · 램프 (G-3과 같은 물체) — A에서 구조 문턱 · 형상 CFG만 바꿈', f'{OUT}/정성_그밖8개_CFG·문턱.png')
