# -*- coding: utf-8 -*-
# G-3 ㉮ 정성: 피험자 1 test 16개, 행 = [자극 프레임 · GT · 고정 생성기 · A(미세조정) · GT 구조 넣기], 뷰 0(자극 카메라), 흰 배경 · 물체 크기 맞춤
#  자극 · GT = 261201 _src/G-1/qual, 고정 · A = 261201 _src/G-2 평가 렌더 R2 뷰 0, GT 구조 넣기 = _src/G-3/prism_g3/gtgen/render
#  + 구조 행 2개(GT · A 점유 64³를 가운데 단면으로)는 따로 그림 (정성_구조단면.png)
import os, numpy as np
from PIL import Image, ImageDraw, ImageFont
B1 = r'C:\Users\jinsw712\Desktop\Files\EEG\.보고 자료\261201_결과모음\_src'; B2 = r'C:\Users\jinsw712\Desktop\Files\EEG\.보고 자료\261202_결과모음'
Q = B1 + r'\G-1\qual'; G2 = B1 + r'\G-2\fair_eval_ref\out'; G3 = B2 + r'\_src\G-3\prism_g3'; OUT = B2 + r'\G-3_미세조정_찢어짐_원인확인_그림'; os.makedirs(OUT, exist_ok=True)
CAT = [l.split() for l in open(r'C:\Users\jinsw712\Desktop\Files\EEG\mind_neural3d\prism_fmri\g3\g3_test16_cat.tsv') if l.strip()]
ORDER = ['car', 'chair', 'sofa', 'cabinet', 'lamp']; CAT.sort(key=lambda x: (ORDER.index(x[1]), x[0]))
P = {'stim': lambda u: f'{Q}/MinD-3D++/data/shape_targets/frames/{u}/0.png', 'gt': lambda u: f'{Q}/fair_eval/fair_eval/gt_render/R2/{u}/0.png',
     'fixed': lambda u: f'{G2}/yaw_s3st_s1/render_R2/{u}/0.png', 'A': lambda u: f'{G2}/yaw_g2A_s01/render_R2/{u}/0.png', 'gtz': lambda u: f'{G3}/gtgen/render/{u}/0.png'}
ROWS = [('stim', '자극 프레임'), ('gt', 'GT'), ('fixed', '얼린 생성기'), ('A', 'A 미세조정 (진짜 짝)'), ('gtz', 'GT 구조 넣기 (1단계 건너뜀)')]
CW = 200; HH = 60; LW = 260; f = ImageFont.truetype('C:/Windows/Fonts/malgun.ttf', 17); fb = ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf', 18)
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
page(CAT[:8], '피험자 1 test 차 8개 — GT 구조를 그대로 넣어 2단계만 생성하면 찢어지나 (문장 "a car", 조향 없음, seed 42)', f'{OUT}/정성_차8개_GT구조넣기.png')
page(CAT[8:], '피험자 1 test 의자 · 소파 · 캐비닛 · 램프 (A − 얼린 생성기 CD 증가 큰 2개씩) — GT 구조 넣기', f'{OUT}/정성_그밖8개_GT구조넣기.png')
# 구조 단면: GT · 얼린 · A 점유를 위에서 본 투영(위아래 축 합) — 속이 빈 껍데기면 가운데가 비어 보임
def occ(d, u): return np.unpackbits(np.load(f'{G3}/{d}/occ/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
S = 3; rows = [('ss_gt', 'GT 구조'), ('ss_fixed', '얼린 생성기 구조'), ('ss_A', 'A 구조')]
cv = Image.new('RGB', (LW + len(CAT) * 64 * S * 2, 34 + HH + len(rows) * 64 * S), 'white'); dr = ImageDraw.Draw(cv)
dr.text((10, 8), '구조 64³ 가운데 단면 (왼쪽 = 축 0 가운데, 오른쪽 = 축 1 가운데) — 검정 = 점유', font=fb, fill='black')
for j, (u, c) in enumerate(CAT):
    x = LW + j * 64 * S * 2; dr.text((x + 4, 40), f'{c} {u[:6]}', font=f, fill='black')
    for i, (d, t) in enumerate(rows):
        o = occ(d, u); a = (~o[32].T[::-1]).astype(np.uint8) * 255; b = (~o[:, 32].T[::-1]).astype(np.uint8) * 255
        im = Image.fromarray(np.concatenate([a, b], 1)).resize((64 * S * 2, 64 * S), Image.NEAREST); cv.paste(im, (x, 34 + HH + i * 64 * S))
        dr.rectangle((x, 34 + HH + i * 64 * S, x + 64 * S * 2 - 1, 34 + HH + (i + 1) * 64 * S - 1), outline=(200, 200, 200))
for i, (_, t) in enumerate(rows): dr.text((LW - 10, 34 + HH + i * 64 * S + 32 * S), t, font=f, fill='black', anchor='rm')
cv.save(f'{OUT}/정성_구조단면.png'); print('정성_구조단면.png')
