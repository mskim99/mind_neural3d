# A-21 색 비교 그림: train 16(유채 8 · 무채 8) × 조건, 뷰 0(방위 30 · 고도 20) TRELLIS 렌더를 흰 바탕에
import sys, os, json, numpy as np
from PIL import Image, ImageDraw
A = sys.argv[1]; O = sys.argv[2]; tags = sys.argv[3].split(','); view = int(sys.argv[4]) if len(sys.argv) > 4 else 0
U = [l.strip() for l in open(sys.argv[5] if len(sys.argv) > 5 else f'{A}/t16.txt') if l.strip()][int(sys.argv[6]) if len(sys.argv) > 6 else 0:int(sys.argv[7]) if len(sys.argv) > 7 else None]; S = 160; W = Image.new('RGB', (S * (len(U) + 1), S * len(tags)), 'white'); d = ImageDraw.Draw(W)
for r, t in enumerate(tags):
    d.text((5, r * S + S // 2), t, fill='black')
    for c, u in enumerate(U):
        f = f'{A}/gen/{t}/{u}/{view}.png' if t != 'GT' else f'{os.path.dirname(A)}/data/shape_targets/frames/{u}/0.png'
        if not os.path.exists(f): continue
        im = Image.open(f).convert('RGBA')
        if t == 'GT':   # 자극 영상 프레임(자르지 않고 통째로)
            bb = im.convert('RGB'); bb.thumbnail((S - 4, S - 4)); W.paste(bb, ((c + 1) * S + (S - bb.size[0]) // 2, r * S + (S - bb.size[1]) // 2))
            if r == 0: d.text(((c + 1) * S + 4, 2), (('유채 ' if c < 8 else '무채 ') if len(sys.argv) <= 5 else '') + u[:6], fill='black')
            continue
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.alpha_composite(im)
        bb = bg.convert('RGB'); a = np.asarray(im)[..., 3] > 10
        if a.any():
            ys, xs = np.where(a); m = 12; bb = bb.crop((max(xs.min() - m, 0), max(ys.min() - m, 0), min(xs.max() + m, 511), min(ys.max() + m, 511)))
        bb.thumbnail((S - 4, S - 4)); W.paste(bb, ((c + 1) * S + (S - bb.size[0]) // 2, r * S + (S - bb.size[1]) // 2))
        if r == 0: d.text(((c + 1) * S + 4, 2), (('유채 ' if c < 8 else '무채 ') if len(sys.argv) <= 5 else '') + u[:6], fill='black')
W.save(O); print(O)
