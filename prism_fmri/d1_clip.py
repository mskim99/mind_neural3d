# -*- coding: utf-8 -*-
# D-1 기준 바꿈 (11-30 사용자 18:04): 평가 렌더(R2, 6뷰, 방향 보정 뒤)를 CLIP ViT-L/14 zero-shot으로 13범주에 매김 — CPU만 (GPU 안 씀)
#  물체마다 6뷰 이미지 특징을 평균 → 13범주 문장(템플릿 4개 평균) 특징과 코사인 → 가장 높은 범주. 배경은 흰색으로 합성
#  --dirs 이름=폴더(…/render_R2 또는 gt_render/R2, 그 아래 <uid>/0..5.png) 여러 개 → <out>/<이름>.json {uid: {"pred": synset, "score": [13]}}
import os, sys, json, time, argparse
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
p = argparse.ArgumentParser(); p.add_argument('--dirs', nargs='+', required=True); p.add_argument('--out', required=True)
p.add_argument('--model', default='openai/clip-vit-large-patch14'); p.add_argument('--bs', type=int, default=24)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_grad_enabled(False)
NAME = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor',
        '03636649': 'lamp', '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone', '04530566': 'boat'}
CATS = sorted(NAME); TPL = ['a 3D object of a {}.', 'a 3D rendering of a {}.', 'a photo of a {}.', 'a rendering of a {} on a white background.']
M = CLIPModel.from_pretrained(a.model).eval(); P = CLIPProcessor.from_pretrained(a.model)
# 12-02 G-2: 새 transformers는 get_*_features가 텐서 대신 BaseModelOutputWithPooling을 돌려줌 → 옛 get_*_features와 같은 계산(pooled → projection)을 직접 함
def TF(**k): return M.text_projection(M.text_model(**k)[1])
def IF(**k): return M.visual_projection(M.vision_model(**k)[1])
T = []
for c in CATS:
    t = TF(**P(text=[s.format(NAME[c]) for s in TPL], return_tensors='pt', padding=True)); t = t / t.norm(dim=-1, keepdim=True); t = t.mean(0); T.append(t / t.norm())
T = torch.stack(T)
def white(f):
    im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.alpha_composite(im); return bg.convert('RGB')
for kv in a.dirs:
    name, d = kv.split('=', 1); of = f'{a.out}/{name}.json'
    if os.path.exists(of): print('있음', of, flush=True); continue
    U = sorted(os.listdir(d)); R = {}; t0 = time.time()
    for k, u in enumerate(U):
        fs = [f'{d}/{u}/{v}.png' for v in range(6) if os.path.exists(f'{d}/{u}/{v}.png')]
        if not fs: continue
        f = IF(**P(images=[white(x) for x in fs], return_tensors='pt')); f = f / f.norm(dim=-1, keepdim=True); f = f.mean(0); f = f / f.norm()
        s = (100 * T @ f).softmax(0).numpy(); R[u] = {'pred': CATS[int(s.argmax())], 'score': [round(float(x), 4) for x in s], 'nview': len(fs)}
        if (k + 1) % 26 == 0: el = time.time() - t0; print(f'{name} {k + 1}/{len(U)} · {(k + 1) / el:.2f}개/s · 끝 {time.strftime("%H:%M", time.localtime(time.time() + el / (k + 1) * (len(U) - k - 1)))}', flush=True)
    json.dump(R, open(of, 'w'), indent=0); print('CLIP_DONE', name, len(R), time.strftime('%H:%M:%S'), flush=True)
print('ALL_DONE', time.strftime('%H:%M:%S'), flush=True)
