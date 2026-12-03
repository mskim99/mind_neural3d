# -*- coding: utf-8 -*-
# A-5 (12-03, 사용자 확인 10:50): 자극 프레임에 외형 단어를 CLIP ViT-L/14 zero-shot으로 붙임 — CPU만 (GPU 안 씀, d1_clip.py와 같은 모델 · 계산)
#  물체마다 10프레임(a5_frames.py, 물체 bbox로 자른 256²) 이미지 특징을 평균 → 단어 묶음마다 문장(템플릿 3개 평균, 정답 범주 이름을 넣음) 특징과 코사인 → softmax(100 ×)
#  단어 묶음: pattern (patterned · plain) / material (wood · metal · fabric · plastic · glass · stone) / gloss (glossy · matte)
# 출력: <out>/a5_clip.json {key: {"pattern": [p…], "material": [p…], "gloss": [p…]}}, <out>/a5_imgfeat.npz (keys, feat [N, 768])
import os, sys, json, time, argparse
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
p = argparse.ArgumentParser(); p.add_argument('--frames', required=True); p.add_argument('--out', required=True)
p.add_argument('--model', default='openai/clip-vit-large-patch14')
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_grad_enabled(False)
NAME = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor',
        '03636649': 'lamp', '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone', '04530566': 'boat'}
GROUPS = {
    'pattern': {'patterned': ['a photo of a {c} with a patterned surface.', 'a {c} with stripes, prints or patterns on it.', 'a rendering of a patterned {c}.'],
                'plain': ['a photo of a plain {c} with a single solid color.', 'a {c} with a plain, uniform surface.', 'a rendering of a plain {c}.']},
    'material': {m: ['a photo of a {c} made of ' + m + '.', 'a ' + m + ' {c}.', 'a rendering of a {c} made of ' + m + '.'] for m in ('wood', 'metal', 'fabric', 'plastic', 'glass', 'stone')},
    'gloss': {'glossy': ['a photo of a shiny, glossy {c}.', 'a {c} with a glossy, reflective surface.', 'a rendering of a glossy {c}.'],
              'matte': ['a photo of a matte {c}.', 'a {c} with a dull, non-reflective surface.', 'a rendering of a matte {c}.']}}
M = CLIPModel.from_pretrained(a.model).eval(); P = CLIPProcessor.from_pretrained(a.model)
def TF(**k): return M.text_projection(M.text_model(**k)[1])        # d1_clip.py와 같은 계산 (pooled → projection)
def IF(**k): return M.visual_projection(M.vision_model(**k)[1])
TXT = {}
for syn, cn in NAME.items():
    for g, W in GROUPS.items():
        T = []
        for w, tpl in W.items():
            t = TF(**P(text=[s.format(c=cn) for s in tpl], return_tensors='pt', padding=True)); t = t / t.norm(dim=-1, keepdim=True); t = t.mean(0); T.append(t / t.norm())
        TXT[syn, g] = torch.stack(T)
D = sorted(d for d in os.listdir(a.frames) if os.path.isdir(os.path.join(a.frames, d)))
R, KS, FE = {}, [], []; t0 = time.time()
for i, d in enumerate(D):
    fs = [os.path.join(a.frames, d, f'{k}.jpg') for k in range(10) if os.path.exists(os.path.join(a.frames, d, f'{k}.jpg'))]
    if not fs: continue
    f = IF(**P(images=[Image.open(x).convert('RGB') for x in fs], return_tensors='pt')); f = f / f.norm(dim=-1, keepdim=True); f = f.mean(0); f = f / f.norm()
    syn = d.split('__')[0]; key = d.replace('__', '/')
    R[key] = {g: [round(float(x), 4) for x in (100 * TXT[syn, g] @ f).softmax(0)] for g in GROUPS}; R[key]['nframe'] = len(fs); KS.append(key); FE.append(f.numpy())
    if (i + 1) % 50 == 0: el = time.time() - t0; print(f'{i + 1}/{len(D)} · {(i + 1) / el:.2f}개/s · 끝 {time.strftime("%H:%M", time.localtime(time.time() + el / (i + 1) * (len(D) - i - 1)))}', flush=True)
json.dump({'words': {g: list(W) for g, W in GROUPS.items()}, 'obj': R}, open(f'{a.out}/a5_clip.json', 'w'), indent=0)
np.savez(f'{a.out}/a5_imgfeat.npz', keys=np.array(KS), feat=np.stack(FE).astype(np.float32))
print('A5_CLIP_DONE', len(R), time.strftime('%H:%M:%S'), flush=True)
