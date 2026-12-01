# -*- coding: utf-8 -*-
# A-3 ㉠ (12-01 총괄 23:26 · 사용자 23:25): 문장 쌍 30개를 데이터로 1차 선별 — CLIP ViT-L/14(d1_clip.py와 같은 모델), GPU 0 fp16, 학습 없음
#  학습 물체(core_train) 자극 프레임 shape_targets/frames/<uid>/0..5.png(자극 영상 프레임 0 · 32 · … · 160)마다 이미지 특징 → 6장 평균 · 정규화
#  쌍 k: d_k = cos(이미지, "{a/an} {범주} {plus_k}") − cos(이미지, "{a/an} {범주} {minus_k}")  (범주 자리 = 그 물체의 정답 범주)
#  출력 <out> npz: keys [N] (core_train 키), d [N, 30], pairs [30, 2]. 상관 · 점수는 로컬(a3_an.py clip)
# 사용: python a3_clip.py --data_root $DR --frames $TGT/frames --out <npz>
import os, sys, time, argparse
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a3_steer_json import PAIRS30
p = argparse.ArgumentParser(); p.add_argument('--data_root', required=True); p.add_argument('--frames', required=True); p.add_argument('--out', required=True)
p.add_argument('--emb_out', default='')   # 12-02 총괄 03:01: 이미지 임베딩 · 문장 임베딩 저장 → plus 30 × minus 30 = 900조합을 로컬에서 계산
p.add_argument('--model', default='openai/clip-vit-large-patch14'); p.add_argument('--bs', type=int, default=48)
a = p.parse_args(); torch.set_grad_enabled(False)
NAME = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor',
        '03636649': 'lamp', '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone', '04530566': 'boat'}
art = lambda n: ('an ' if n[0] in 'aeiou' else 'a ') + n
TR = [l.strip() for l in open(os.path.join(a.data_root, 'annotations', 'core_train_list.txt')) if l.strip()]
M = CLIPModel.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval(); P = CLIPProcessor.from_pretrained(a.model)
K = sorted(PAIRS30); TXT = {}
for c, n in NAME.items():
    s = [f'{art(n)} {PAIRS30[k][j]}' for k in K for j in (0, 1)]
    t = M.get_text_features(**{x: v.cuda() for x, v in P(text=s, return_tensors='pt', padding=True).items()}).float(); TXT[c] = (t / t.norm(dim=-1, keepdim=True)).view(len(K), 2, -1)
def white(f):
    im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.alpha_composite(im); return bg.convert('RGB')
keys, D, EMB = [], [], []; t0 = time.time()
for i, k in enumerate(TR):
    c, u = k.split('/')[0], k.split('/')[-1]; fs = [f'{a.frames}/{u}/{v}.png' for v in range(6) if os.path.exists(f'{a.frames}/{u}/{v}.png')]
    if not fs or c not in TXT: continue
    f = M.get_image_features(pixel_values=P(images=[white(x) for x in fs], return_tensors='pt')['pixel_values'].cuda().half()).float()
    f = f / f.norm(dim=-1, keepdim=True); f = f.mean(0); f = f / f.norm()
    cs = TXT[c] @ f; D.append((cs[:, 0] - cs[:, 1]).cpu().numpy()); keys.append(k); EMB.append(f.cpu().numpy())
    if (i + 1) % 100 == 0: el = time.time() - t0; print(f'CLIP {i + 1}/{len(TR)} · {(i + 1) / el:.1f}개/s · 끝 {time.strftime("%H:%M", time.localtime(time.time() + el / (i + 1) * (len(TR) - i - 1)))}', flush=True)
np.savez(a.out, keys=np.array(keys), d=np.array(D, np.float32), pairs=np.array([PAIRS30[k] for k in K]))
if a.emb_out:   # img [N, D] (6프레임 평균 · 정규화), txt [13범주, 30쌍, 2(plus · minus), D] 정규화, cats [13]
    np.savez(a.emb_out, keys=np.array(keys), img=np.array(EMB, np.float32), txt=np.stack([TXT[c].cpu().numpy() for c in NAME]).astype(np.float32), cats=np.array(list(NAME)), pairs=np.array([PAIRS30[k] for k in K]))
print('A3_CLIP_DONE', len(keys), time.strftime('%H:%M:%S'), flush=True)
