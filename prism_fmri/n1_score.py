# N-1 (12-08): seed 후보 고르기 — GT 안 봄. 후보마다 12방위 렌더(자극 카메라, 512) → open_clip ViT-H-14 이미지 특징(정규화) 평균 → P-10 Semantic 출력 sem_clip과 cos, 가장 큰 후보
#  sem_clip = Semantic 출력의 CLIP 투영(1024) — 학습에서 ViT-H-14(laion2b) 텍스트 프로토타입과 맞추는 공간이라 같은 모델의 이미지 특징과 비교
# 사용: python n1_score.py --comp components.npz --names list.txt --cand 42=<렌더 루트> 0=<루트> ... --out score.json
import os, json, argparse, numpy as np, torch, open_clip
from PIL import Image
p = argparse.ArgumentParser(); p.add_argument('--comp', required=True); p.add_argument('--names', required=True); p.add_argument('--cand', nargs='+', required=True)
p.add_argument('--out', required=True); p.add_argument('--nview', type=int, default=12); a = p.parse_args()
d = np.load(a.comp, allow_pickle=True); SC = {str(n).split('/')[-1]: v / np.linalg.norm(v) for n, v in zip(d['name'], d['clip'])}
names = [l.strip() for l in open(a.names) if l.strip()]; C = dict(x.split('=', 1) for x in a.cand)
m, _, pre = open_clip.create_model_and_transforms('ViT-H-14', pretrained='laion2b_s32b_b79k'); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; m = m.to(dev).eval()
def img(p):
    im = Image.open(p).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.alpha_composite(im); return pre(bg.convert('RGB'))
R = {}
for i, u in enumerate(names):
    R[u] = {'cos': {}}
    for s, root in C.items():
        fs = [f'{root}/{u}/{k}.png' for k in range(a.nview)]
        if not all(os.path.exists(f) for f in fs): continue
        with torch.no_grad():
            f = m.encode_image(torch.stack([img(x) for x in fs]).to(dev)).float(); f = torch.nn.functional.normalize(f, dim=-1).mean(0)
        f = (f / f.norm()).cpu().numpy(); R[u]['cos'][s] = round(float(f @ SC[u]), 5)
    if R[u]['cos']: R[u]['pick'] = max(R[u]['cos'], key=R[u]['cos'].get)
    if (i + 1) % 10 == 0: print(f'[score {i + 1}/{len(names)}]', flush=True)
json.dump(R, open(a.out, 'w'), indent=1)
from collections import Counter; print('N1_SCORE_DONE', len(R), dict(Counter(r.get('pick') for r in R.values())), flush=True)
