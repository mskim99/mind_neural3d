# A28 인코더 확인 (12-21): 체크포인트 하나 × 피험자 하나의 test 104 — 토큰 1 − cos · MSE (prism_losses와 같은 식, 정답 = tgt/dino), Semantic 범주 정확도 (sem_clip · prototypes argmax)
#  train_prism.py validate()와 같은 계산을 피험자 하나로만 (P-10 7명 모델과 1명 모델을 같은 조건으로 비교)
# 사용: python a28_enc_check.py <ckpt> <data_root> <repo> <tgt> <sub> <out.json>
import os, sys, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
CK, DR, REPO, TGT, SUB, OUT = sys.argv[1:7]
ck = torch.load(CK, map_location='cpu', weights_only=False); SUBS = ck['subs']; SYN = [str(c) for c in ck['classes']]; si = SUBS.index(SUB); FR = list(range(2, 8))
model = build_from_ckpt(ck, REPO).cuda().eval()
ids = [l.strip() for l in open(f'{DR}/annotations/core_test_list.txt') if l.strip()]
ids = [k for k in ids if os.path.exists(f'{TGT}/dino/{k.split("/")[1]}.npy')]
cos, mse, hit = [], [], []
for i in range(0, len(ids), 8):
    ks = ids[i:i + 8]
    x = torch.from_numpy(np.stack([np.load(f'{DR}/{SUB}/npy_data/{k}.npy').astype(np.float32)[FR] for k in ks])).cuda()
    t = torch.from_numpy(np.stack([np.load(f'{TGT}/dino/{k.split("/")[1]}.npy') for k in ks])).cuda()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(x, torch.tensor(FR).expand(len(ks), -1).cuda(), torch.full((len(ks),), si, dtype=torch.long, device='cuda'))
    p = out['cond_tokens'].float(); t = t.float()
    cos += (1 - F.cosine_similarity(p, t, dim=-1)).mean(-1).tolist(); mse += ((p - t) ** 2).mean((1, 2)).tolist()
    hit += ((out['sem_clip'].float() @ model.prototypes.float().t()).argmax(-1).cpu() == torch.tensor([SYN.index(k.split('/')[0]) for k in ks])).float().tolist()
R = {'ckpt': CK, 'sub': SUB, 'n': len(ids), 'tok_1mcos': float(np.mean(cos)), 'tok_mse': float(np.mean(mse)), 'sem_acc': float(np.mean(hit))}
json.dump(R, open(OUT, 'w'), indent=1); print('A28_ENC_CHECK', json.dumps(R), flush=True)
