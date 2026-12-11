# G-28 ⓪ (12-12 총괄 인계, 사용자 확인 01:44): 지금 모델(P-10 체크포인트, 전부 얼림 · eval · dropout 끔)로 피험자 한 명의 조건 뽑기
#  ㉮ Mixed Features = prism.py forward의 mixed = drop(shared(x)) [6, 257, 1024] (eval이라 drop = 그대로) → <out>/<split>/mixed/<uid>.npy fp16
#  ㉯ 조건 토큰 = out['cond_tokens'] [1374, 1024] (infer_prism.py --perceptive keep과 같은 계산) → <out>/<split>/tokens/<uid>.npy fp16
#  물체마다 fMRI 한 번(npy_data/<syn>/<uid>.npy, 프레임 2 ~ 7) → 물체마다 한 샘플 (train · test 같은 방식, 합치기 없음)
# 사용: python g28_feat.py <ckpt> <data_root> <repo> <out> <sub> [<split>...]
import os, sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
CK, DR, REPO, O, SUB = sys.argv[1:6]; SPL = sys.argv[6:] or ['train', 'test']
ck = torch.load(CK, map_location='cpu', weights_only=False); SUBS = ck['subs']; FR = list(range(2, 8)); si = SUBS.index(SUB)
model = build_from_ckpt(ck, REPO).cuda().eval()
CAP = {}
class Cap(torch.nn.Module):   # shared 출력(= mixed, eval에서 drop은 항등)을 잡아 둠
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x): y = s.m(x); CAP['mixed'] = y; return y
model.shared = Cap(model.shared)
assert not model.drop.training, 'dropout이 켜져 있음'
for sp in SPL:
    ids = [l.strip() for l in open(f'{DR}/annotations/core_{sp}_list.txt') if l.strip()]
    for k in ('mixed', 'tokens'): os.makedirs(f'{O}/{sp}/{k}', exist_ok=True)
    n = 0
    for i in range(0, len(ids), 8):   # infer_prism.py와 같은 묶음 8
        ks = ids[i:i + 8]
        x = torch.from_numpy(np.stack([np.load(f'{DR}/{SUB}/npy_data/{k}.npy').astype(np.float32)[FR] for k in ks])).cuda()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, torch.tensor(FR).expand(len(ks), -1).cuda(), torch.full((len(ks),), si, dtype=torch.long, device='cuda'))
        mx = CAP['mixed']; assert mx.shape[1:] == (6, 257, 1024), mx.shape
        for j, k in enumerate(ks):
            u = k.split('/')[1]
            np.save(f'{O}/{sp}/mixed/{u}.npy', mx[j].float().half().cpu().numpy()); np.save(f'{O}/{sp}/tokens/{u}.npy', out['cond_tokens'][j].float().half().cpu().numpy()); n += 1
    print(f'G28_FEAT {SUB} {sp} {n}개 | mixed {tuple(mx.shape[1:])} 노름 평균 {float(mx.float().norm(dim=-1).mean()):.3f} | tokens {tuple(out["cond_tokens"].shape[1:])}', flush=True)
print('G28_FEAT_DONE', flush=True)
