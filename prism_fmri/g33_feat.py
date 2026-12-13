# G-33 (12-13 총괄 인계, 사용자 확인 16:00): g28_feat.py와 같은 계산(P-10 체크포인트, 전부 얼림 · eval)으로 조건 토큰만 뽑음 (Mixed Features는 안 씀 — 디스크)
#  out['cond_tokens'] [1374, 1024] fp16 → <train_out>/tokens/<uid>.npy (core_train 1,300), <test_out>/tokens/<uid>.npy (core_test 104)
#  물체마다 fMRI 한 번(npy_data/<syn>/<uid>.npy, 프레임 2 ~ 7), 묶음 8 — g28_feat.py · infer_prism.py와 같음
# 사용: python g33_feat.py <ckpt> <data_root> <repo> <sub> <train_out> <test_out>
import os, sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
CK, DR, REPO, SUB, OTR, OTE = sys.argv[1:7]
ck = torch.load(CK, map_location='cpu', weights_only=False); SUBS = ck['subs']; FR = list(range(2, 8)); si = SUBS.index(SUB)
model = build_from_ckpt(ck, REPO).cuda().eval()
assert not model.drop.training, 'dropout이 켜져 있음'
for sp, O in (('train', OTR), ('test', OTE)):
    ids = [l.strip() for l in open(f'{DR}/annotations/core_{sp}_list.txt') if l.strip()]
    os.makedirs(f'{O}/tokens', exist_ok=True); n = 0
    for i in range(0, len(ids), 8):
        ks = ids[i:i + 8]
        x = torch.from_numpy(np.stack([np.load(f'{DR}/{SUB}/npy_data/{k}.npy').astype(np.float32)[FR] for k in ks])).cuda()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, torch.tensor(FR).expand(len(ks), -1).cuda(), torch.full((len(ks),), si, dtype=torch.long, device='cuda'))
        for j, k in enumerate(ks):
            np.save(f'{O}/tokens/{k.split("/")[1]}.npy', out['cond_tokens'][j].float().half().cpu().numpy()); n += 1
    print(f'G33_FEAT {SUB} {sp} {n}개 | tokens {tuple(out["cond_tokens"].shape[1:])} → {O}/tokens', flush=True)
print('G33_FEAT_DONE', flush=True)
