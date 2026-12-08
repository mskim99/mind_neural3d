# G-16 진단 1 ⓐ ⓓ: test 조건 토큰 오차(1 − cos · MSE, DINOv2 프레임 0 목표) + 예측 category 정확도 (infer_prism 출력에서)
# 사용: python g16_tokerr.py <infer_test 폴더> <shape_targets/dino> <out json> sub-0001 sub-0006
import sys, json, numpy as np, torch
I, D, O = sys.argv[1:4]; R = {}
for s in sys.argv[4:]:
    c = np.load(f'{I}/{s}_keep/components.npz', allow_pickle=True); names = [str(n) for n in c['name']]; cl = [str(x) for x in c['classes']]
    cos, mse = [], []
    for n in names:
        u = n.split('/')[1]; p = torch.from_numpy(np.load(f'{I}/{s}_keep/tokens/{u}.npy')).float(); t = torch.from_numpy(np.load(f'{D}/{u}.npy')).float()
        cos.append(float((1 - torch.nn.functional.cosine_similarity(p, t, dim=-1)).mean())); mse.append(float(((p - t) ** 2).mean()))
    acc = float(np.mean([cl[int(pc)] == n.split('/')[0] for pc, n in zip(c['cls_pred'], names)]))
    R[s] = {'tok_1mcos': round(float(np.mean(cos)), 5), 'tok_mse': round(float(np.mean(mse)), 5), 'cat_acc': round(acc, 4)}; print(s, R[s], flush=True)
json.dump(R, open(O, 'w'), indent=1)
