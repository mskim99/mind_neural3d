# G-20k (12-09 총괄 인계, 사용자 16:14): test 104 — 후보 K = 4(1단계만) 중 예측 category의 train 평균 점유 규칙 Uni3D와 cos 최대 seed 고르기. test GT는 고르기에 안 씀(기록용 IoU만)
#  목표 = g19c_prep.py와 같은 정의(train 1,300 중 같은 category 원시 평균 → 정규화)
# 사용 (MinD-3D++ venv, GPU): python g20k_pick.py <Uni3D> <gt_emb_train.npz> <components test npz> <후보 접두(…/seed)> <shape_targets> <out 폴더>
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g18_uni3d import load_encoder, occ_points, embed, gt_occ, load_occ
U3, GE, COMP, SP, TG, O = sys.argv[1:7]; SEEDS = [42, 0, 1, 2]; os.makedirs(f'{O}/emb', exist_ok=True)
g = np.load(GE, allow_pickle=True); E, ok = g['emb'], g['ok']; cat = np.array([str(n).split('/')[0] for n in g['name']])
c = np.load(COMP, allow_pickle=True); cls = [str(x) for x in c['classes']]; M, G, P, GC = {}, {}, {}, {}
for k in set(cls):
    m = E[(cat == k) & ok].mean(0); M[k] = m / np.linalg.norm(m)
U = [str(n).split('/')[-1] for n in c['name']]
for n, cp in zip(c['name'], c['cls_pred']):
    u = str(n).split('/')[-1]; k = cls[int(cp)]; np.save(f'{O}/emb/{u}_cmean.npy', M[k].astype(np.float32)); G[u] = f'{O}/emb/{u}_cmean.npy'; P[u] = k; GC[u] = str(n).split('/')[0]
json.dump(G, open(f'{O}/guide_cmean.json', 'w'), indent=0)
enc = load_encoder(U3); pick, cos, iou = {}, {}, {}
for u in U:
    occs = [load_occ(f'{SP}{s}/{u}/occ.npy') for s in SEEDS]; e = embed(enc, [occ_points(o, seed=0) if o.any() else None for o in occs])
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9); cs = e @ M[P[u]]; pick[u] = SEEDS[int(np.argmax(cs))]; cos[u] = [round(float(x), 4) for x in cs]
    t = gt_occ(TG, u); iou[u] = [round(float((t & o).sum() / max((t | o).sum(), 1)), 4) for o in occs]
for s in SEEDS:
    L = [u for u in U if pick[u] == s]
    if L: open(f'{O}/pick_seed{s}.txt', 'w').write('\n'.join(L) + '\n')
ok_ = [P[u] == GC[u] for u in U]; pi = np.array([iou[u][SEEDS.index(pick[u])] for u in U]); b = np.array([iou[u][0] for u in U])
S = {'n': len(U), 'seed_count': {str(s): sum(pick[u] == s for u in U) for s in SEEDS}, 'left42': round(float(np.mean([pick[u] != 42 for u in U])), 3), 'pred_cat_acc': round(float(np.mean(ok_)), 3),
     'iou_seed42': round(float(b.mean()), 4), 'iou_pick_noguide': round(float(pi.mean()), 4), 'iou_random': round(float(np.mean([np.mean(iou[u]) for u in U])), 4)}
json.dump({'summary': S, 'pick': pick, 'cos': cos, 'iou_cand': iou, 'pred_cat': P, 'gt_cat': GC}, open(f'{O}/pick.json', 'w'), indent=0); print('G20K_PICK', json.dumps(S), flush=True)
