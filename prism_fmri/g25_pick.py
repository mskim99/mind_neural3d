# G-25 (12-10 총괄 인계, 사용자 확인 22:05): 1순위 범주 평균 대신 Semantic 상위 3개 범주 평균을 확률로 섞은 목표로 후보 고르기 · 당기기
#  w_k = softmax(cos_k / T) (상위 3개, cos = P-10 cls_score), T = 다른 피험자 test에서 평균 w_1 = 그들의 1순위 범주 정확도가 되게 (자기 test 안 씀)
#  범주 평균 ê_k = g20k_pick.py와 같은 정의(train 같은 범주 원시 평균 → 정규화). 목표 = 정규화한 Σ w_k ê_k
#  후보 고르기 점수 = Σ w_k cos(g(후보), ê_k) (= 정규화 전 목표와의 내적이라 목표 cos와 같은 순서). 후보 = G-20k 1단계 후보(seed 42 · 0 · 1 · 2) 그대로
#  test GT는 기록(IoU · 적중)에만
# 사용 (MinD-3D++ venv, GPU): python g25_pick.py <Uni3D> <gt_emb_train.npz> <자기 components> <후보 접두(…/seed)> <shape_targets> <out> <다른 피험자 components ...>
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g18_uni3d import load_encoder, occ_points, embed, gt_occ, load_occ
U3, GE, COMP, SP, TG, O = sys.argv[1:7]; OTH = sys.argv[7:]; SEEDS = [42, 0, 1, 2]; os.makedirs(f'{O}/emb', exist_ok=True)
def top3(cp):
    c = np.load(cp, allow_pickle=True); sc = c['cls_score'].astype(np.float64); o = np.argsort(-sc, 1)[:, :3]
    return c, o, np.take_along_axis(sc, o, 1)
def w_of(z, T): e = np.exp((z - z[:, :1]) / T); return e / e.sum(1, keepdims=True)
# T 맞추기 (다른 피험자만)
Z = np.concatenate([top3(p)[2] for p in OTH]); acc = float(np.mean(np.concatenate([(lambda c: c['cls_pred'] == c['cls'])(np.load(p, allow_pickle=True)) for p in OTH])))
lo, hi = -8.0, 2.0
for _ in range(100):
    m = (lo + hi) / 2; p1 = w_of(Z, 10 ** m)[:, 0].mean()
    lo, hi = (m, hi) if p1 > acc else (lo, m)
T = 10 ** ((lo + hi) / 2); print(f'G25_T T {T:.5f} · 다른 피험자 {len(OTH)}명 1순위 정확도 {acc:.3f} · 맞춘 평균 w1 {w_of(Z, T)[:, 0].mean():.3f}', flush=True)
g = np.load(GE, allow_pickle=True); E, ok = g['emb'], g['ok']; cat = np.array([str(n).split('/')[0] for n in g['name']])
c, o3, z3 = top3(COMP); cls = [str(x) for x in c['classes']]; W3 = w_of(z3, T)
M = {}
for k in cls:
    m = E[(cat == k) & ok].mean(0); M[k] = m / np.linalg.norm(m)
U = [str(n).split('/')[-1] for n in c['name']]; GC = {u: str(n).split('/')[0] for u, n in zip(U, c['name'])}
G, TGT, INFO = {}, {}, {}
for i, u in enumerate(U):
    ks = [cls[j] for j in o3[i]]; t = sum(w * M[k] for w, k in zip(W3[i], ks)); t = t / np.linalg.norm(t); TGT[u] = (ks, W3[i])
    np.save(f'{O}/emb/{u}_g25.npy', t.astype(np.float32)); G[u] = f'{O}/emb/{u}_g25.npy'
    INFO[u] = {'top3': ks, 'w': [round(float(x), 4) for x in W3[i]], 'gt_in_top3': GC[u] in ks, 'gt_top1': GC[u] == ks[0]}
json.dump(G, open(f'{O}/guide_g25.json', 'w'), indent=0)
enc = load_encoder(U3); pick, sco, iou = {}, {}, {}
for u in U:
    occs = [load_occ(f'{SP}{s}/{u}/occ.npy') for s in SEEDS]; e = embed(enc, [occ_points(x, seed=0) if x.any() else None for x in occs])
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9); ks, w = TGT[u]; cs = sum(wk * (e @ M[k]) for wk, k in zip(w, ks))
    pick[u] = SEEDS[int(np.argmax(cs))]; sco[u] = [round(float(x), 4) for x in cs]
    tg = gt_occ(TG, u); iou[u] = [round(float((tg & x).sum() / max((tg | x).sum(), 1)), 4) for x in occs]
json.dump({u: pick[u] for u in U}, open(f'{O}/seed_map.json', 'w'), indent=0)
pi = np.array([iou[u][SEEDS.index(pick[u])] for u in U])
S = {'n': len(U), 'T': T, 'others_acc': acc, 'w1_mean': round(float(W3[:, 0].mean()), 4), 'top1_acc': round(float(np.mean([v['gt_top1'] for v in INFO.values()])), 3),
     'top3_hit': round(float(np.mean([v['gt_in_top3'] for v in INFO.values()])), 3), 'seed_count': {str(s): sum(pick[u] == s for u in U) for s in SEEDS},
     'left42': round(float(np.mean([pick[u] != 42 for u in U])), 3), 'iou_seed42': round(float(np.mean([iou[u][0] for u in U])), 4), 'iou_pick_noguide': round(float(pi.mean()), 4)}
json.dump({'summary': S, 'pick': pick, 'score': sco, 'iou_cand': iou, 'info': INFO}, open(f'{O}/pick.json', 'w'), indent=0, ensure_ascii=False); print('G25_PICK', json.dumps(S), flush=True)
