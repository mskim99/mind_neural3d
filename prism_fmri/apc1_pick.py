# APC-1 (12-11 총괄 인계, 사용자 확인 12:48): 새 피험자(AP 9번 · APAC 11번)에 현재 모델(G-20cs 규칙) 적용
#  split: P-10 Semantic cls_score 1등 − 2등 ≥ 0.028(피험자 1 train 검증으로 정한 값 그대로) → on.txt(확신) · off.txt, 확신별 범주 정확도(학습 범주 안 물체만)
#  pick : g20k_pick.py(4090 825e0e1)와 같은 고르기 — 후보 K 4(seed 42 · 0 · 1 · 2, 1단계만) 중 예측 category의 train 평균 Uni3D와 cos 최대 seed
#         → seed_map.json(이름 → seed, trellis_tools --seed_map) · guide_cmean.json(--ss_g3d) · pick.json. test GT는 고르기에 안 씀(GT 복셀이 있으면 기록용 IoU만)
# 사용 (MinD-3D++ venv): python apc1_pick.py split <components.npz> <out>
#                        python apc1_pick.py pick <Uni3D> <gt_emb_train.npz> <components.npz> <후보 접두(…/seed)> <shape_targets> <out>
import sys, os, json, numpy as np
T = 0.028; SEEDS = [42, 0, 1, 2]
if sys.argv[1] == 'split':
    COMP, O = sys.argv[2:4]; os.makedirs(O, exist_ok=True)
    c = np.load(COMP, allow_pickle=True); sc = c['cls_score'].astype(np.float64); s2 = np.sort(sc, 1); m = s2[:, -1] - s2[:, -2]
    cls = [str(x) for x in c['classes']]; nm = [str(x).split('/')[-1] for x in c['name']]; gc = np.array([str(x).split('/')[0] for x in c['name']])
    pc = np.array([cls[int(p)] for p in c['cls_pred']]); inc = np.isin(gc, cls); acc = pc == gc; on = m >= T
    open(f'{O}/on.txt', 'w').write('\n'.join(u for u, v in zip(nm, on) if v) + '\n'); open(f'{O}/off.txt', 'w').write('\n'.join(u for u, v in zip(nm, on) if not v) + '\n')
    f = lambda k: (int(k.sum()), round(float(acc[k].mean()), 3) if k.sum() else None)
    S = {'t': T, 'n': len(nm), 'on': int(on.sum()), 'off': int((~on).sum()), 'in_cat': int(inc.sum()),
         'acc_in_all': f(inc), 'acc_in_on': f(inc & on), 'acc_in_off': f(inc & ~on), 'margin_median': round(float(np.median(m)), 4),
         'margin': {u: round(float(v), 4) for u, v in zip(nm, m)}}
    json.dump(S, open(f'{O}/split.json', 'w'), indent=0); print('APC1_SPLIT', json.dumps({k: v for k, v in S.items() if k != 'margin'}), flush=True); sys.exit(0)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g18_uni3d import load_encoder, occ_points, embed, gt_occ, load_occ
U3, GE, COMP, SP, TG, O = sys.argv[2:8]; os.makedirs(f'{O}/emb', exist_ok=True)
ON = [l.strip() for l in open(f'{O}/on.txt') if l.strip()]
g = np.load(GE, allow_pickle=True); E, ok = g['emb'], g['ok']; cat = np.array([str(n).split('/')[0] for n in g['name']])
c = np.load(COMP, allow_pickle=True); cls = [str(x) for x in c['classes']]; M, G, P, GC = {}, {}, {}, {}
for k in set(cls):
    mm = E[(cat == k) & ok].mean(0); M[k] = mm / np.linalg.norm(mm)
for n, cp in zip(c['name'], c['cls_pred']):
    u = str(n).split('/')[-1]
    if u not in ON: continue
    k = cls[int(cp)]; np.save(f'{O}/emb/{u}_cmean.npy', M[k].astype(np.float32)); G[u] = f'{O}/emb/{u}_cmean.npy'; P[u] = k; GC[u] = str(n).split('/')[0]
json.dump(G, open(f'{O}/guide_cmean.json', 'w'), indent=0)
enc = load_encoder(U3); pick, cos, iou = {}, {}, {}
for u in ON:
    occs = [load_occ(f'{SP}{s}/{u}/occ.npy') for s in SEEDS]; e = embed(enc, [occ_points(o, seed=0) if o.any() else None for o in occs])
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9); cs = e @ M[P[u]]; pick[u] = SEEDS[int(np.argmax(cs))]; cos[u] = [round(float(x), 4) for x in cs]
    try: t = gt_occ(TG, u); iou[u] = [round(float((t & o).sum() / max((t | o).sum(), 1)), 4) for o in occs]
    except Exception: iou[u] = None
json.dump(pick, open(f'{O}/seed_map.json', 'w'), indent=0)
ok_ = [P[u] == GC[u] for u in ON]; hv = [u for u in ON if iou[u] is not None]
S = {'n': len(ON), 'seed_count': {str(s): sum(pick[u] == s for u in ON) for s in SEEDS}, 'left42': round(float(np.mean([pick[u] != 42 for u in ON])), 3), 'pred_cat_acc_on': round(float(np.mean(ok_)), 3),
     'gt_vox': len(hv)}
if hv:
    S.update(iou_seed42=round(float(np.mean([iou[u][0] for u in hv])), 4), iou_pick_noguide=round(float(np.mean([iou[u][SEEDS.index(pick[u])] for u in hv])), 4), iou_random=round(float(np.mean([np.mean(iou[u]) for u in hv])), 4))
json.dump({'summary': S, 'pick': pick, 'cos': cos, 'iou_cand': iou, 'pred_cat': P, 'gt_cat': GC}, open(f'{O}/pick.json', 'w'), indent=0); print('APC1_PICK', json.dumps(S), flush=True)
