# MS-2 ② (12-13 총괄 인계, 사용자 확인 11:49): Guidance 모델(G-20k) 피험자 1에서 범주 ĉ만 MS-2 ① 합친 점수 1위로 — 바뀐 물체만 후보 다시 고르기
#  G-20k g20k_pick.py와 같은 정의: 목표 = train 1,300 중 같은 category 원시 Uni3D 평균 → 정규화, 후보 = G-20k가 만든 1단계 후보 seed 42 · 0 · 1 · 2(가이던스 없음)
#  바뀐 것은 목표 category 하나(Semantic 예측 → 합친 점수 1위, prism_ms2g/in/changes.json). test GT는 고르기에 안 씀
# 사용 (MinD-3D++ venv, GPU): python ms2b_pick.py <Uni3D> <gt_emb_train.npz> <changes.json> <G-20k 후보 접두(…/seed)> <G-20k pick.json> <out 폴더>
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g18_uni3d import load_encoder, occ_points, embed, load_occ
U3, GE, CH, SP, PK, O = sys.argv[1:7]; SEEDS = [42, 0, 1, 2]; os.makedirs(f'{O}/emb', exist_ok=True)
WD = {'an airplane': '02691156', 'a bench': '02828884', 'a cabinet': '02933112', 'a car': '02958343', 'a chair': '03001627', 'a monitor': '03211117', 'a lamp': '03636649',
      'a loudspeaker': '03691459', 'a rifle': '04090263', 'a sofa': '04256520', 'a table': '04379243', 'a telephone': '04401088', 'a boat': '04530566'}   # ms2g_prep.py NM의 역
g = np.load(GE, allow_pickle=True); E, ok = g['emb'], g['ok']; cat = np.array([str(n).split('/')[0] for n in g['name']])
M = {k: (lambda m: m / np.linalg.norm(m))(E[(cat == k) & ok].mean(0)) for k in WD.values()}
ch = json.load(open(CH))['changes']; old = json.load(open(PK))
assert all(old['pred_cat'][u] == WD[v[0]] for u, v in ch.items()), 'G-20k 예측 범주와 ① Semantic 범주 불일치'
U = sorted(ch); G, P, pick, cos = {}, {}, {}, {}
enc = load_encoder(U3)
for u in U:
    k = WD[ch[u][1]]; P[u] = k; np.save(f'{O}/emb/{u}_cmean.npy', M[k].astype(np.float32)); G[u] = f'{O}/emb/{u}_cmean.npy'
    occs = [load_occ(f'{SP}{s}/{u}/occ.npy') for s in SEEDS]; e = embed(enc, [occ_points(o, seed=0) if o.any() else None for o in occs])
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9); cs = e @ M[k]; pick[u] = SEEDS[int(np.argmax(cs))]; cos[u] = [round(float(x), 4) for x in cs]
    # 확인: 옛 범주로 같은 계산을 하면 G-20k pick과 같아야 함
    co = e @ M[old['pred_cat'][u]]; assert SEEDS[int(np.argmax(co))] == old['pick'][u], ('G-20k 고르기 재현 안 됨', u)
json.dump(G, open(f'{O}/guide_cmean.json', 'w'), indent=0)
for s in SEEDS:
    L = [u for u in U if pick[u] == s]
    if L: open(f'{O}/pick_seed{s}.txt', 'w').write('\n'.join(L) + '\n')
S = {'n': len(U), 'seed_count': {str(s): sum(pick[u] == s for u in U) for s in SEEDS}, 'same_seed_as_g20k': sum(pick[u] == old['pick'][u] for u in U)}
json.dump({'summary': S, 'pick': pick, 'cos': cos, 'new_cat': P, 'old_pick': {u: old['pick'][u] for u in U}}, open(f'{O}/pick.json', 'w'), indent=0)
print('MS2B_PICK', json.dumps(S), flush=True)
