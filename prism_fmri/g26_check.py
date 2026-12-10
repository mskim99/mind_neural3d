# G-26 ⓪ (12-10 총괄 인계, 사용자 확인 22:01): 피험자 1 test 104마다 train 물체 1개 찾기 — 생성 없음
#  ㉮ Perceptive 기준 물체(P-10 Match to Bank 매칭 점수 r 1위, p6_arrays) / ㉯ 예측 조건 토큰 평균 vs train 정답 토큰(프레임 0 DINOv2) 평균 cos 1위
#  (참고 ㉰ G-14 Semantic 출력 cos 1위 retrieval.json)
#  (a) 고른 물체 범주 = test GT 범주 비율, (b) 고른 물체 GT 64³ vs test GT 64³ IoU (위 축 90° 4방향 최대, g14_iou.py 축)
#  비교: Semantic 1순위 정확도 / GT 범주 train 무작위(평균 = 그 범주 전체 평균) / GT 범주 안 최고 / 고른 물체와 같은 범주 무작위(범주만 맞힌 경우의 기댓값)
# 사용: python g26_check.py <출력 json>   (test GT는 평가에만 씀)
import os, sys, json, numpy as np
W = os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++'); D = W + '/data'; V = D + '/shape_targets/voxels'; K = D + '/shape_targets/dino'
P = W + '/prism_p10'; I = P + '/infer_test/sub-0001_keep'
TR = [k for k in (l.strip() for l in open(D + '/fMRI-Shape/annotations/core_train_list.txt')) if k and os.path.exists(f'{K}/{k.split("/")[1]}.npy')]
TE = [l.strip() for l in open(D + '/fMRI-Shape/annotations/core_test_list.txt') if l.strip()]
A = np.load(P + '/diag_p10/p6_arrays.npz'); assert len(TR) == A['r_test'].shape[2]
si = list(A['subs']).index('sub-0001'); pw = A['r_test'][si]   # [104, 1300] Perceptive 매칭 점수 r (P-6 A3와 같은 값, test 순서 = core_test_list; 'p'는 가중치가 아님)
cat = lambda k: k.split('/')[0]; uid = lambda k: k.split('/')[1]
trc = np.array([cat(k) for k in TR]); tru = [uid(k) for k in TR]
c = np.load(I + '/components.npz', allow_pickle=True); cls = [str(x) for x in c['classes']]
spred = {uid(str(n)): cls[int(p)] for n, p in zip(c['name'], c['cls_pred'])}
# ㉯ 평균 풀링 토큰 cos
def mp(f): x = np.load(f).astype(np.float32).mean(0); return x / np.linalg.norm(x)
G = np.stack([mp(f'{K}/{u}.npy') for u in tru]); Q = np.stack([mp(f'{I}/tokens/{uid(k)}.npy') for k in TE]); ctok = Q @ G.T
# ㉰ G-14
R14 = json.load(open(W + '/prism_g14/in/retrieval.json'))
# 구조
def ld(u):
    f = f'{V}/{u}.npy'
    if not os.path.exists(f): return None
    return np.flip(np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool).transpose(0, 2, 1), axis=1)
VC = {}
def vox(u):
    if u not in VC: VC[u] = ld(u)
    return VC[u]
def iou_rot(g, o):
    return max(float((g & r).sum() / max((g | r).sum(), 1)) for r in (np.rot90(o, k, axes=(0, 1)) for k in range(4)))
CI = {}   # (test u, train u) → IoU 캐시
def ci(u, v):
    if (u, v) not in CI:
        o = vox(v); CI[(u, v)] = None if o is None else iou_rot(vox(u), o)
    return CI[(u, v)]
def cat_stats(u, cname):   # 그 범주 train 물체 전체 IoU (평균 · 최고)
    xs = [ci(u, tru[j]) for j in np.where(trc == cname)[0]]; xs = [x for x in xs if x is not None]
    return float(np.mean(xs)), float(np.max(xs))
KEYS = {'㉮ Perceptive 기준 물체': lambda i, u: tru[int(pw[i].argmax())], '㉯ 조건 토큰 cos 1위': lambda i, u: tru[int(ctok[i].argmax())],
        '(참고) G-14 Semantic cos 1위': lambda i, u: R14[u]['ret']}
out = {'per': {}, 'sum': {}}; rows = {k: [] for k in KEYS}; base = []
for i, k in enumerate(TE):
    gc, u = cat(k), uid(k); rm, mx = cat_stats(u, gc)
    base.append({'sem_ok': spred[u] == gc, 'rand': rm, 'best': mx}); out['per'][u] = {'gt_cat': gc, 'sem_pred': spred[u], 'rand': round(rm, 4), 'best': round(mx, 4)}
    for kn, f in KEYS.items():
        v = f(i, u); vc = trc[tru.index(v)]; x = ci(u, v); mrand = cat_stats(u, vc)[0]
        rows[kn].append({'ok': vc == gc, 'iou': x, 'mrand': mrand}); out['per'][u][kn] = {'pick': v, 'pick_cat': vc, 'iou': None if x is None else round(x, 4), 'match_cat_rand': round(mrand, 4)}
    if i % 20 == 0: print(f'{i}/104', flush=True)
sem = np.mean([b['sem_ok'] for b in base]); rnd = np.mean([b['rand'] for b in base]); best = np.mean([b['best'] for b in base])
print(f'Semantic 1순위 정확도 {sem:.3f} · GT 범주 무작위 IoU {rnd:.4f} · GT 범주 안 최고 {best:.4f}')
for kn, r in rows.items():
    ok = np.mean([x['ok'] for x in r]); io = np.mean([x['iou'] for x in r if x['iou'] is not None]); mr = np.mean([x['mrand'] for x in r])
    io_ok = np.mean([x['iou'] for x in r if x['ok'] and x['iou'] is not None]); rnd_ok = np.mean([b['rand'] for b, x in zip(base, r) if x['ok']])
    nn = sum(x['iou'] is None for x in r)
    pa = ok >= sem - 0.05; pb = io >= rnd + 0.03
    out['sum'][kn] = dict(cat_acc=ok, iou=io, match_cat_rand=mr, iou_on_cat_ok=io_ok, rand_on_cat_ok=rnd_ok, n_novox=nn, pass_cat=bool(pa), pass_iou=bool(pb))
    print(f'{kn}: 범주 일치 {ok:.3f} ({"통과" if pa else "미달"}) · IoU {io:.4f} vs 무작위+0.03 {rnd + 0.03:.4f} ({"통과" if pb else "미달"}) · 고른 범주 무작위 {mr:.4f} · 범주 맞은 물체만 IoU {io_ok:.4f} vs 무작위 {rnd_ok:.4f} · 구조 없음 {nn}')
out['sum']['base'] = dict(sem_acc=sem, rand=rnd, best=best)
json.dump(out, open(sys.argv[1], 'w'), ensure_ascii=False, indent=0, default=float)
