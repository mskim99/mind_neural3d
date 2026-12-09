# G-20 0단계 (12-09 총괄 인계, 사용자 확인 14:14): 기존 G-18 후보(train 검증 104, seed 42 · 0 ~ 6)에서 학습 없이 고르기 — 기존 P-10 조건부 개발 결과
#  ⓐ seed 42 ⓑ 무작위 기댓값(K개 IoU 평균) ⓒ 범주 평균 임베딩 cos 최대(G-18 ⓒ, GT category train 평균) ⓒ′ 예측 category 평균(G-19f cmean) cos 최대
#  ⓓ fMRI 예측 임베딩(G-19f 릿지 OOF, 고정 몸통 → 점유 규칙 Uni3D) cos 최대 ⓔ 같은 예측 category 다른 물체의 fMRI 예측(uid 순 순환)으로 ⓕ IoU 오라클(진단) ⓖ 범주 평균 가이던스 s 0.02(G-19f, 같은 104 · seed 42)
#  후보 임베딩 = 점유 규칙 Uni3D(G-18과 같음)를 다시 뽑아 저장. 짝차 = UID 재표집 95 %. K = 4(seed 42 · 0 · 1 · 2) · 8
# 사용 (MinD-3D++ venv, GPU): python g20_stage0.py <G-18 폴더> <G-19f 복사 폴더> <components.npz(P-10 train 검증)> <Uni3D> <out 폴더>
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g18_uni3d import load_encoder, occ_points, embed, load_occ
G18, G19F, COMP, U3, O = sys.argv[1:6]; os.makedirs(O, exist_ok=True); SEEDS = [42, 0, 1, 2, 3, 4, 5, 6]
R18 = json.load(open(f'{G18}/g18.json'))['per']; U = list(R18); S19 = json.load(open(f'{G19F}/score_raw.json'))['per']
cf = f'{O}/cand_emb.npz'
if os.path.exists(cf): E = np.load(cf)['emb']
else:
    enc = load_encoder(U3); E = np.zeros((len(U), len(SEEDS), 1024), np.float32)
    for i, u in enumerate(U): E[i] = embed(enc, [occ_points(load_occ(f'{G18}/seed{s}/{u}/occ.npy'), seed=0) for s in SEEDS])
    np.savez(cf, uid=np.array(U), seeds=np.array(SEEDS), emb=E)
E = E / (np.linalg.norm(E, axis=2, keepdims=True) + 1e-9)
nz = lambda v: v / (np.linalg.norm(v) + 1e-9)
P = np.stack([nz(np.load(f'{G19F}/emb/{u}_pred.npy').ravel()) for u in U]); CM = np.stack([nz(np.load(f'{G19F}/emb/{u}_cmean.npy').ravel()) for u in U])
c = np.load(COMP, allow_pickle=True); cl = [str(x) for x in c['classes']]; pc = {str(n).split('/')[-1]: cl[int(p)] for n, p in zip(c['name'], c['cls_pred'])}
gcat = [R18[u]['cat'] for u in U]; pcat = [pc[u] for u in U]
swap = {}
for cc in set(pcat):   # 같은 예측 category 안 uid 순 순환(미리 고정)
    g = sorted(i for i in range(len(U)) if pcat[i] == cc)
    for j, i in enumerate(g): swap[i] = g[(j + 1) % len(g)] if len(g) > 1 else None
IOU = np.array([[R18[u]['cand'][k]['iou'] for k in range(8)] for u in U]); ROT = np.array([[R18[u]['cand'][k]['rot'] for k in range(8)] for u in U]); CD = np.array([[R18[u]['cand'][k]['cd'] for k in range(8)] for u in U])
rng = np.random.default_rng(0); OUT = {}
def ci(d):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]; return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
gv = np.array([S19['cmean002'][u]['iou'] for u in U]); gb = np.array([S19['base'][u]['iou'] for u in U])
for K in (4, 8):
    e = E[:, :K]; sel = {}
    sel['a_seed42'] = np.zeros(len(U), int)
    sel['c_catmean_gt'] = np.array([int(np.argmax(R18[u]['cos_cat'][:K])) for u in U])
    sel['c2_catmean_pred'] = np.array([int(np.argmax(e[i] @ CM[i])) for i in range(len(U))])
    sel['d_fmri'] = np.array([int(np.argmax(e[i] @ P[i])) for i in range(len(U))])
    sel['e_swap'] = np.array([int(np.argmax(e[i] @ P[swap[i]])) if swap[i] is not None else 0 for i in range(len(U))])
    sel['f_oracle'] = IOU[:, :K].argmax(1)
    r = {'K': K}; ii = np.arange(len(U))
    for k, s in sel.items(): r[k] = {'iou': round(float(IOU[ii, s].mean()), 4), 'rot': round(float(ROT[ii, s].mean()), 4), 'cd': round(float(np.nanmean(CD[ii, s])), 3), 'pick_not42': round(float((s != 0).mean()), 3)}
    r['b_random'] = {'iou': round(float(IOU[:, :K].mean()), 4), 'rot': round(float(ROT[:, :K].mean()), 4), 'cd': round(float(np.nanmean(CD[:, :K])), 3)}
    r['g_catguide_s002'] = {'iou': round(float(gv.mean()), 4), 'base_5090': round(float(gb.mean()), 4)}
    r['headroom_f_minus_b'] = round(float(IOU[ii, sel['f_oracle']].mean() - IOU[:, :K].mean()), 4)
    dsel = IOU[ii, sel['d_fmri']]
    for k, ref in (('d_minus_g', gv), ('d_minus_b', IOU[:, :K].mean(1)), ('d_minus_e', IOU[ii, sel['e_swap']]), ('d_minus_a', IOU[:, 0]), ('d_minus_c', IOU[ii, sel['c_catmean_gt']])):
        dd = dsel - ref; r[k] = {'mean': round(float(dd.mean()), 4), 'ci95': ci(dd)}
    ok = np.array([gcat[i] == pcat[i] for i in range(len(U))]); r['cat_correct_n'] = int(ok.sum())
    r['d_minus_b_catok'] = {'mean': round(float((dsel - IOU[:, :K].mean(1))[ok].mean()), 4)}
    OUT[f'K{K}'] = r; OUT[f'K{K}_sel'] = {k: v.tolist() for k, v in sel.items()}
    print(f'K={K}', json.dumps({k: v for k, v in r.items()}, ensure_ascii=False), flush=True)
OUT['uid'] = U; json.dump(OUT, open(f'{O}/stage0.json', 'w'), indent=0); print('G20_STAGE0_DONE', flush=True)
