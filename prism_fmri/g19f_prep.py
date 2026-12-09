# G-19f (CPU): 가이던스 목표를 fMRI로 — ① 고정 ViT 몸통(피험자 1, 1,024) → 점유 규칙 Uni3D 임베딩(gt_emb_train.npz) 릿지 OOF
#  ② 대조 = 예측(Semantic, P-10) category의 train 평균 임베딩(그 물체 자신 뺌)
#  릿지: train 1,300 물체 단위 5겹 out-of-fold, 표준화 · 알파는 fold 안(안쪽 5겹, 평균 cos 최대) — G-17 C와 같은 방식
#  품질: OOF cos, 같은 범주 안 양자택일(자기 GT와의 cos > 같은 범주 다른 물체 GT와의 cos 비율), 범주 안 순열 p(예측을 같은 범주 안에서 섞기)
#  출력 <out>/emb/<uid>_{pred,cmean}.npy, guide_pred.json · guide_cmean.json(guide_own.json 형식), prep_result.json
# 사용: python g19f_prep.py --g19 /home/oem/jhj/MinD-3D++/prism_g19/in --out /home/oem/jhj/MinD-3D++/prism_g19f
import os, json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--g19', required=True); p.add_argument('--out', required=True); p.add_argument('--perm', type=int, default=1000); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; I = a.g19; O = a.out; os.makedirs(f'{O}/emb', exist_ok=True); rng = np.random.default_rng(0)
Z = np.load(f'{I}/gt_emb_train.npz'); zn = [str(x).split('/')[-1] for x in Z['name']]; zi = {u: i for i, u in enumerate(zn)}
zc = {u: str(x).split('/')[0] for u, x in zip(zn, Z['name'])}; zok = Z['ok'].astype(bool) if 'ok' in Z else np.ones(len(zn), bool)
E = Z['emb'].astype(np.float64); E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
F = np.load(f'{W}/prism_g16/feat/sub-0001.npz'); fn = [str(x).split('/')[-1] for x in F['name_tr']]
keep = [i for i, u in enumerate(fn) if u in zi and zok[zi[u]]]
X = F['trunk_tr'].astype(np.float64)[keep]; nm = [fn[i] for i in keep]; Y = E[[zi[u] for u in nm]]; cat = np.array([zc[u] for u in nm])
ALPH = np.logspace(-2, 5, 15)
def ridge_fit(Xt, Yt, al):
    m, s = Xt.mean(0), Xt.std(0) + 1e-6; Zt = (Xt - m) / s; ym = Yt.mean(0); K = Zt @ Zt.T / Zt.shape[1]
    w = np.linalg.solve(K + al * np.eye(len(Zt)), Yt - ym); return lambda Xn: ((Xn - m) / s) @ Zt.T / Zt.shape[1] @ w + ym
nrm = lambda P: P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-8)
def inner_alpha(Xt, Yt):
    f = np.arange(len(Yt)) % 5; rng.shuffle(f); best, ba = -1e9, ALPH[0]
    for al in ALPH:
        pr = np.zeros_like(Yt)
        for k in range(5): pr[f == k] = ridge_fit(Xt[f != k], Yt[f != k], al)(Xt[f == k])
        sc = float(np.mean(np.sum(nrm(pr) * Yt, 1)))
        if sc > best: best, ba = sc, al
    return ba
fold = np.arange(len(Y)) % 5; rng.shuffle(fold); oof = np.zeros_like(Y); alphas = []
for k in range(5):
    tr, te = fold != k, fold == k; al = inner_alpha(X[tr], Y[tr]); alphas.append(float(al)); oof[te] = ridge_fit(X[tr], Y[tr], al)(X[te]); print('fold', k, 'alpha', al, flush=True)
oof = nrm(oof); S = oof @ Y.T   # [예측 i, GT j] cos
def afc(Sm):
    acc = []
    for c in np.unique(cat):
        ii = np.where(cat == c)[0]
        for i in ii:
            oth = ii[ii != i]; acc.append(np.mean(Sm[i, i] > Sm[i, oth]))
    return float(np.mean(acc))
obs = afc(S); null = []
for _ in range(a.perm):
    perm = np.arange(len(Y))
    for c in np.unique(cat): m = np.where(cat == c)[0]; perm[m] = rng.permutation(m)
    null.append(afc(oof[perm] @ Y.T))
pv = (np.sum(np.array(null) >= obs) + 1) / (a.perm + 1)
# 목표 ① · ② (train 검증 104)
L = [l.strip() for l in open(f'{I}/train104_uid.txt') if l.strip()]; idx = {u: i for i, u in enumerate(nm)}
comp = np.load(f'{W}/prism_g17/infer_train/sub-0001_keep/components.npz', allow_pickle=True); cls = [str(c) for c in comp['classes']]
PRED = {str(n).split('/')[-1]: cls[int(cp)] for n, cp in zip(comp['name'], comp['cls_pred'])}
gp, gc, cm_self = {}, {}, []
for u in L:
    pe = oof[idx[u]]; np.save(f'{O}/emb/{u}_pred.npy', pe.astype(np.float32)); gp[u] = f'{O}/emb/{u}_pred.npy'
    pool = [i for i, v in enumerate(zn) if zc[v] == PRED[u] and zok[i] and v != u]; ce = E[pool].mean(0); ce = ce / np.linalg.norm(ce)
    np.save(f'{O}/emb/{u}_cmean.npy', ce.astype(np.float32)); gc[u] = f'{O}/emb/{u}_cmean.npy'
    cm_self.append((float(pe @ E[zi[u]]), float(ce @ E[zi[u]])))
json.dump(gp, open(f'{O}/guide_pred.json', 'w'), indent=0); json.dump(gc, open(f'{O}/guide_cmean.json', 'w'), indent=0)
cs = np.array(cm_self)
R = {'n_train': len(Y), 'alphas': alphas, 'oof_cos_mean': float(np.mean(np.diag(S))), 'within_cat_2afc': obs, 'perm_p': float(pv), 'null_mean': float(np.mean(null)),
     'train104_cos_to_gt_pred': float(cs[:, 0].mean()), 'train104_cos_to_gt_cmean': float(cs[:, 1].mean()), 'train104_pred_closer': int((cs[:, 0] > cs[:, 1]).sum()),
     'train104_predcat_acc': float(np.mean([PRED[u] == zc[u] for u in L]))}
json.dump(R, open(f'{O}/prep_result.json', 'w'), indent=1); print(json.dumps(R, indent=1)); print('G19F_PREP_DONE')
