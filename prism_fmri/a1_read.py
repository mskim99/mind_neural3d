# -*- coding: utf-8 -*-
# A-1 ㉯ (12-01, 사용자 확인 14:08): 부위(높이 칸)별 고주파 · 색이 fMRI에서 읽히는가 — 학습 없음(읽기만), 피험자별 커널 릿지, test 104
#  특징: F-3 모델(prism_full/ausvp_app_v384) Mixed Features V 구간 [384:768]의 fMRI 프레임 평균 [257, 384] (v14_read.py와 같은 추출)
#  정답: a1_targets.py(자극 영상 10프레임) — 칸이 비면(NaN) 그 물체 전체 값으로 채움
#   hf_whole : 물체 전체 12대역 → train PCA PC1 (범주 train 평균 뺀 뒤, 부호 = 12대역 합과 양), 범주 평균 뺌 (= 지금 Appearance 정답과 같은 식)
#   hf4 · hf8 : 칸마다 같은 PCA(같은 Vt · sdt)로 PC1, 칸 · 범주마다 train 평균 뺌  /  _within : 물체 안 칸 평균을 뺀 모양(부위만의 몫)
#   _sil : 칸 넓이(area4 · area8)의 선형 몫(train에서 맞춤)을 뺀 나머지 (V-9 실루엣 대조)
#   rgb_whole (원값 · 범주 평균 뺌) · rgb4 (원값 · 물체 안 모양) / 색 단어(기본 11색, Lab 최근접) 물체 전체 · 칸별 분류
#  릿지: 정답 묶음마다 λ 하나(train 5겹, 열 평균 상관 최대). 지표: 열 평균 test 상관 + 순열 p(행을 같이 섞음), 색 단어는 정확도 − 최빈 비율, 순열 p
#  출력 <out>/a1_<sub>.json
import os, sys, json, time, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'targets', 'sub', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--nperm', type=int, default=2000)
a = p.parse_args(); dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0); torch.manual_seed(0)
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval()
for q in model.parameters(): q.requires_grad_(False)
SPL = list(model.splits); assert SPL == [384, 384, 256]
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
cat = lambda k: k.split('/')[0]
Z = np.load(a.targets); KZ = {str(k): i for i, k in enumerate(Z['keys'])}
TR = [k for k in lst('train') if k in KZ]; TE = [k for k in lst('test') if k in KZ]; CL = sorted({cat(k) for k in TR})
it, ie = [KZ[k] for k in TR], [KZ[k] for k in TE]
# ---- 정답
def fillnan(part, whole):   # part [N, P, d], whole [N, d]
    x = part.astype(np.float64).copy(); m = np.isnan(x); x[m] = np.broadcast_to(whole[:, None], x.shape)[m]; return x
WT = Z['whole_tex'].astype(np.float64); WR = Z['whole_rgb'].astype(np.float64)
cm = lambda X, rows: {c: X[[r for r, k in zip(rows, TR) if cat(k) == c]].mean(0) for c in CL}
cmt = cm(WT, it); rt = WT[it] - np.stack([cmt[cat(k)] for k in TR]); sdt = rt.std(0); _, _, Vt = np.linalg.svd(rt / sdt, full_matrices=False)
v1 = Vt[0] * np.sign(Vt[0].sum())   # 부호: 12대역 합과 같은 방향
pc = lambda T: (T / sdt) @ v1
def ccen(X):   # 범주 train 평균 뺌 (열마다)
    m = {c: X[[KZ[k] for k in TR if cat(k) == c]].mean(0) for c in CL}; return X - np.stack([m[cat(k)] for k in Z['keys'].astype(str)])
T = {}
T['hf_whole'] = ccen(pc(WT)[:, None])
for P in (4, 8):
    tx = fillnan(Z[f'tex{P}'], WT); h = np.stack([pc(tx[:, b]) for b in range(P)], 1); T[f'hf{P}'] = ccen(h); T[f'hf{P}_within'] = h - h.mean(1, keepdims=True)
    AR = Z[f'area{P}'].astype(np.float64)
    for nm in (f'hf{P}', f'hf{P}_within'):   # 실루엣(칸 넓이) 선형 몫 뺌, train에서 맞춤
        Y = T[nm]; X1 = np.c_[AR, np.ones(len(AR))]; B = np.linalg.lstsq(X1[it], Y[it], rcond=None)[0]; T[nm + '_sil'] = Y - X1 @ B
T['rgb_whole'] = WR; T['rgb_whole_c'] = ccen(WR)
r4 = fillnan(Z['rgb4'], WR); T['rgb4'] = r4.reshape(len(r4), -1); T['rgb4_within'] = (r4 - r4.mean(1, keepdims=True)).reshape(len(r4), -1)
# 색 단어 (기본 11색, CIELAB 최근접)
CW = {'red': (200, 30, 30), 'orange': (240, 140, 30), 'yellow': (240, 220, 40), 'green': (50, 160, 60), 'blue': (40, 80, 200), 'purple': (130, 50, 160),
      'pink': (240, 150, 190), 'brown': (120, 75, 40), 'black': (20, 20, 20), 'gray': (128, 128, 128), 'white': (240, 240, 240)}
WN = list(CW)
def lab(rgb):   # sRGB [0, 1] → CIELAB (D65)
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
PL = lab(np.array(list(CW.values())) / 255.0)
word = lambda rgb: np.argmin(((lab(rgb)[..., None, :] - PL) ** 2).sum(-1), -1)
Wd_whole = word(WR); Wd4 = word(r4)   # [N] · [N, 4]
# ---- 특징 (v14_read.py와 같음)
raw = lambda keys: torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, a.sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys]))
si = SUBS.index(a.sub); CAP = {}
class _Stop(Exception): pass
def _hook(m, i, o): CAP['mixed'] = o; raise _Stop
hk = model.shared.register_forward_hook(_hook)
@torch.no_grad()
def feats(keys):
    mx = []
    for i in range(0, len(keys), 16):
        x = raw(keys[i:i + 16]).to(dev); sj = torch.full((len(x),), si, dtype=torch.long, device=dev); fi = torch.tensor(FRAMES, device=dev).expand(len(x), -1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            try: model(x, fi, sj)
            except _Stop: pass
        mx.append(CAP.pop('mixed').float().mean(1)[..., SPL[0]:SPL[0] + SPL[1]].half())
    return torch.cat(mx)
Xtr = feats(TR); Xte = feats(TE); hk.remove(); del model; torch.cuda.empty_cache()
print(f'{a.sub}: 특징 {tuple(Xtr.shape)} · train {len(TR)} · test {len(TE)} · {time.time() - t0:.0f}s', flush=True)
# ---- 릿지 (v14_read.py와 같은 커널 릿지)
f_tr = Xtr.float().flatten(1); mf = f_tr.mean(0, keepdim=True); f_tr = f_tr - mf; f_te = Xte.float().flatten(1) - mf
K_all = (f_tr @ f_tr.t()).double(); Kq_all = (f_te @ f_tr.t()).double(); del f_tr, f_te
fold = np.zeros(len(TR), int)
for c in CL:
    ii = np.array([i for i, k in enumerate(TR) if cat(k) == c]); fold[rng.permutation(ii)] = np.arange(len(ii)) % 5
def solve(rows, lam, Y, Kq):
    K = K_all[rows][:, rows]; y = torch.as_tensor(Y, dtype=torch.float64, device=dev)
    return (Kq @ torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(len(K), device=dev, dtype=torch.float64), y)).cpu().numpy()
def colr(P, Y):
    P = P - P.mean(0); Y = Y - Y.mean(0); return (P * Y).sum(0) / (np.sqrt((P ** 2).sum(0) * (Y ** 2).sum(0)) + 1e-12)
LAMS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
def fit(Ytr, score):
    mu, sd = Ytr.mean(0), Ytr.std(0) + 1e-12; Yn = (Ytr - mu) / sd; cv = {}
    for lam in LAMS:
        P = np.zeros_like(Yn)
        for f_ in range(5):
            tr_ = np.where(fold != f_)[0]; te_ = np.where(fold == f_)[0]; P[te_] = solve(tr_, lam, Yn[tr_], K_all[te_][:, tr_])
        cv[lam] = score(P, Yn)
    lam = max(cv, key=cv.get); return solve(np.arange(len(TR)), lam, Yn, Kq_all) * sd + mu, lam
PERM = np.stack([rng.permutation(len(TE)) for _ in range(a.nperm)])
R = {'sub': a.sub, 'n_train': len(TR), 'n_test': len(TE), 'reg': {}, 'cls': {}}
for nm, Y in T.items():
    Ytr, Yte = Y[it], Y[ie]; P, lam = fit(Ytr, lambda P, Y: float(np.nanmean(colr(P, Y))))
    r = float(np.nanmean(colr(P, Yte))); nul = np.array([np.nanmean(colr(P, Yte[pp])) for pp in PERM])
    R['reg'][nm] = {'r_mean': round(r, 4), 'p': round(float(((nul >= r).sum() + 1) / (a.nperm + 1)), 5), 'r_cols': [round(float(x), 3) for x in colr(P, Yte)], 'lam': lam}
    print(f'  {nm:18s} r {r:.3f} p {R["reg"][nm]["p"]:.4f} λ {lam}', flush=True)
def cls(name, Wtr, Wte):   # 원핫 릿지 → argmax
    oh = np.eye(len(WN))[Wtr]; P, lam = fit(oh, lambda P, Y: float((P.argmax(1) == Y.argmax(1)).mean()))
    pr = P.argmax(1); acc = float((pr == Wte).mean()); base = float(np.bincount(Wte, minlength=len(WN)).max() / len(Wte))
    nul = np.array([(pr == Wte[pp]).mean() for pp in PERM])
    R['cls'][name] = {'acc': round(acc, 4), 'majority': round(base, 4), 'acc_minus_majority': round(acc - base, 4), 'p': round(float(((nul >= acc).sum() + 1) / (a.nperm + 1)), 5), 'lam': lam}
    print(f'  {name:18s} 정확도 {acc:.3f} (최빈 {base:.3f}) p {R["cls"][name]["p"]:.4f}', flush=True)
cls('word_whole', Wd_whole[it], Wd_whole[ie])
# 칸별 색 단어: 칸 4개를 각각 같은 방식으로 (칸마다 따로 맞춤) → 평균 정확도
accs = []; bases = []; ps = []
for b in range(4):
    cls(f'word4_bin{b}', Wd4[it][:, b], Wd4[ie][:, b]); c = R['cls'][f'word4_bin{b}']; accs.append(c['acc']); bases.append(c['majority']); ps.append(c['p'])
R['cls']['word4_mean'] = {'acc': round(float(np.mean(accs)), 4), 'majority': round(float(np.mean(bases)), 4), 'acc_minus_majority': round(float(np.mean(accs) - np.mean(bases)), 4)}
R['words'] = WN; R['word_dist_test_whole'] = np.bincount(Wd_whole[ie], minlength=len(WN)).tolist()
json.dump(R, open(f'{a.out}/a1_{a.sub}.json', 'w'), indent=1, ensure_ascii=False); print('A1_READ_DONE', a.sub, f'{time.time() - t0:.0f}s', flush=True)
