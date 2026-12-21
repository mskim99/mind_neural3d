# A28 (12-21 20:38 사용자: Appearance 머리 입력 = ViT 다음 토큰): 새 머리 출력 → Appearance 모듈 입력 a 파일 + 무늬 양 확인
# 사용: python a28_app.py <W> <train components.npz> <eval components.npz> <eval 목록 annotations txt> <a 키 기준 json 또는 ''> <out a.json> <out check.json>
#  표준화 = A27 ①과 같음: 피험자 1 train 머리 출력 평균 · sd → 평가 입력 전체로 평균 0 · sd 1 (AP · APAC도 같은 식, 평가 입력 = 새 피험자 목록 전체)
#  확인: 자극 무늬 양(prism_a9/app_target_global.npz app)과 범주 안 상관 s1 · s2, 방향 맞힘(범주 평균 뺀 값의 부호 일치 비율). 피질 판독 값이 있으면(키 기준 json) 같이
import sys, json, numpy as np
W, ctr, cev, lst, keyref, oa, oc = sys.argv[1:8]
Z = np.load(f'{W}/prism_a9/app_target_global.npz')
APP = {str(k).split('/')[-1]: Z['app'][i].astype(np.float64) for i, k in enumerate(Z['keys']) if Z['ok'][i]}
CAT = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(lst) if l.strip()}
tr = np.load(ctr); ev = np.load(cev)
HM = tr['app'].astype(np.float64).mean(0); HS = tr['app'].astype(np.float64).std(0)
names = [str(n).split('/')[-1] for n in ev['name']]; raw = ev['app'].astype(np.float64)
t = (raw - HM) / HS; a = (t - t.mean(0)) / t.std(0)
def find(u, D):
    if u in D: return u
    m = [k for k in D if k.startswith(u) or u.startswith(k)]; return m[0] if len(m) == 1 else None
C = np.array([CAT[find(u, CAT)] for u in names])
T = np.array([APP[find(u, APP)] if find(u, APP) else [np.nan, np.nan] for u in names]); ok = ~np.isnan(T[:, 0])
def cen(x, C):
    x = x.copy()
    for q in set(C): m = C == q; x[m] -= x[m].mean()
    return x
def rw(x, y, C): return float(np.corrcoef(cen(x, C), cen(y, C))[0, 1])
def sg(x, y, C): x, y = cen(x, C), cen(y, C); m = (x != 0) & (y != 0); return float((np.sign(x[m]) == np.sign(y[m])).mean())
out = {'n': len(names), 'n_ok': int(ok.sum()), 'n_train': int(len(tr['app'])), 'head_train_mean': HM.tolist(), 'head_train_sd': HS.tolist(),
       'eval_raw_mean': raw.mean(0).tolist(), 'eval_raw_sd': raw.std(0).tolist()}
R = json.load(open(keyref)) if keyref else None
ctx = np.array([R[find(u, R)] for u in names]) if R else None
for j, s in enumerate(['s1', 's2']):
    out[f'r_head_stim_{s}'] = rw(a[ok, j], T[ok, j], C[ok]); out[f'sign_head_stim_{s}'] = sg(a[ok, j], T[ok, j], C[ok])
    if R is not None:
        out[f'r_cortex_stim_{s}'] = rw(ctx[ok, j], T[ok, j], C[ok]); out[f'sign_cortex_stim_{s}'] = sg(ctx[ok, j], T[ok, j], C[ok]); out[f'r_head_cortex_{s}'] = rw(a[:, j], ctx[:, j], C)
json.dump(out, open(oc, 'w'), indent=1)
keyf = (lambda u: find(u, R)) if R else (lambda u: u)        # 모듈 입력 키 = 피질 파일 키와 같게 (A27과 같음)
json.dump({keyf(u): [float(v[0]), float(v[1])] for u, v in zip(names, a)}, open(oa, 'w'))
print('A28_APP ' + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k.startswith(('r_', 'sign_', 'n'))}))
