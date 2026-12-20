# -*- coding: utf-8 -*-
# A19 분석 (12-20): a14_s3_ana.py 그대로 · 세트 = base · full · noA · noS · noP, 피험자 7명, 평가 R2 렌더(밝기 후처리 뒤)만 — 이름 대응은 --r2
# 원판 설명 — A14 S3 분석 (총괄 인계 12-18, 사용자 14:59): test 104, 피험자 1 · 6 · 8, 시드 42 · 43 · 44 — Base · A14 · A14 섞기
#  생성 s₁ · s₂ = 생성 때 찍은 Gaussian 6뷰(--snap, 자극 카메라 = P1 방향 90 · 30 · −30 · −90 · −150 · −210, 고도 30, 거리 1.5, FOV 56, 512²)에서 a14_tex.tex_np(v10 식) 뷰 평균(4뷰 이상) → a9 전체 표준화
#  (--r2 모드: 평가 R2 6뷰 렌더(밝기 후처리 뒤 GLB, 방향 보정 뒤)를 흰 배경에 합성해 같은 계산 — 후처리 전 · 후 같은지 확인용)
#  주 지표 = 범주(GT) 안 r(생성 s ↔ 자극 s), 물체(피험자별)마다 시드 평균 s. Δr = r(A) − r(B), 피험자별 · 3명 합침
#  95 % = 범주 층화 물체 ID bootstrap 5,000 (같은 물체의 피험자 · 시드는 함께), p = 물체 ID마다 A · B 이름표를 함께 바꾸는 순열 5,000 (한쪽, A > B), Holm = s₁ · s₂ 두 축
#  감시: 전경 비율(자극 프레임 마스크 대비, 6뷰 평균) · 전경 평균 밝기 · 채도(max − min)/255
# 사용: python a14_s3_ana.py --G <s3/gen> --app_npz … --frames … --test_list … --out <json> [--r2 '<세트>=<fair_eval out 이름>,…']
import os, json, glob, argparse, numpy as np, cv2, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from a14_tex import tex_np, R
p = argparse.ArgumentParser()
for k in ('G', 'app_npz', 'frames', 'test_list', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--subs', default='1,6,8'); p.add_argument('--seeds', default='42,43,44'); p.add_argument('--r2', default=''); p.add_argument('--fe', default='/home/oem/jhj/fair_eval/fair_eval')
a = p.parse_args(); SUBS = a.subs.split(','); SEEDS = a.seeds.split(',')
Z = np.load(a.app_npz); APP = {str(k).split('/')[-1]: Z['app'][i].astype(np.float64) for i, k in enumerate(Z['keys']) if Z['ok'][i]}
s12 = lambda t: (((t - Z['mt']) / Z['sdt']) @ Z['Vt'][:2].T - Z['mp']) / Z['sdp']
CAT = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.test_list) if l.strip()}
R2 = dict(x.split('=') for x in a.r2.split(',') if x)
def stim_mask(u, k):
    f = f'{a.frames}/{u}/{k}.png'
    if not os.path.exists(f): return None
    im = cv2.imread(f); m = (im.min(2) < 235).astype(np.uint8); return cv2.resize(m, (R, R), interpolation=cv2.INTER_NEAREST).astype(bool)
def obj_stats(paths, u, masks=True):
    T, CV, BR, SA = [], [], [], []
    for k, f in enumerate(paths):
        if not os.path.exists(f): continue
        im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if im.ndim == 3 and im.shape[2] == 4: al = im[..., 3:].astype(np.float32) / 255; im = (im[..., :3] * al + 255 * (1 - al)).round().astype(np.uint8)
        r_ = tex_np(np.ascontiguousarray(im))
        if r_ is not None: T.append(r_[0])
        fg = im.min(2) < 235; px = im[fg].astype(np.float32)
        if len(px): BR.append(float(px.mean())); SA.append(float(((px.max(1) - px.min(1)) / 255).mean()))
        if masks:
            M = stim_mask(u, k); fgr = cv2.resize(fg.astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool)
            if M is not None and M.sum(): CV.append(float((fgr & M).sum() / M.sum()))
    if len(T) < 4: return None
    return {'s': s12(np.mean(T, 0)), 'cover': float(np.mean(CV)) if CV else None, 'bright': float(np.mean(BR)) if BR else None, 'sat': float(np.mean(SA)) if SA else None}
CACHE = {}
def load_set(name):   # name = <세트>_s<k>_<seed> → {uid: stats}
    if name in CACHE: return CACHE[name]
    out = {}
    if name in R2:
        root = f'{a.fe}/out/{R2[name]}/render_R2'; L = os.listdir(root) if os.path.isdir(root) else []
        for u in CAT:
            c = [x for x in L if x.startswith(u[:30])]
            if c: st = obj_stats([f'{root}/{c[0]}/{k}.png' for k in range(6)], u, masks=False); out[u] = st
    else:
        d = f'{a.G}/{name}'
        if not os.path.isdir(d): CACHE[name] = None; return None
        for u in CAT:
            if os.path.isdir(f'{d}/{u}'): out[u] = obj_stats([f'{d}/{u}/{k}.png' for k in range(6)], u)
    out = {u: v for u, v in out.items() if v is not None}; CACHE[name] = out; return out
def seedmean(tag, sn, seeds):
    R = [load_set(f'{tag}_s{sn}_{sd}') for sd in seeds]; R = [r for r in R if r]
    if len(R) < len(seeds): return None
    U = set.intersection(*[set(r) for r in R]); return {u: np.mean([r[u]['s'] for r in R], 0) for u in U}
def rw(S, T, C):
    S, T = S.copy(), T.copy()
    for c in set(C): m = C == c; S[m] -= S[m].mean(); T[m] -= T[m].mean()
    return float(np.corrcoef(S, T)[0, 1])
rg = np.random.default_rng(0)
def compare(A, B, seeds):   # A, B 세트 이름(태그), 피험자 SUBS 합침
    rows = []
    for sn in SUBS:
        X, Y = seedmean(A, sn, seeds), seedmean(B, sn, seeds)
        if X is None or Y is None: continue
        for u in sorted(set(X) & set(Y)): rows.append((u, CAT[u], X[u], Y[u], APP[u]))
    if not rows: return None
    U = np.array([r[0] for r in rows]); C = np.array([r[1] for r in rows]); SX = np.array([r[2] for r in rows]); SY = np.array([r[3] for r in rows]); T = np.array([r[4] for r in rows])
    f = lambda idx, sx=SX, sy=SY: np.array([rw(sx[idx, j], T[idx, j], C[idx]) - rw(sy[idx, j], T[idx, j], C[idx]) for j in range(2)])
    allidx = np.arange(len(U)); d0 = f(allidx); ids = sorted(set(U)); byc = {}
    for u, c in zip(U, C): byc.setdefault(c, set()).add(u)
    pos = {u: np.where(U == u)[0] for u in ids}; bs = []
    for _ in range(5000): pick = np.concatenate([rg.choice(sorted(v), len(v)) for v in byc.values()]); bs.append(f(np.concatenate([pos[u] for u in pick])))
    bs = np.array(bs); pm = []
    for _ in range(5000):
        sw = {u: rg.random() < 0.5 for u in ids}; m = np.array([sw[u] for u in U])[:, None]
        pm.append(f(allidx, np.where(m, SY, SX), np.where(m, SX, SY)))
    pm = np.array(pm); pv = [(1 + (pm[:, j] >= d0[j]).sum()) / (1 + len(pm)) for j in range(2)]
    o = np.argsort(pv); ph = [0.0, 0.0]; run = 0
    for i, j in enumerate(o): run = max(run, min(1.0, pv[j] * (2 - i))); ph[j] = run
    return {f's{j + 1}': {'d': float(d0[j]), 'lo': float(np.percentile(bs[:, j], 2.5)), 'hi': float(np.percentile(bs[:, j], 97.5)), 'p': float(pv[j]), 'p_holm': float(ph[j])} for j in range(2)} | \
           {'r_A': [rw(SX[:, j], T[:, j], C) for j in range(2)], 'r_B': [rw(SY[:, j], T[:, j], C) for j in range(2)], 'n_units': len(U), 'n_obj': len(ids)}
OUT = {'seeds': SEEDS, 'subs': SUBS, 'cmp': {}, 'watch': {}}
SETS = ('base', 'full', 'noA', 'noS', 'noP')
for tag in SETS:   # 감시: 세트 · 피험자별 평균 (시드 전부)
    for sn in SUBS:
        V = [v for sd in SEEDS for v in (load_set(f'{tag}_s{sn}_{sd}') or {}).values()]
        if V: OUT['watch'][f'{tag}_s{sn}'] = {k: float(np.mean([v[k] for v in V if v[k] is not None])) if any(v[k] is not None for v in V) else None for k in ('cover', 'bright', 'sat')} | {'n': len(V)}
        if V: print(f'[감시] {tag:5s} s{sn} 전경 {OUT["watch"][f"{tag}_s{sn}"]["cover"]} 밝기 {OUT["watch"][f"{tag}_s{sn}"]["bright"]:.1f} 채도 {OUT["watch"][f"{tag}_s{sn}"]["sat"]:.3f} (물체 × 시드 {len(V)})', flush=True)
subs0 = SUBS
for A, B in (('full', 'base'), ('full', 'noA'), ('full', 'noS'), ('full', 'noP')):
    for grp in [[s] for s in subs0] + [subs0]:
        SUBS = grp; D = compare(A, B, SEEDS); SUBS = subs0
        if D is None: continue
        key = f'{A}-{B}|' + ('all' if len(grp) > 1 else f's{grp[0]}'); OUT['cmp'][key] = D
        print(f'[Δr] {key:16s} s1 {D["s1"]["d"]:+.3f} [{D["s1"]["lo"]:+.3f}, {D["s1"]["hi"]:+.3f}] p {D["s1"]["p"]:.4f} Holm {D["s1"]["p_holm"]:.4f} · s2 {D["s2"]["d"]:+.3f} [{D["s2"]["lo"]:+.3f}, {D["s2"]["hi"]:+.3f}] Holm {D["s2"]["p_holm"]:.4f} · r A {D["r_A"][0]:.3f}/{D["r_A"][1]:.3f} B {D["r_B"][0]:.3f}/{D["r_B"][1]:.3f} · 단위 {D["n_units"]}', flush=True)
json.dump(OUT, open(a.out, 'w'), indent=1, default=float); print('A19_ANA_DONE', flush=True)
