# -*- coding: utf-8 -*-
# A43 검증 123개: 끔 · 진짜 a · ViT a × 세기 1 · 2 · 4 · 8 → 범주 안 r(생성 s ↔ 자극 s), 끔 대비 Δr(범주 층화 물체 bootstrap 95 %), 얼룩(자극보다 넘치는 색 경계 넓이, md에 고정한 식)
# 사용 (MinD-3D++ venv): python a43_val.py --val <mod/val> --frames <data/shape_targets/frames> --out <json>
import os, json, argparse, numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
def rd(p): return cv2.resize(cv2.imread(p).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
def bnd(im, ab, sg, th):
    m = cv2.erode((im.min(2) < 235).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if m.sum() < 300: return None
    lab = cv2.cvtColor(np.clip(im / 255, 0, 1), cv2.COLOR_BGR2LAB); w = m.astype(np.float32)
    lab = lab[..., 1:] if ab else lab * np.float32([60 / max(lab[..., 0][m].mean(), 15), 1, 1])
    B = cv2.GaussianBlur(w, (0, 0), sg) + 1e-4; g = np.stack([cv2.GaussianBlur(lab[..., c] * w, (0, 0), sg) / B for c in range(lab.shape[2])], -1); d = 2 * sg; e = 0
    for ax in (0, 1):
        p, q = np.roll(g, d, ax), np.roll(g, -d, ax); ok = np.roll(m, d, ax) & np.roll(m, -d, ax) & m; e = np.maximum(e, np.where(ok, np.sqrt(((p - q) ** 2).sum(-1)), 0))
    return float((e[m] > th).mean())
def P(paths):   # [주 식(Lab · 15), 보조 식(ab · 8)] 뷰 평균
    I = [rd(p) for p in paths]; o = []
    for ab, th in ((0, 15), (1, 8)): v = [x for x in (bnd(i, ab, 2, th) for i in I) if x is not None]; o.append(np.mean(v) if v else np.nan)
    return o
def job(x): cv2.setNumThreads(1); return P(x)
def rw(S, T, C):
    S, T = S.copy(), T.copy()
    for c in np.unique(C): m = C == c; S[m] -= S[m].mean(0); T[m] -= T[m].mean(0)
    return (S * T).sum(0) / np.sqrt((S ** 2).sum(0) * (T ** 2).sum(0))
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument('--' + k, required=True) for k in ('val', 'frames', 'out')]; a = p.parse_args()
    names = [n for n in ['off'] + [f'{t}_g{g}' for t in ('true', 'vit') for g in (1, 2, 4, 8)] if os.path.exists(f'{a.val}/{n}/eval.json')]
    E = {n: json.load(open(f'{a.val}/{n}/eval.json'))['obj'] for n in names}; U = [u for u in E['off'] if all(E[n][u]['s12'] is not None for n in names)]
    C = np.array([E['off'][u]['cat'] for u in U]); T = np.array([E['off'][u]['stim'] for u in U]); S = {n: np.array([E[n][u]['s12'] for u in U]) for n in names}
    with ProcessPoolExecutor(6) as ex:
        K = {n: np.array(list(ex.map(job, [[f'{a.val}/{n}/v/{u}_{k}.png' for k in range(6)] for u in U]))) for n in names}; K['stim'] = np.array(list(ex.map(job, [[f'{a.frames}/{u}/{k}.png' for k in range(6)] for u in U])))
    rng = np.random.default_rng(0); by = [np.where(C == c)[0] for c in np.unique(C)]; BI = [np.concatenate([rng.choice(b, len(b)) for b in by]) for _ in range(2000)]
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]; R = {'n': len(U)}
    ok = np.all([np.isfinite(k).all(1) for k in K.values()], 0); st = {n: np.maximum(K[n] - K['stim'], 0) for n in names}; R['n_stain'] = int(ok.sum())
    print('물체', len(U), '얼룩 잴 수 있는 것', ok.sum())
    for n in names:
        r = rw(S[n], T, C); o = {'r': r.tolist(), 'stain': np.mean(st[n][ok], 0).tolist(), 'cover': float(np.mean([E[n][u]['cover'] for u in U])), 'bright': float(np.mean([E[n][u]['bright'] for u in U])), 'sat': float(np.mean([E[n][u]['sat'] for u in U])), 'std': S[n].std(0).tolist()}
        if n != 'off':
            db = np.array([rw(S[n][b], T[b], C[b]) - rw(S['off'][b], T[b], C[b]) for b in BI]); o['dr'] = (r - rw(S['off'], T, C)).tolist(); o['dr_ci'] = [ci(db[:, 0]), ci(db[:, 1])]
            d = (st[n] - st['off'])[ok]; sb = d[rng.integers(0, len(d), (5000, len(d)))].mean(1); o['dstain'] = d.mean(0).tolist(); o['dstain_ci'] = [ci(sb[:, 0]), ci(sb[:, 1])]
            o['stain_ok'] = bool(o['dstain_ci'][0][0] <= 0 and o['dstain'][0] <= 0.012); o['s2_ok'] = bool(o['dr_ci'][1][0] > 0)
        R[n] = o; f = lambda v: f'{v:+.3f}'
        print(n, 'r', *[f(x) for x in o['r']], '| 얼룩', *[f'{x:.3f}' for x in o['stain']], f'| 덮음 {o["cover"]:.3f} 밝기 {o["bright"]:.0f} 채도 {o["sat"]:.3f}', *([] if n == 'off' else ['| Δr s1', f(o['dr'][0]), [round(x, 3) for x in o['dr_ci'][0]], 's2', f(o['dr'][1]), [round(x, 3) for x in o['dr_ci'][1]], '| Δ얼룩', f(o['dstain'][0]), [round(x, 3) for x in o['dstain_ci'][0]], '보조', f(o['dstain'][1]), [round(x, 3) for x in o['dstain_ci'][1]], '따라감', o['s2_ok'], '얼룩', o['stain_ok']]))
    json.dump(R, open(a.out, 'w'), indent=1); print('A43_VAL_ANA_DONE')
