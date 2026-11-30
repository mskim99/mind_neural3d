# -*- coding: utf-8 -*-
# 11-30 V-18b: 이미지 쌍 조향표 (fMRI 안 씀, 정답 PC1으로 세기) — trellis_tools.py gen --steer_runs 입력 {태그: {uid: {"branches": [...]}}}
#  범주 = 기존 Ours 기준 문장의 (예측) 범주 → 그 범주 학습 물체 프레임 쌍 (data/v18b/pairs.json, test 물체 없음)
#   ⑤ s5: 같은 프레임 sharp 대 blur · ⑥ s6: 정답 PC1 상위 K 물체 프레임 대 하위 K (raw)
#  probe : 파일럿 물체 앞 2개 × {t_p (문장 pc1_cur +1), s5_p, s6_p} — ‖d_img‖ / ‖d_text‖ 재기 (STEER_NORM_LOG)
#  scale : 노름 기록 → 조건마다 r = 평균 ‖d_img‖ / 평균 ‖d_text‖, 인계 규칙대로 r ≥ 10 또는 ≤ 0.1이면 배율 1/r, 아니면 1 → scales.json
#  check : 파일럿 물체 8개(V-18 파일럿과 같은 물체 · seed) × {s5, s6} × α ±1 (배율 적용) — 문장 pc1_cur ±1은 V-18 파일럿 것을 씀
#  main  : test 104 × c5 · c6, α = 0.5 × clip(정답 PC1, ±2) (① 과 같은 α) × 배율
# 사용: python -I v18b_steer.py --mode probe|scale|check|main --targets data/v18/targets.json --cands data/v18/cands.json --pairs data/v18b/pairs.json
#        --base_prompt …/prompt_text.json --test_list …/core_test_list.txt --frames $TGT/frames --out runs.json [--norm_log …] [--scales scales.json] [--sets c5,c6]
import json, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('mode', 'targets', 'cands', 'pairs', 'base_prompt', 'test_list', 'frames', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--norm_log', default=''); p.add_argument('--scales', default=''); p.add_argument('--sets', default='c5,c6'); p.add_argument('--k', type=float, default=0.5)
a = p.parse_args()
T = json.load(open(a.targets))['targets']; CA = json.load(open(a.cands, encoding='utf-8')); PA = json.load(open(a.pairs))
BASE = json.load(open(a.base_prompt, encoding='utf-8'))
SYN = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor', '03636649': 'lamp', '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone', '04530566': 'boat'}
ISY = {v: k for k, v in SYN.items()}
TE = [l.strip() for l in open(a.test_list) if l.strip()]; U = [k.split('/')[-1] for k in TE]; CAT = {k.split('/')[-1]: k.split('/')[0] for k in TE}
psyn = lambda u: ISY[BASE[u].split(' ', 1)[1]]          # 기준 문장의 범주 (① 과 같은 예측 범주)
F = lambda x: f'{a.frames}/{x}.png'
def img_br(kind, u, al, sc):
    s = psyn(u)
    if kind == 's5': P, M = [[F(x), 'sharp'] for x in PA['s5'][s]], [[F(x), 'blur'] for x in PA['s5'][s]]
    else: P, M = [[F(x), 'raw'] for x in PA['s6'][s]['plus']], [[F(x), 'raw'] for x in PA['s6'][s]['minus']]
    return {'img_plus': P, 'img_minus': M, 'alpha': round(float(al), 4), 'scale': float(sc)}
def txt_br(u, al): return {'plus': CA['pc1_cur']['plus'].format(an=BASE[u]), 'minus': CA['pc1_cur']['minus'].format(an=BASE[u]), 'alpha': round(float(al), 4)}
def pilot():   # v18_steer.py pilot과 같은 고르기
    ok = [u for u in U if BASE[u].split(' ', 1)[1] == SYN[CAT[u]]]; seen, P = set(), []
    for u in ok:
        if CAT[u] not in seen: seen.add(CAT[u]); P.append(u)
    return P[:8]
SC = json.load(open(a.scales)) if a.scales else {'s5': 1.0, 's6': 1.0}
R = {}
if a.mode == 'probe':
    P = pilot()[:2]; R = {'t_p': {u: {'branches': [txt_br(u, 1.0)]} for u in P}, 's5_p': {u: {'branches': [img_br('s5', u, 1.0, 1.0)]} for u in P}, 's6_p': {u: {'branches': [img_br('s6', u, 1.0, 1.0)]} for u in P}}
elif a.mode == 'scale':
    L = [json.loads(l) for l in open(a.norm_log) if l.strip()]; m = {t: np.mean([x['d'] for x in L if x['tag'] == t]) for t in ('t_p', 's5_p', 's6_p')}
    out = {'norm_text': round(float(m['t_p']), 2)}
    for c in ('s5', 's6'):
        r = m[f'{c}_p'] / m['t_p']; out[f'r_{c}'] = round(float(r), 4); out[c] = round(float(1 / r), 4) if (r >= 10 or r <= 0.1) else 1.0
    print('V18B_SCALE', out, flush=True); json.dump(out, open(a.out, 'w'), indent=1); raise SystemExit
elif a.mode == 'check':
    for c in ('s5', 's6'):
        for sg, al in (('p', 1.0), ('m', -1.0)): R[f'{c}_{sg}'] = {u: {'branches': [img_br(c, u, al, SC[c])]} for u in pilot()}
else:
    clip = lambda z: a.k * float(np.clip(z, -2, 2))
    for s in a.sets.split(','):
        c = {'c5': 's5', 'c6': 's6'}[s]; R[s] = {u: {'branches': [img_br(c, u, clip(T[u]['pc1']), SC[c])]} for u in U}
        print(f"V18B_STEER {s}: 배율 {SC[c]} · 평균 |α| {np.mean([abs(clip(T[u]['pc1'])) for u in U]):.3f}", flush=True)
json.dump(R, open(a.out, 'w'), indent=1); print('saved', a.out, {t: len(v) for t, v in R.items()})
