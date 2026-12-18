# -*- coding: utf-8 -*-
# A14 S3 0단계 (총괄 인계 12-18, 사용자 14:59): val 123에서 s_A 4 · 8 고르기 — test를 보기 전에 고정
#  s_A마다 시드 42 · 43 · 44 평균 생성 s로 3명 합친 Δr s₁ (진짜 − 섞기, a14_s2a_ana.py와 같은 계산) · 전경 비율(진짜 세트 평균) 대 Base(film 끔, s1/eval/base_s42 · 43 · 44)
#  규칙: Δr s₁이 큰 쪽, 단 전경 비율이 Base보다 0.03 넘게 떨어지면 그 값은 뺌
# 사용: python a14_s3_sA.py --E <s2a/eval> --oracle <s1/eval> --out <json>
import os, json, argparse, numpy as np, importlib.util, sys
p = argparse.ArgumentParser(); p.add_argument('--E', required=True); p.add_argument('--oracle', required=True); p.add_argument('--out', required=True); a = p.parse_args()
SUBS = ('1', '6', '8'); SEEDS = ('42', '43', '44')
sys.argv = ['x', '--E', a.E, '--oracle', a.oracle, '--out', '/dev/null']
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'a14_s2a_ana.py'), encoding='utf-8').read().split('OUT = {}')[0]; ns = {}; exec(src, ns)   # load · smean · delta · pair_units 그대로
def cover(names):
    v = [np.mean([o['cover'] for o in json.load(open(f'{d}/eval.json'))['obj'].values()]) for d in names if os.path.exists(f'{d}/eval.json')]; return float(np.mean(v)) if v else None, len(v)
R = {}; bc = cover([f'{a.oracle}/base_s{s}' for s in SEEDS]); R['base_cover'] = bc
for sA, pre in (('4', ''), ('8', 'sA8_')):
    Ms = []
    for sn in SUBS:
        X = ns['smean'](f'{pre}cx{sn}_true', a.E); Y = ns['smean'](f'{pre}cx{sn}_shuf', a.E)
        assert X and Y and X[1] == 3 and Y[1] == 3, f's_A {sA} 피험자 {sn} 시드 3개 아님'
        Ms.append((X[0], Y[0]))
    D = ns['delta'](ns['pair_units'](Ms)); cv = cover([f'{a.E}/{pre}cx{sn}_true_s{s}' for sn in SUBS for s in SEEDS])
    R[sA] = {'dr_s1': D['s1'], 'dr_s2': D['s2'], 'r_true_s1': D['r_true_s1'], 'cover': cv, 'cover_drop': bc[0] - cv[0], 'ok': bc[0] - cv[0] <= 0.03}
    print(f'[s_A {sA}] Δr s1 {D["s1"][0]:+.3f} [{D["s1"][1]:+.3f}, {D["s1"][2]:+.3f}] · s2 {D["s2"][0]:+.3f} · r 진짜 s1 {D["r_true_s1"]:.3f} · 전경 {cv[0]:.3f} (Base {bc[0]:.3f}, 떨어짐 {bc[0] - cv[0]:+.3f}) · 세트 {cv[1]}', flush=True)
ok = [s for s in ('4', '8') if R[s]['ok']]; R['pick'] = max(ok, key=lambda s: R[s]['dr_s1'][0]) if ok else None
print('A14_S3_SA_PICK', R['pick'], flush=True); json.dump(R, open(a.out, 'w'), indent=1, default=float)
