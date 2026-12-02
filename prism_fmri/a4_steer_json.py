# -*- coding: utf-8 -*-
# A-4 (12-02 총괄 인계 · 사용자 확인 11:23): 최종 모델(S-3 토큰 + G-2 형상 미세조정 A)에서 문장 쌍 22 확인 — 조향 세트 json (trellis_tools gen --steer_runs)
#  세기 α = Pro6000 S-3 steer.json(f1_steer_json, fMRI로 읽은 값 · k 0.5) 그대로, 문장만 바꿈. 바탕 문장 = prompt_text.json("a {예측 범주}")
#  태그: base(α 0 = 조향 없음) · p1(steer.json 그대로) · p22 · x22m8(쌍 22의 많음 × 쌍 8의 매끈함)
#  11:49 추가(사용자): avg6 = 밝기 작은 6쌍(7 · 8 · 10 · 11 · 16 · 22) 평균 · avg13 = A-3 통과 13쌍 평균 — A-3와 같게 갈래마다 같은 α · scale 1/M
# 사용: python a4_steer_json.py --steer steer.json --base prompt_text.json --cond p22 --tag s1_p22 --out <json>
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a3_steer_json import PAIRS
p = argparse.ArgumentParser(); p.add_argument('--steer', required=True); p.add_argument('--base', required=True)
p.add_argument('--cond', choices=['base', 'p1', 'p22', 'x22m8', 'avg6', 'avg13', 'm2', 'm4', 'm4p', 'm6'], required=True); p.add_argument('--tag', required=True); p.add_argument('--out', required=True)
a = p.parse_args()
ST = json.load(open(a.steer, encoding='utf-8')); BASE = json.load(open(a.base, encoding='utf-8'))
assert set(ST) == set(BASE), (len(ST), len(BASE))
TXT = {'p1': (PAIRS[1][0], PAIRS[1][1]), 'p22': (PAIRS[22][0], PAIRS[22][1]), 'x22m8': (PAIRS[22][0], PAIRS[8][1])}
AVG = {'avg6': [7, 8, 10, 11, 16, 22], 'avg13': [1, 5, 6, 7, 8, 9, 10, 11, 16, 20, 22, 27, 30],
       'm2': [10, 22], 'm4': [7, 10, 16, 22], 'm4p': [1, 16, 20, 22], 'm6': [7, 8, 10, 11, 16, 22]}   # 11:54 사용자: 어떤 쌍 · 몇 쌍 (m6 = avg6과 같은 쌍)
R = {}
for u, s in ST.items():
    assert s['plus'] == f'{BASE[u]} {PAIRS[1][0]}' and s['minus'] == f'{BASE[u]} {PAIRS[1][1]}', (u, s)   # steer.json = 쌍 1 문장인지 확인
    if a.cond in AVG:
        ks = AVG[a.cond]; R[u] = {'branches': [{'plus': f'{BASE[u]} {PAIRS[k][0]}', 'minus': f'{BASE[u]} {PAIRS[k][1]}', 'alpha': s['alpha'], 'scale': 1.0 / len(ks)} for k in ks], 'z': s.get('z')}
    elif a.cond == 'base': R[u] = {'plus': BASE[u], 'minus': BASE[u], 'alpha': 0}
    else: pl, mi = TXT[a.cond]; R[u] = {'plus': f'{BASE[u]} {pl}', 'minus': f'{BASE[u]} {mi}', 'alpha': s['alpha'], 'z': s.get('z')}
json.dump({a.tag: R}, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('A4_JSON', a.tag, len(R), flush=True)
