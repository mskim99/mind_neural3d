# A-3 (12-01 사용자 확인 23:10 ~ 23:22): 디테일 문장 쌍 10개 → --steer_runs json {태그: {이름: 조향}}
#  문장 = "{an} " + 쌍 문구 ({an} = 2단계 기준 문장 "a {예측 범주}", 지금 구현과 같은 자리)
#  --mode sel : 태그 base(조향 없음) + p{k}_a{α} (쌍 k = 1 ~ 10, α ∈ --alphas) — --names 물체만 (V-8 작은 묶음 12개)
#  --mode z   : 태그 하나(--tag), 물체마다 α = 0.5 × clip(z, ±2), --pairs 쌍들의 속도 차 평균 = 갈래마다 alpha α · scale 1/M
#               --z json {이름: {"z": 값}} (정답 값 = prism_v8/steer/z_gt.json, fMRI로 읽은 값 = prism_f3/steer_s01.json)
# 사용: python a3_steer_json.py --mode sel --base prompt.json --names small_names.txt --out sel.json
#       python a3_steer_json.py --mode z --base prompt.json --z z_gt.json --pairs 1,3 --tag gt_avg --out gt_avg.json
import json, argparse, numpy as np
PAIRS = {1: ('with fine surface details and patterns', 'with a smooth plain surface'),
         2: ('with intricate carved details', 'with a smooth untextured surface'),
         3: ('with many small parts and fine textures', 'with a simple clean surface'),
         4: ('with dense fine-grained texture', 'with a flat uniform surface'),
         5: ('with rich ornamental detailing', 'with minimal detailing'),
         6: ('with detailed engravings and seams', 'with a seamless bare surface'),
         7: ('with complex fine-scale surface structure', 'with a simple featureless surface'),
         8: ('with many tiny ridges and grooves', 'with an even smooth finish'),
         9: ('with highly detailed textured surfaces', 'with plain untextured surfaces'),
         10: ('with elaborate fine decoration', 'with no decoration')}
p = argparse.ArgumentParser()
p.add_argument('--mode', choices=['sel', 'z'], required=True); p.add_argument('--base', required=True); p.add_argument('--names', default='')
p.add_argument('--alphas', default='-2,-1,1,2'); p.add_argument('--z', default=''); p.add_argument('--pairs', default='1'); p.add_argument('--tag', default='')
p.add_argument('--k', type=float, default=0.5); p.add_argument('--out', required=True)
a = p.parse_args()
BASE = json.load(open(a.base, encoding='utf-8'))
names = [l.strip() for l in open(a.names) if l.strip()] if a.names else list(BASE)
br = lambda u, k, al, s=1.0: {'plus': f'{BASE[u]} {PAIRS[k][0]}', 'minus': f'{BASE[u]} {PAIRS[k][1]}', 'alpha': al, 'scale': s}
R = {}
if a.mode == 'sel':
    R['base'] = {u: {'plus': BASE[u], 'minus': BASE[u], 'alpha': 0} for u in names}   # alpha 0 → 조향 없음 (set_steer가 건너뜀)
    for k in PAIRS:
        for al in [float(x) for x in a.alphas.split(',')]:
            R[f'p{k}_a{al:g}'.replace('-', 'm')] = {u: br(u, k, al) for u in names}
else:
    Z = json.load(open(a.z, encoding='utf-8')); ks = [int(x) for x in a.pairs.split(',')]; M = len(ks)
    R[a.tag] = {}
    for u in names:
        al = round(a.k * float(np.clip(Z[u]['z'], -2, 2)), 4)
        R[a.tag][u] = {'branches': [br(u, k, al, 1.0 / M) for k in ks], 'z': Z[u]['z']}
json.dump(R, open(a.out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print('A3_JSON', a.mode, '| 태그', len(R), '| 물체', len(names), '|', list(R)[:3], flush=True)
