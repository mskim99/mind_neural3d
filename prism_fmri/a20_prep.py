# A-20 (12-08 총괄 인계, 사용자 확인 16:48): 밝기 문장 쌍 후보별 --steer_runs json. 갈래 0 = 쌍 1 세밀함(P-10 α, ortho_to 1), 갈래 1 = 밝기 쌍(어두운 → 밝은, α = β)
# 사용: python a20_prep.py <P-10 in 폴더> <이름 목록> <출력 json> 태그=쌍번호:β ...   (쌍 번호는 아래 PAIRS)
import sys, json
PAIRS = {'p1': ('a {c} in dim light', 'a {c} in bright light'), 'p2': ('a dark {c}', 'a bright, vivid {c}'), 'p3': ('a dull, dark {c}', 'a vivid, brightly colored {c}'),
         'p4': ('a dark-colored {c}', 'a light-colored {c}')}   # p4 = A-18 쌍(기준)
I, NF, O = sys.argv[1:4]; PT = json.load(open(f'{I}/prompt_text.json')); ST = json.load(open(f'{I}/steer.json')); names = [l.strip() for l in open(NF) if l.strip()]; R = {}
for spec in sys.argv[4:]:
    tag, rest = spec.split('='); pk, b = rest.split(':'); dm, br = PAIRS[pk]; R[tag] = {}
    for u in names:
        c = PT[u].split(' ', 1)[1]; s = ST[u]
        R[tag][u] = {'branches': [{'plus': s['plus'], 'minus': s['minus'], 'alpha': s['alpha'], 'z': s['z'], 'ortho_to': 1}, {'plus': br.format(c=c), 'minus': dm.format(c=c), 'alpha': float(b)}]}
json.dump(R, open(O, 'w'), indent=0); print('A20_PREP', {k: len(v) for k, v in R.items()}, file=sys.stderr)
