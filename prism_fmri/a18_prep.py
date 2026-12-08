# A-18 (12-08 총괄 인계, 사용자 확인 11:40): P-10 생성 입력(prompt_text · steer)에서 밝기 조향 세트 json (--steer_runs 형식)
#  갈래 0 = 쌍 1 세밀함(α 그대로, ortho_to 1 = 밝기 방향 성분을 뺌), 갈래 1 = 밝기 "a light-colored {범주}" − "a dark-colored {범주}" (α = β)
# 사용: python a18_prep.py <P-10 in 폴더> <출력 json> 태그=β[:이름 목록 파일] ...
import sys, json
I, O = sys.argv[1], sys.argv[2]; PT = json.load(open(f'{I}/prompt_text.json')); ST = json.load(open(f'{I}/steer.json')); R = {}
for spec in sys.argv[3:]:
    tag, rest = spec.split('='); b, _, nf = rest.partition(':'); b = float(b)
    names = [l.strip() for l in open(nf) if l.strip()] if nf else list(ST)
    R[tag] = {}
    for u in names:
        cat = PT[u].split(' ', 1)[1]; s = ST[u]
        R[tag][u] = {'branches': [{'plus': s['plus'], 'minus': s['minus'], 'alpha': s['alpha'], 'z': s['z'], 'ortho_to': 1},
                                  {'plus': f'a light-colored {cat}', 'minus': f'a dark-colored {cat}', 'alpha': b}]}
    print(tag, 'β', b, len(R[tag]))
json.dump(R, open(O, 'w'), indent=0)
