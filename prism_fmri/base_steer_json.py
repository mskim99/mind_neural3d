# Base 조향 json: 세밀함 쌍(f1_steer_json.py가 만든 steer.json 그대로, 밝기 성분 뺌 ortho_to 1) + 밝기 쌍 "a dark-colored {c}" → "a light-colored {c}" β 0.6 (모든 물체 같음)
# 사용: python base_steer_json.py <steer.json(세밀함)> <prompt_text.json("a {예측 범주}")> <출력 json> [β=0.6]
import sys, json, re
S = json.load(open(sys.argv[1], encoding='utf-8')); P = json.load(open(sys.argv[2], encoding='utf-8')); beta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6; O = {}
for u, st in S.items():
    c = re.sub(r'^(a|an)\s+', '', P[u].strip())   # "an airplane" → "airplane"
    f = dict(st); f['ortho_to'] = 1
    O[u] = {'branches': [f, {'plus': f'a light-colored {c}', 'minus': f'a dark-colored {c}', 'alpha': beta}]}
json.dump(O, open(sys.argv[3], 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
print('BASE_STEER', len(O), '물체 · β', beta)
