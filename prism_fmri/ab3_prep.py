# 12-10 AB-3 (총괄 인계 · 사용자 15:49): 갈래 끄기 생성 입력 — 기준(a18_s3_b06) prompt_text · runs_s3_b06_0.6을 받아
#  S: 바탕 문장 = "an object", 세밀함 쌍 · 밝기 쌍의 범주 자리 = "object" (α · β · ortho_to 그대로)
#  A: 세밀함 조향 α = 0 (세밀함 값은 Appearance 갈래 app 머리 예측), 밝기 쌍 β 0.6 그대로 (고정값, 갈래 출력 아님)
#  P: 그대로 (토큰만 FiLM 끔)
# 사용: python ab3_prep.py <prompt_text.json> <runs.json> <S|A|P> <출력 폴더>
import sys, json, os
PT, RU, M, O = sys.argv[1:5]; pt = json.load(open(PT)); ru = json.load(open(RU)); os.makedirs(O, exist_ok=True)
tag = list(ru)[0]; r = ru[tag]
for u in r:
    b0, b1 = r[u]['branches']; cat = pt[u].split(' ', 1)[1]
    assert b0['plus'].startswith(pt[u]) and b1['plus'] == f'a light-colored {cat}', u
    if M == 'S':
        b0['plus'] = 'an object' + b0['plus'][len(pt[u]):]; b0['minus'] = 'an object' + b0['minus'][len(pt[u]):]
        b1['plus'] = 'a light-colored object'; b1['minus'] = 'a dark-colored object'
    elif M == 'A': b0['alpha'] = 0.0
if M == 'S': pt = {u: 'an object' for u in pt}
json.dump(pt, open(f'{O}/prompt_text.json', 'w'), indent=0); json.dump({tag: r}, open(f'{O}/runs.json', 'w'), indent=0)
u = list(r)[0]; print('AB3_PREP', M, len(pt), pt[u], json.dumps(r[u]))
