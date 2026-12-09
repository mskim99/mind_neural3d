# A-21 (12-09 총괄 인계, 사용자 확인 11:39): 조건별 --steer_runs json. 갈래 0 = 세밀함(G-17 gen_in 그대로 α, ortho_to 1 = 밝기 쌍 ① 방향 뺌), 갈래 1 = 밝기 쌍 ① "dark-colored → light-colored"(α = β, ortho_to 2면 채도 방향 g 성분 뺌 = λ 1), 갈래 2 = 채도 쌍 g(α = gα, 0이면 방향 계산용)
#  태그 문법: 이름=β:g이름:gα:proj  (g이름 = none | g1 muted→vivid | g2 desaturated→colorful | g3 grayish→richly colored, proj = 0/1)
# 사용: python a21_prep.py <G-17 gen_in runs.json> <prompt_text.json> <이름 목록> <출력 json> 태그 ...
import sys, json
GP = {'g1': ('a muted {c}', 'a vivid {c}'), 'g2': ('a desaturated {c}', 'a colorful {c}'), 'g3': ('a grayish {c}', 'a richly colored {c}')}
RJ, PJ, NF, O = sys.argv[1:5]; R0 = json.load(open(RJ)); R0 = R0[list(R0)[0]]; PT = json.load(open(PJ)); names = [l.strip().split('/')[-1] for l in open(NF) if l.strip()]; R = {}
for spec in sys.argv[5:]:
    tag, rest = spec.split('='); b, g, ga, pj = rest.split(':'); b, ga, pj = float(b), float(ga), int(pj); R[tag] = {}
    for u in names:
        c = PT[u].split(' ', 1)[1]; d = dict(R0[u]['branches'][0]); d['ortho_to'] = 1
        br = [d, {'plus': f'a light-colored {c}', 'minus': f'a dark-colored {c}', 'alpha': b}]
        if g != 'none':
            m, p = GP[g]; br.append({'plus': p.format(c=c), 'minus': m.format(c=c), 'alpha': ga})
            if pj: br[1]['ortho_to'] = 2
        R[tag][u] = {'branches': br}
json.dump(R, open(O, 'w'), indent=0); print('A21_PREP', {k: len(v) for k, v in R.items()}, file=sys.stderr)
