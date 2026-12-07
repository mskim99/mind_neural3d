# G-12 방향 확정 (12-08): 뷰 3(+180°) yawsel 방위 − 180 → 프레임 0 기준 방위. 뷰 0(± OFF) · 뷰 4(± 215.6) 일치율 출력
# 사용: Y=<prism_g12/yaw> OFF=<+71.25 | -71.25> python g12_yawfinal.py
import os, json, collections
Y = os.environ['Y']; off = float(os.environ['OFF']); s = 1 if off > 0 else -1
L = {v: json.load(open(f'{Y}/{v}/yawsel.json')) for v in ('v0', 'v3', 'v4')}
F = {u: {'phi': (L['v3'][u]['phi'] - 180) % 360, 'yaw_fix': (360 - (L['v3'][u]['phi'] - 180)) % 360, 'from': 'v3-180'} for u in L['v3']}
json.dump(F, open(f'{Y}/final/yawsel.json', 'w'), indent=1)
def d(a, b): x = abs(a - b) % 360; return min(x, 360 - x)
for nm, v, sh in (('뷰 0 - OFF', 'v0', off), ('뷰 4 - 215.6', 'v4', s * 215.6)):
    e = [d((L[v][u]['phi'] - sh) % 360, F[u]['phi']) for u in F]
    print(f'일치|{nm} vs 뷰 3 - 180: ±15° 안 {sum(x <= 15 for x in e)} · ±30° 안 {sum(x <= 30 for x in e)} / {len(F)}', flush=True)
print('방위 분포', sorted(collections.Counter(int(F[u]['phi']) for u in F).items()), flush=True)
print('YAWFINAL_DONE', len(F), flush=True)
