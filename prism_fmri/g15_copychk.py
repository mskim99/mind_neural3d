# G-15 복사 확인 (12-08, 총괄 · 사용자 16:56): 정성 31개에서 결과(mix · top1) · 가중치 1등 train 물체 · test GT · P-10 사이 형상 거리 — G-14 복사 확인(g14_copychk.py)과 같은 CD 방식
#  top1.json 형식이 무엇이든 물체마다 train uid(32자 16진)와 category(8자리)를 찾아 data/shapenet_b/<cat>/<uid>에서 메시를 읽음
# 사용: python g15_copychk.py <top1.json> <qual31.txt> <out.json> [세트 이름=폴더 ...]  (폴더 = <uid>/<uid>.glb)
import sys, json, re, glob, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
from g14_copychk import pts, cd   # 같은 표면 점 · CD 함수 (g14_copychk는 import 시 실행되지 않게 아래처럼 감쌈)
W = '/home/oem/jhj/MinD-3D++'
TJ, Q, OUT = sys.argv[1:4]; SETS = dict(x.split('=', 1) for x in sys.argv[4:])
T = json.load(open(TJ)); U = open(Q).read().split()
CAT = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(f'{W}/data/fMRI-Shape/annotations/core_test_list.txt') if l.strip()}
def top1_path(u):
    v = json.dumps(T[u]) if not isinstance(T[u], str) else T[u]
    ids = [x for x in re.findall(r'[0-9a-f]{20,40}', v) if x != u]; cats = re.findall(r'\b0\d{7}\b', v)
    for i in ids:
        for c in (cats or ['*']):
            g = glob.glob(f'{W}/data/shapenet_b/{c}/{i}/models/model_normalized.obj')
            if g: return g[0], g[0].split('/')[-4]
    return None, None
S = {}
for k, u in enumerate(U):
    tp, tc = top1_path(u)
    P = {'gt': (f'{W}/eval_gt_shape/ShapeNetCore_sub01/{CAT[u]}/{u}/models/model_normalized.obj', 0), 'p10': (f'{W}/prism_p10/in/gen/{u}/{u}.glb', 1)}
    if tp: P['top1'] = (tp, 0)
    for n, d in SETS.items(): P[n] = (f'{d}/{u}/{u}.glb', 1)
    X = {}
    for n, (p, g) in P.items():
        try: X[n] = pts(p, g)
        except Exception as e: print('없음', u[:8], n, e)
    pairs = [('top1', 'gt'), ('p10', 'gt')] + [(n, b) for n in SETS for b in ('gt', 'top1')]
    S[u] = {f'{a}-{b}': round(cd(X[a], X[b]), 3) for a, b in pairs if a in X and b in X}
    S[u]['top1_cat_ok'] = (tc == CAT[u]) if tc else None; print(k + 1, u[:8], S[u], flush=True)
json.dump(S, open(OUT, 'w'), indent=1)
K = sorted({k for u in U for k in S[u] if '-' in k})
print('평균', {k: round(float(np.mean([S[u][k] for u in U if k in S[u]])), 3) for k in K})
for n in SETS:
    ok = [u for u in U if f'{n}-gt' in S[u] and 'top1-gt' in S[u]]
    print(n, '결과가 1등 물체보다 GT에 가까운 수', sum(S[u][f'{n}-gt'] < S[u]['top1-gt'] for u in ok), '/', len(ok), '| P-10보다 GT에 가까운 수', sum(S[u][f'{n}-gt'] < S[u]['p10-gt'] for u in ok))
