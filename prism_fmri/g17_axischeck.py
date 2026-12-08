# G-17 A2 · A3 (CPU): 생성물(방향 보정 뒤 GLB) · GT 메시의 수직축이 같은지 + 비율 r 분포
#  같은 물체의 r(생성물)와 r(GT)의 상관 · category별 평균, 10개는 세 축 폭(x · y · z)을 그대로 찍어 눈으로 확인
# 사용: python g17_axischeck.py <yawg 폴더(uid/uid.glb)> <out.json>
import sys, json, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__)); from g17_ratio import points, ratio
W = '/home/oem/jhj/MinD-3D++'; YG, OUT = sys.argv[1:3]
TE = [l.strip() for l in open(f'{W}/data/fMRI-Shape/annotations/core_test_list.txt') if l.strip()]
R = {}
for i, k in enumerate(TE):
    c, u = k.split('/')
    P = points(f'{YG}/{u}/{u}.glb'); G = points(f'{W}/eval_gt_shape/ShapeNetCore_sub01/{c}/{u}/models/model_normalized.obj')
    ext = lambda X: [round(float(np.percentile(X[:, j], 99) - np.percentile(X[:, j], 1)), 3) for j in range(3)]
    R[u] = {'cat': c, 'r_gen': ratio(P)[0], 'r_gt': ratio(G)[0], 'ext_gen': ext(P), 'ext_gt': ext(G)}
    if i < 10: print(c, u[:8], '생성물 xyz 폭', R[u]['ext_gen'], '| GT', R[u]['ext_gt'], f"| r {R[u]['r_gen']:.2f} / {R[u]['r_gt']:.2f}", flush=True)
rg = np.array([R[u]['r_gen'] for u in R]); rt = np.array([R[u]['r_gt'] for u in R])
cats = sorted({R[u]['cat'] for u in R}); cm = {c: (float(np.mean([R[u]['r_gen'] for u in R if R[u]['cat'] == c])), float(np.mean([R[u]['r_gt'] for u in R if R[u]['cat'] == c]))) for c in cats}
print('r 상관 (생성물 vs GT, 104)', round(float(np.corrcoef(rg, rt)[0, 1]), 3), '| 평균 r 생성물', round(float(rg.mean()), 3), 'GT', round(float(rt.mean()), 3), '| 절대오차 평균', round(float(np.abs(rg - rt).mean()), 3))
print('category별 평균 r (생성물 / GT)', {c: (round(a, 2), round(b, 2)) for c, (a, b) in cm.items()})
json.dump({'per': R, 'corr': float(np.corrcoef(rg, rt)[0, 1]), 'cat_mean': cm}, open(OUT, 'w'), indent=1); print('G17_A_DONE')
