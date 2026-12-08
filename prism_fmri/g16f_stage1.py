# G-16f 1단계 분석 (12-09): ① 자기 f · ② gate 0 · ③ 같은 예측 범주 다른 물체 f 토큰으로 만든 1단계 구조 점유(trellis_tools ss, seed 42) vs GT 64³
#  IoU(고정 축 · 위축 90° 회전 최대, g14_iou.py와 같은 축 변환) · 물체별 ΔIoU(①−②, ①−③) · 짝차 95 % bootstrap(10,000번) · 점유끼리 IoU
# 사용 (meshgen venv): python g16f_stage1.py <prism_g16f 폴더>
import sys, os, json, numpy as np
D = sys.argv[1]; W = '/home/oem/jhj/MinD-3D++'; T = W + '/data/shape_targets/voxels'
ld = lambda f: np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
U = [l.strip().split('/')[1] for l in open(W + '/data/fMRI-Shape/annotations/core_test_list.txt') if l.strip()]
don = np.load(f'{D}/donor_idx.npy'); R = {}
for u in U:
    g = np.flip(ld(f'{T}/{u}.npy').transpose(0, 2, 1), axis=1); O = {s: ld(f'{D}/ss_{s}/occ/{u}.npy') for s in ('self', 'off', 'donor')}
    R[u] = {s: {'iou': iou(g, o), 'iou_rot': max(iou(g, np.rot90(o, k, axes=(0, 1))) for k in range(4)), 'n': int(o.sum())} for s, o in O.items()}
    R[u]['occ_self_off'] = iou(O['self'], O['off']); R[u]['occ_self_donor'] = iou(O['self'], O['donor'])
rng = np.random.default_rng(0)
def boot(d, n=10000):
    m = np.array([rng.choice(d, len(d)).mean() for _ in range(n)]); return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
S = {s: {k: float(np.mean([R[u][s][k] for u in U])) for k in ('iou', 'iou_rot')} for s in ('self', 'off', 'donor')}
ok = [i for i, u in enumerate(U) if don[i] >= 0]
out = {'mean': S, 'occ_iou_self_off': float(np.mean([R[u]['occ_self_off'] for u in U])), 'occ_iou_self_donor': float(np.mean([R[u]['occ_self_donor'] for u in U]))}
for k in ('iou', 'iou_rot'):
    d12 = np.array([R[u]['self'][k] - R[u]['off'][k] for u in U]); d13 = np.array([R[U[i]]['self'][k] - R[U[i]]['donor'][k] for i in ok])
    out[f'd12_{k}'] = {'mean': float(d12.mean()), 'ci95': boot(d12), 'better': int((d12 > 0).sum()), 'worse': int((d12 < 0).sum())}
    out[f'd13_{k}'] = {'mean': float(d13.mean()), 'ci95': boot(d13), 'better': int((d13 > 0).sum()), 'worse': int((d13 < 0).sum()), 'n': len(ok)}
lo = lambda k: (out[f'd12_{k}']['ci95'][0], out[f'd13_{k}']['ci95'][0])
out['verdict'] = '연결이 자기 물체 형상을 조금 전달' if all(x > 0 for x in lo('iou')) else '물체별 형상 전달 근거 없음 → G-16d · e 접음'
out['qual31_condition'] = bool(out['d12_iou']['mean'] >= 0.01 and all(x > 0 for x in lo('iou')))
json.dump({'summary': out, 'per': R}, open(f'{D}/stage1.json', 'w'), indent=1); print(json.dumps(out, ensure_ascii=False, indent=1)); print('G16F_STAGE1_DONE')
