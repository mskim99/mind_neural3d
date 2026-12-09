# G-20c (CPU): Semantic 범주 확신도가 기준 t 이상인 물체에만 G-20k(현재 구성)를 쓰고 나머지는 기존 β 0.6 — 새 생성 · 새 렌더 없음
#  확신도 = P-10 Semantic의 범주 점수(cls_score, CLIP 프로토타입 cos) → ① 1등 확률 softmax(score / 0.07) 최댓값 ② 1등 − 2등 cos 차
#  t는 train 검증 104로만: G-20 ⓚ(K4 + s 0.01) 1단계 IoU vs seed 42 — "확신도 ≥ t인 물체만 ⓚ"의 평균 IoU가 가장 큰 (확신도 종류, t)
#  test 104: 섞은 세트의 평가 폴더 fair_eval/out/<name>(render_R2 심볼릭 링크 · pairs.tsv · keys.txt · dist_perobj.csv 합치기) → tex.py · fpd.py는 셸에서
# 사용: python g20c.py --name g20c_mix
import os, json, argparse, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--name', default='g20c_mix'); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; V = '/home/oem/jhj/fair_eval/fair_eval'; F4 = f'{W}/prism_g20k/from4090'
def conf(comp_path):
    c = np.load(comp_path, allow_pickle=True); sc = c['cls_score'].astype(np.float64); nm = [str(x).split('/')[-1] for x in c['name']]
    pr = np.exp((sc - sc.max(1, keepdims=True)) / 0.07); pr /= pr.sum(1, keepdims=True); s2 = np.sort(sc, 1)
    return {u: {'prob': float(pr[i].max()), 'margin': float(s2[i, -1] - s2[i, -2])} for i, u in enumerate(nm)}
S = json.load(open(f'{F4}/train_val/score_k.json'))['per']; TV = list(S['base'])
CT = conf(f'{W}/prism_g17/infer_train/sub-0001_keep/components.npz'); CE = conf(f'{W}/prism_g19c/infer_test/sub-0001_keep/components.npz')
gain = np.array([S['K4_s001'][u]['iou'] - S['base'][u]['iou'] for u in TV]); base = np.array([S['base'][u]['iou'] for u in TV])
R = {'train_val': {'n': len(TV), 'iou_base': float(base.mean()), 'iou_k_all': float((base + gain).mean())}}
best = None
for kind in ('prob', 'margin'):
    x = np.array([CT[u][kind] for u in TV]); cand = np.unique(np.concatenate([[-np.inf], x]))
    tab = []
    for t in cand:
        on = x >= t; tab.append((float(t), float((base + gain * on).mean()), int(on.sum())))
    t_b, m_b, n_b = max(tab, key=lambda r: (r[1], -r[2]))
    R['train_val'][kind] = {'t': t_b, 'iou': m_b, 'n_on': n_b, 'quartile_gain': [float(gain[(x >= q0) & (x <= q1)].mean()) for q0, q1 in zip(np.quantile(x, [0, .25, .5, .75]), np.quantile(x, [.25, .5, .75, 1]))]}
    if best is None or m_b > best[2]: best = (kind, t_b, m_b)
kind, t, _ = best; R['chosen'] = {'kind': kind, 't': t}
TE = [l.strip() for l in open(f'{V}/core_test_list.txt') if l.strip()]; U = [k.split('/')[1] for k in TE]
on = {u: CE[u][kind] >= t for u in U}; R['test'] = {'n_on': int(sum(on.values()))}
# 섞은 평가 폴더
O = f'{V}/out/{a.name}'; os.makedirs(f'{O}/render_R2', exist_ok=True); os.makedirs(f'{O}/logs', exist_ok=True)
src = {True: 'g20k_s3_b06', False: 'a18_s3_b06'}
pairs = {s: dict(l.split('\t') for l in open(f'{V}/out/{s}/pairs.tsv').read().splitlines() if l) for s in src.values()}
with open(f'{O}/pairs.tsv', 'w') as fp, open(f'{O}/keys.txt', 'w') as fk:
    for u in U: fp.write(f'{u}\t{pairs[src[on[u]]][u]}\n'); fk.write(u + '\n')
for u in U:
    d = f'{O}/render_R2/{u}'
    if not os.path.lexists(d): os.symlink(f'{V}/out/{src[on[u]]}/render_R2/{u}', d)
rows = {s: [l for l in open(f'{V}/out/{s}/dist_perobj.csv').read().splitlines()[1:] if l] for s in src.values()}
hdr = open(f'{V}/out/a18_s3_b06/dist_perobj.csv').readline().strip()
with open(f'{O}/dist_perobj.csv', 'w') as f:
    f.write(hdr + '\n')
    for u in U: f.write(''.join(l + '\n' for l in rows[src[on[u]]] if l.split(',')[0] == u))
open(f'{O}/frame.txt', 'w').write(open(f'{V}/out/a18_s3_b06/frame.txt').read())
json.dump({'on': on, 'conf': {u: CE[u] for u in U}, **R}, open(f'{W}/prism_g20k/g20c_result.json', 'w'), indent=1)
print(json.dumps(R, indent=1)); print('G20C_PREP_DONE')
