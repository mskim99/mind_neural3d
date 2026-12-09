# G-20cs (CPU): G-20c와 같은 확신도 기준(1등 − 2등 cos ≥ t, g20c_result.json의 on 그대로)으로 확신 물체는 --on_set, 나머지는 --off_set — 새 생성 · 렌더 없음
#  섞은 평가 폴더 fair_eval/out/<name>: render_R2 심볼릭 링크 · pairs.tsv · keys.txt · dist_perobj.csv · frame.txt → tex.py · fpd.py · d1_clip · bright_sets는 셸에서
# 사용: python g20cs.py --name g20cs_mix --on_set g20s_s3_b06 --off_set a18_s3_b06
import os, json, argparse
p = argparse.ArgumentParser(); p.add_argument('--name', required=True); p.add_argument('--on_set', required=True); p.add_argument('--off_set', required=True); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; V = '/home/oem/jhj/fair_eval/fair_eval'; R = json.load(open(f'{W}/prism_g20k/g20c_result.json')); on = R['on']
U = [l.strip().split('/')[1] for l in open(f'{V}/core_test_list.txt') if l.strip()]; src = {True: a.on_set, False: a.off_set}
O = f'{V}/out/{a.name}'; os.makedirs(f'{O}/render_R2', exist_ok=True); os.makedirs(f'{O}/logs', exist_ok=True)
pairs = {s: dict(l.split('\t') for l in open(f'{V}/out/{s}/pairs.tsv').read().splitlines() if l) for s in src.values()}
with open(f'{O}/pairs.tsv', 'w') as fp, open(f'{O}/keys.txt', 'w') as fk:
    for u in U: fp.write(f'{u}\t{pairs[src[on[u]]][u]}\n'); fk.write(u + '\n')
for u in U:
    d = f'{O}/render_R2/{u}'
    if not os.path.lexists(d): os.symlink(f'{V}/out/{src[on[u]]}/render_R2/{u}', d)
rows = {s: [l for l in open(f'{V}/out/{s}/dist_perobj.csv').read().splitlines()[1:] if l] for s in src.values()}
with open(f'{O}/dist_perobj.csv', 'w') as f:
    f.write(open(f'{V}/out/{a.off_set}/dist_perobj.csv').readline())
    for u in U: f.write(''.join(l + '\n' for l in rows[src[on[u]]] if l.split(',')[0] == u))
open(f'{O}/frame.txt', 'w').write(open(f'{V}/out/{a.off_set}/frame.txt').read())
print('on', sum(on[u] for u in U), 'off', sum(not on[u] for u in U), '→', O); print('G20CS_PREP_DONE')
