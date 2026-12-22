# -*- coding: utf-8 -*-
# A43 고친 메시 사본: obj만 새로 쓰고(fixobj.py first | last, orig는 그대로) mtl · 텍스처는 원본을 링크. 원본 폴더는 안 건드림
import os, sys, json, argparse
p = argparse.ArgumentParser()
for k in ('uids', 'mode', 'out', 'ann', 'src', 'fix'): p.add_argument('--' + k, required=True)
a = p.parse_args(); sys.path.insert(0, a.fix); from fixobj import fix
assert os.path.realpath(a.out) != os.path.realpath(a.src)
SYN = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}
MODE = json.load(open(a.mode)) if a.mode.endswith('.json') else None; n = {}
for u in [l.strip() for l in open(a.uids) if l.strip()]:
    m = a.mode if MODE is None else MODE[u]; m = m['mode'] if isinstance(m, dict) else m; assert m in ('first', 'last', 'orig'), (u, m)
    s, d = f'{a.src}/{SYN[u]}/{u}', f'{a.out}/{SYN[u]}/{u}'; os.makedirs(f'{d}/models', exist_ok=True)
    for sub in ('', 'models/'):
        for f in os.listdir(f'{s}/{sub}'):
            if f in ('models', 'model_normalized.obj') or os.path.lexists(f'{d}/{sub}{f}'): continue
            os.symlink(f'{s}/{sub}{f}', f'{d}/{sub}{f}')
    t = open(f'{s}/models/model_normalized.obj', encoding='utf-8', errors='ignore').read()
    if m != 'orig': t, _, _ = fix(t, m)
    q = f'{d}/models/model_normalized.obj'; open(q + '.tmp', 'w', encoding='utf-8', newline='\n').write(t); os.replace(q + '.tmp', q); n[m] = n.get(m, 0) + 1
print('MESH_DONE', n, flush=True)
