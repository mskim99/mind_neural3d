# 12-08 오늘 비교 정성표(총괄 · 사용자 22:29 · 22:55): P-10 + 세밀함 조향 밝기 성분 뺌 + 밝기 쌍 — 피험자 하나의 components로 문장 · 조향 json
#  변형: b06 · b08 = 쌍 ① β 0.6 · 0.8 (12-09 사용자 12:55) · b1 = 쌍 ① "dark-colored → light-colored" β 1 (기본, A-18 β1) · b05 = 쌍 ① β 0.5 · mix = 쌍 ① β 0.5 + 쌍 ② "a dark {c} → a bright, vivid {c}" β 0.5 (세밀함은 쌍 ① 방향 성분만 뺌)
# 사용: python qtab_prep.py <components.npz> <uid 목록(쉼표)> <출력 폴더> [b1|b05|mix]
import sys, json, numpy as np
C, U, O = sys.argv[1], sys.argv[2].split(','), sys.argv[3]; V = sys.argv[4] if len(sys.argv) > 4 else 'b1'
NM = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
      '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}
d = np.load(C, allow_pickle=True); cl = [str(c) for c in d['classes']]; pt, st = {}, {}
for n, cp, ap in zip(d['name'], d['cls_pred'], d['app']):
    u = str(n).split('/')[-1]
    if u not in U: continue
    an = NM[cl[int(cp)]]; c = an.split(' ', 1)[1]; z = float(ap[0]); pt[u] = an
    br = [{'plus': f'{an} with fine surface details and patterns', 'minus': f'{an} with a smooth plain surface', 'alpha': round(0.5 * float(np.clip(z, -2, 2)), 4), 'z': round(z, 4), 'ortho_to': 1},
          {'plus': f'a light-colored {c}', 'minus': f'a dark-colored {c}', 'alpha': {'b1': 1.0, 'b05': 0.5, 'mix': 0.5, 'b06': 0.6, 'b08': 0.8}[V]}]
    if V == 'mix': br.append({'plus': f'a bright, vivid {c}', 'minus': f'a dark {c}', 'alpha': 0.5})
    st[u] = {'branches': br}
json.dump(pt, open(f'{O}/prompt_text.json', 'w'), indent=0); json.dump({'qt': st}, open(f'{O}/runs.json', 'w'), indent=0); print('QTAB_PREP', V, pt, file=sys.stderr)
