# MS-2 ①b (12-11 총괄 인계, 사용자 확인 12:48): 피험자 2 · 3 · 5 · 6 · 7 · 8 Frozen(A-18 s3_b06 · G-22 설정)에서 범주 결정만 ⓪ (b) 합침(가중 0.5, 물체마다 13범주 표준화) 1위로 교체
#  4090 피험자 1 ① ms2g_prep.py와 같은 처리: 문장 "a {범주}" · 세밀함 조향 쌍의 범주 낱말 · 밝기 쌍 범주 낱말만 바꿈. α · z · β 0.6 · 토큰은 그대로
# 사용: python ms2b_prep.py <ms2.json> <sub-000N> <components.npz> <runs json(키 s3_b06)> <prompt_text.json> <출력 폴더>
import sys, json, numpy as np
MJ, SUB, CP, RJ, PJ, O = sys.argv[1:7]
NM = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
      '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}   # E-2 · P-10과 같은 낱말
M = json.load(open(MJ))[SUB]; d = np.load(CP, allow_pickle=True); cl = [str(c) for c in d['classes']]
R = json.load(open(RJ))['s3_b06']; PT = json.load(open(PJ))
names = [n.split('/')[-1] for n in M['names_test']]; y = M['y_test']; sp = M['sem_pred']; fp = M['b']['fixed']['pred']
assert abs(M['b']['fixed']['w'] - 0.5) < 1e-9
bad = [u for u, s in zip(names, sp) if NM[cl[s]] != PT[u]]; assert not bad, ('Semantic 예측과 기준 문장 불일치', bad[:5])
pt, runs, ch, cnt = {}, {}, [], {'틀림→맞음': 0, '맞음→틀림': 0, '틀림→다른 틀림': 0, '그대로 맞음': 0, '그대로 틀림': 0}
for u, yt, s, f in zip(names, y, sp, fp):
    old = NM[cl[s]].split(' ', 1)[1]; new = NM[cl[f]].split(' ', 1)[1]; pt[u] = NM[cl[f]]
    b0, b1 = R[u]['branches']; oA, nA = NM[cl[s]], NM[cl[f]]
    assert b0['plus'].startswith(oA + ' ') and b0['minus'].startswith(oA + ' ') and b1['plus'] == f'a light-colored {old}' and b1['minus'] == f'a dark-colored {old}', u
    runs[u] = {'branches': [dict(b0, plus=nA + b0['plus'][len(oA):], minus=nA + b0['minus'][len(oA):]),
                            dict(b1, plus=f'a light-colored {new}', minus=f'a dark-colored {new}')]}
    if f != s: ch.append(u); cnt['틀림→맞음' if f == yt else ('맞음→틀림' if s == yt else '틀림→다른 틀림')] += 1
    else: cnt['그대로 맞음' if s == yt else '그대로 틀림'] += 1
json.dump(pt, open(f'{O}/prompt_text.json', 'w'), indent=0); json.dump({'ms2f': runs}, open(f'{O}/runs_ms2f.json', 'w'), indent=0)
open(f'{O}/changed.txt', 'w').write('\n'.join(ch) + '\n')
info = {'sub': SUB, 'n_changed': len(ch), 'counts': cnt, 'acc_sem': float(np.mean(np.array(sp) == np.array(y))), 'acc_fused': float(np.mean(np.array(fp) == np.array(y))),
        'changes': {u: [NM[cl[s]], NM[cl[f]], NM[cl[yt]]] for u, yt, s, f in zip(names, y, sp, fp) if f != s}}
json.dump(info, open(f'{O}/changes.json', 'w'), indent=1, ensure_ascii=False)
print('MS2B_PREP', SUB, '바뀜', len(ch), json.dumps(cnt, ensure_ascii=False), '정확도', round(info['acc_sem'], 3), '→', round(info['acc_fused'], 3), flush=True)
