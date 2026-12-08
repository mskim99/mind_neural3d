# G-17 B 정성용 목록 (12-09): train 검증 104 중 category마다 uid 정렬 앞 2개 = 26개 (미리 정한 규칙) → 렌더 목록(GT · ⓐ · ⓑ · ⓒ · ⓓ)
import collections
W = '/home/oem/jhj/MinD-3D++'; T = W + '/prism_g17'
L = [l.strip() for l in open(f'{T}/train104.txt') if l.strip()]; by = collections.defaultdict(list)
for k in L: by[k.split('/')[0]].append(k)
Q = [k for c in sorted(by) for k in sorted(by[c])[:2]]
open(f'{T}/qual26.txt', 'w').write('\n'.join(Q) + '\n')
open(f'{T}/lq_gt.txt', 'w').write('\n'.join(f'{W}/data/shapenet_b/{k}/models/model_normalized.obj' for k in Q) + '\n')
for s, d in (('a', 'yawg_a'), ('b', 'mesh_b'), ('c', 'mesh_c'), ('d', 'mesh_d')):
    us = [k.split('/')[1] for k in Q]
    open(f'{T}/lq_{s}.txt', 'w').write('\n'.join(f'{T}/{d}/{u}/{u}.glb' for u in us) + '\n')
print('QLIST', len(Q))
