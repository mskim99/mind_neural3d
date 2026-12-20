# A21 정성 재료: AP = 자극 · GT · 전체 · 끔 (R2 0번 뷰, 384), APAC 학습 범주 안 52 = GT 점구름(P2 첫 샘플 2048점) · 전체 · 끔 (밝기 후처리 마지막 0번 뷰, 384)
import os, numpy as np
from PIL import Image
FE = '/home/oem/jhj/fair_eval/fair_eval'; W = '/home/oem/jhj/MinD-3D++'; A = f'{W}/prism_a21'; O = f'{A}/qpack'; AN = f'{W}/data/fMRI-Shape/annotations'
def put(src, dst):
    if os.path.exists(dst) or not os.path.exists(src): return
    im = Image.open(src).convert('RGBA'); im.thumbnail((384, 384)); im.save(dst)
for c in ('stim', 'gt', 'full', 'offP'): os.makedirs(f'{O}/ap/{c}', exist_ok=True)
for c in ('gt', 'full', 'offP'): os.makedirs(f'{O}/apac/{c}', exist_ok=True)
for l in open(f'{AN}/core_test_list.txt'):
    if not l.strip(): continue
    u = l.strip().split('/')[1]
    put(f'{W}/data/shape_targets/frames/{u}/0.png', f'{O}/ap/stim/{u}.png'); put(f'{FE}/gt_render/R2/{u}/0.png', f'{O}/ap/gt/{u}.png')
    for c in ('full', 'offP'): put(f'{FE}/out/A21_ap_{c}/render_R2/{u}/0.png', f'{O}/ap/{c}/{u}.png')
CORE = {l.split('/')[0] for l in open(f'{AN}/core_test_list.txt') if l.strip()}
rng = np.random.default_rng(0); L = []
for l in open(f'{AN}/apac_sub0011_list.txt'):
    if not l.strip(): continue
    s, u = l.strip().split('/')[:2]
    if s not in CORE: continue
    L.append(l.strip()); p = np.load(f'{FE}/gt_pc/P2/{u}.npy')[0]  # (5, 2048, 3) 중 첫 샘플
    np.save(f'{O}/apac/gt/{u}.npy', p.astype(np.float32))
    for c in ('full', 'offP'): put(f'{A}/pp/apac_{c}/r0_nb3/{u}/0.png', f'{O}/apac/{c}/{u}.png')
open(f'{O}/apac/list.txt', 'w').write('\n'.join(L) + '\n'); os.system(f'cp {AN}/core_test_list.txt {O}/ap/list.txt')
print({k: {c: len(os.listdir(f'{O}/{k}/{c}')) for c in os.listdir(f'{O}/{k}') if os.path.isdir(f'{O}/{k}/{c}')} for k in ('ap', 'apac')}); print('QPACK_DONE')
