# A22 정성 재료: A21 qpack에 Semantic 끔 · Appearance 끔 열만 더함 (AP = R2 0번 뷰, APAC 학습 범주 안 52 = 밝기 후처리 마지막 0번 뷰), 384
import os
from PIL import Image
FE = '/home/oem/jhj/fair_eval/fair_eval'; W = '/home/oem/jhj/MinD-3D++'; A = f'{W}/prism_a22'; O = f'{A}/qpack'; AN = f'{W}/data/fMRI-Shape/annotations'
def put(src, dst):
    if os.path.exists(dst) or not os.path.exists(src): return
    im = Image.open(src).convert('RGBA'); im.thumbnail((384, 384)); im.save(dst)
for c in ('offS', 'offA'):
    os.makedirs(f'{O}/ap/{c}', exist_ok=True); os.makedirs(f'{O}/apac/{c}', exist_ok=True)
    for l in open(f'{AN}/core_test_list.txt'):
        if l.strip(): u = l.strip().split('/')[1]; put(f'{FE}/out/A22_ap_{c}/render_R2/{u}/0.png', f'{O}/ap/{c}/{u}.png')
    for l in open(f'{W}/prism_a21/qpack/apac/list.txt'):
        if l.strip(): u = l.strip().split('/')[1]; put(f'{A}/pp/apac_{c}/r0_nb3/{u}/0.png', f'{O}/apac/{c}/{u}.png')
print({k: {c: len(os.listdir(f'{O}/{k}/{c}')) for c in os.listdir(f'{O}/{k}')} for k in ('ap', 'apac')}); print('QPACK_DONE')
