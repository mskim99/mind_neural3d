# A28 정성 재료 (5090, CPU 가벼움): A27 qpack의 자극 · GT · Base(7명 모델 피험자 1 = a12_Rnb) 열을 그대로 쓰고,
# 1명 모델 판들의 R2 0번 뷰(밝기 후처리 뒤 평가 렌더)를 384로 줄여 더함.  사용: python a28_qpack.py <열=평가이름,...>
import os, sys, shutil
from PIL import Image
FE = '/home/oem/jhj/fair_eval/fair_eval'; W = '/home/oem/jhj/MinD-3D++'; S = f'{W}/prism_a27/qpack'; O = f'{W}/prism_a28/qpack'
os.makedirs(O, exist_ok=True)
for c in ('stim', 'gt'):
    if not os.path.isdir(f'{O}/{c}'): shutil.copytree(f'{S}/{c}', f'{O}/{c}')
shutil.copy(f'{S}/list.txt', f'{O}/list.txt')
us = [l.strip().split('/')[1] for l in open(f'{O}/list.txt') if l.strip()]
for kv in ('base=a12_Rnb,' + sys.argv[1]).split(','):
    c, nm = kv.split('='); os.makedirs(f'{O}/{c}', exist_ok=True)
    for u in us:
        src, dst = f'{FE}/out/{nm}/render_R2/{u}/0.png', f'{O}/{c}/{u}.png'
        if os.path.exists(src) and not os.path.exists(dst):
            im = Image.open(src).convert('RGBA'); im.thumbnail((384, 384)); im.save(dst)
print({c: len(os.listdir(f'{O}/{c}')) for c in sorted(os.listdir(O)) if os.path.isdir(f'{O}/{c}')}); print('QPACK_DONE')
