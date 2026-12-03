# A-5 (12-03, 사용자 확인 10:50): 외형 단어 CLIP 판정용 자극 프레임 — 로컬 CPU, 학습 없음
#  v9_feat.py와 같은 영상 · 같은 fMRI 10프레임 시점(0 · 19 · … · 173), 학습 + test 1,404개
#  프레임마다 물체 마스크(min RGB < 235)의 bbox를 정사각형으로 넓혀(여백 8 %) 잘라 256²로 줄여 JPEG(q 92) — CLIP이 물체 표면을 보게
# 출력: <out>/<synset>__<uid>/<k>.jpg (k = 0 ~ 9)
# 사용: python -I a5_frames.py --out <dir> [--workers 8]
import os, zipfile, argparse, tempfile
import numpy as np
from multiprocessing import Pool
p = argparse.ArgumentParser()
p.add_argument('--data', default=r'C:\Users\jinsw712\Desktop\Files\EEG\DataSet\MinD-3D++')
p.add_argument('--out', required=True); p.add_argument('--workers', type=int, default=8); p.add_argument('--limit', type=int, default=0)
a = p.parse_args()
SH = os.path.join(a.data, 'fMRI-Shape')
IDS = [l.strip() for f in ('core_train_list.txt', 'core_test_list.txt') for l in open(os.path.join(SH, 'annotations', f)) if l.strip()][: a.limit or None]
VF = [int(round(19.2 * k)) for k in range(10)]


def work(k):
    import cv2
    od = os.path.join(a.out, k.replace('/', '__'))
    if os.path.exists(os.path.join(od, '9.jpg')): return k, 'skip'
    try:
        z = zipfile.ZipFile(os.path.join(SH, 'stimuli.zip'))
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as t: t.write(z.read(f'stimuli/{k}.mp4')); tmp = t.name
        cap = cv2.VideoCapture(tmp); i, n = 0, 0; os.makedirs(od, exist_ok=True)
        while i <= VF[-1]:
            ok, f = cap.read()
            if not ok: break
            if i in VF:
                m = f.min(2) < 235; ys, xs = np.where(m); H, W = m.shape
                if len(ys) > 50:
                    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2; h = max(ys.max() - ys.min(), xs.max() - xs.min()) * 1.08 / 2 + 4
                    y0, y1, x0, x1 = int(max(0, cy - h)), int(min(H, cy + h)), int(max(0, cx - h)), int(min(W, cx + h)); f = f[y0:y1, x0:x1]
                cv2.imencode('.jpg', cv2.resize(f, (256, 256), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(od, f'{VF.index(i)}.jpg')); n += 1
            i += 1
        cap.release(); os.remove(tmp)
        return k, n
    except Exception as e:
        return k, repr(e)[:100]


if __name__ == '__main__':
    os.makedirs(a.out, exist_ok=True); bad = []
    with Pool(a.workers) as pool:
        for c, (k, info) in enumerate(pool.imap_unordered(work, IDS, chunksize=4)):
            if info != 10 and info != 'skip': bad.append((k, info))
            if (c + 1) % 200 == 0: print(c + 1, '/', len(IDS), flush=True)
    print('A5_FRAMES_DONE', len(IDS), '| 10장 아님', len(bad), bad[:5], flush=True)
