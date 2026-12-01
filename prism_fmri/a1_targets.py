# A-1 (12-01, 사용자 확인 14:08) ㉯ 정답: 부위(높이 칸)별 고주파 · 색 — 로컬 CPU, 학습 없음
#  프레임 · 마스크 · 12대역(3 대역 × 4 방향) 에너지는 v9_feat.py tex_ob와 같은 식. 부위 = 마스크가 차지한 세로 범위를 위에서부터 같은 간격 P칸(P = 4 · 8)
#  칸마다: 12대역 에너지(그 칸 안의 L*만 남기고 밖은 칸 평균으로 채운 창 FFT, 창 씌운 칸 넓이로 나눠 넓이 몫을 뺌, log), 평균 RGB(가장자리 깎은 안쪽), 칸 넓이 비율
#  물체 전체: 같은 12대역(= tex_ob) · 평균 RGB. 영상 10프레임(fMRI 시점) 평균
#  --mode stim : 자극 영상(stimuli.zip) 학습 + test 1,404개   /   --mode img --img_root <dir> : <dir>/<uid>/<view>.png (RGBA → 흰 배경, GT 렌더 · 생성물 진단 렌더용), --views 0,1,…
# 출력 npz: keys [N], whole_tex [N,12], whole_rgb [N,3], tex4 [N,4,12], rgb4 [N,4,3], area4 [N,4], tex8 [N,8,12], rgb8, area8
import os, zipfile, argparse, tempfile, glob
import numpy as np
from multiprocessing import Pool
p = argparse.ArgumentParser()
p.add_argument('--data', default=r'C:\Users\jinsw712\Desktop\Files\EEG\DataSet\MinD-3D++')
p.add_argument('--mode', default='stim', choices=['stim', 'img']); p.add_argument('--img_root', default=''); p.add_argument('--views', default='0')
p.add_argument('--out', required=True); p.add_argument('--workers', type=int, default=8); p.add_argument('--limit', type=int, default=0)
a = p.parse_args()
SH = os.path.join(a.data, 'fMRI-Shape')
VF = [int(round(19.2 * k)) for k in range(10)]
R = 512
_fy, _fx = np.fft.fftfreq(R)[:, None] * R, np.fft.fftfreq(R)[None] * R
fr = np.hypot(_fy, _fx); ang = (np.degrees(np.arctan2(_fy, _fx)) + 180) % 180
BANDS = [(4, 16), (16, 48), (48, 160)]; HANN = np.outer(np.hanning(R), np.hanning(R))
ORI = [((ang >= o - 22.5) & (ang < o + 22.5)) | ((ang >= o + 157.5)) if o == 0 else ((ang >= o - 22.5) & (ang < o + 22.5)) for o in (0, 45, 90, 135)]
BMASK = [[(fr >= lo) & (fr < hi) & om for om in ORI] for lo, hi in BANDS]
PS = (4, 8)


def tex12(L, mb):
    w = float((HANN ** 2)[mb].sum() / (HANN ** 2).sum())   # 창 씌운 넓이 비율 (전체 = 1)
    Lf = np.where(mb, L, L[mb].mean()) - L[mb].mean(); P = np.abs(np.fft.fft2(Lf * HANN)) ** 2 / max(w, 1e-4)
    return [float(np.log(P[bm].mean() + 1e-6)) for row in BMASK for bm in row]


def frame_feat(f, cv2):   # f: BGR uint8 (흰 배경)
    m0 = f.min(2) < 235
    if m0.sum() < 500: return None
    f = cv2.resize(f, (R, R), interpolation=cv2.INTER_AREA)
    m = cv2.resize(m0.astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool)
    mi = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if mi.sum() < 50: mi = m
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32); L = lab[..., 0] * (100 / 255); rgb = f[..., ::-1].astype(np.float32) / 255
    out = {'whole_tex': tex12(L, mi), 'whole_rgb': rgb[mi].mean(0)}
    rows = np.where(m.any(1))[0]; y0, y1 = rows.min(), rows.max() + 1; Y = np.arange(R)[:, None] * np.ones((1, R), int)
    for P in PS:
        e = np.linspace(y0, y1, P + 1); T, C, A = [], [], []
        for b in range(P):
            band = (Y >= e[b]) & (Y < e[b + 1]); mb = mi & band
            A.append(float((m & band).sum() / m.sum()))
            if mb.sum() < 30: T.append([np.nan] * 12); C.append([np.nan] * 3)
            else: T.append(tex12(L, mb)); C.append(rgb[mb].mean(0))
        out[f'tex{P}'] = T; out[f'rgb{P}'] = C; out[f'area{P}'] = A
    return out


def agg(fs):
    fs = [x for x in fs if x is not None]
    if len(fs) < 1: return None
    return {k: np.nanmean(np.array([x[k] for x in fs], dtype=np.float64), 0) for k in fs[0]}


def work(k):
    import cv2, warnings; warnings.simplefilter('ignore')
    try:
        if a.mode == 'stim':
            z = zipfile.ZipFile(os.path.join(SH, 'stimuli.zip'))
            with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as t: t.write(z.read(f'stimuli/{k}.mp4')); tmp = t.name
            cap = cv2.VideoCapture(tmp); fs, i = [], 0
            while i <= VF[-1]:
                ok, f = cap.read()
                if not ok: break
                if i in VF: fs.append(frame_feat(f, cv2))
                i += 1
            cap.release(); os.remove(tmp); need = 5
        else:
            fs = []
            for v in a.views.split(','):
                pth = os.path.join(a.img_root, k, f'{v}.png')
                if not os.path.exists(pth): continue
                im = cv2.imdecode(np.fromfile(pth, np.uint8), cv2.IMREAD_UNCHANGED)   # 한글 경로 (Windows cv2.imread 안 됨)
                if im.shape[2] == 4: al = im[..., 3:4].astype(np.float32) / 255; im = (im[..., :3] * al + 255 * (1 - al)).astype(np.uint8)
                fs.append(frame_feat(im, cv2))
            need = 1
        r = agg(fs)
        return k, (r if r is not None and sum(x is not None for x in fs) >= need else None), len(fs)
    except Exception as e:
        return k, None, repr(e)[:120]


if __name__ == '__main__':
    if a.mode == 'stim': IDS = [l.strip() for f in ('core_train_list.txt', 'core_test_list.txt') for l in open(os.path.join(SH, 'annotations', f)) if l.strip()]
    else: IDS = sorted(os.path.basename(d) for d in glob.glob(os.path.join(a.img_root, '*')) if os.path.isdir(d))
    IDS = IDS[: a.limit or None]
    with Pool(a.workers) as pool:
        res = {}
        for n, (k, v, info) in enumerate(pool.imap_unordered(work, IDS, chunksize=4)):
            res[k] = v
            if v is None: print('FAIL', k, info, flush=True)
            if n % 100 == 0: print(f'[{n + 1}/{len(IDS)}] {k} {info}', flush=True)
    keys = [k for k in IDS if res.get(k) is not None]
    np.savez(a.out, keys=np.array(keys), **{f: np.stack([res[k][f] for k in keys]).astype(np.float32) for f in res[keys[0]]})
    print('A1_TARGETS_DONE', len(keys), '/', len(IDS), a.out, flush=True)
