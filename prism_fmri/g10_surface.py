# G-10 ⓪ (12-07 총괄 인계, 사용자 확인 16:52): GT 64³ 점유에서 실내를 빼고 겉면만 남긴 정답 만들기 (학습 없음)
#  1) 닫기: 점유를 --close 번 닫기 연산(6-이웃 구조, 가장자리 여유 두고) → 창 · 틈을 메움
#  2) 바깥 = 닫은 점유의 빈 칸 중 격자 가장자리와 6-이웃으로 이어진 칸 (flood fill)
#  3) 겉면 정답 = 닫은 점유 중 바깥 빈 칸에 6-이웃으로 닿는 칸 (한 칸 두께 껍데기, 창은 메워진 채)
#  4) 실내 비율 = 원래 점유 중 바깥에서 --band 칸 넘게 떨어진 칸의 비율 (벽 두께 몫을 빼려고 band 2)
#  출력 <out>/voxels/<uid>.npy (원본과 같은 packbits 형식 · 같은 축) → v4_train.py encz --tgt <out> 로 형상 잠재, <out>/surface_stats.json
# 사용 (meshgen venv): python g10_surface.py --vox <shape_targets/voxels> --ann <annotations> --out <prism_g10/tgt_surf>
import os, glob, json, argparse, numpy as np
from scipy import ndimage
p = argparse.ArgumentParser(); p.add_argument('--vox', required=True); p.add_argument('--ann', required=True); p.add_argument('--out', required=True)
p.add_argument('--close', type=int, default=2); p.add_argument('--band', type=int, default=2)
a = p.parse_args(); os.makedirs(f'{a.out}/voxels', exist_ok=True)
CAT = {}
for sp in ('train', 'test'):
    for l in open(f'{a.ann}/core_{sp}_list.txt'):
        if l.strip(): s, u = l.strip().split('/'); CAT[u] = (s, sp)
S6 = ndimage.generate_binary_structure(3, 1); P = a.close + 2; ST = {}
for f in sorted(glob.glob(f'{a.vox}/*.npy')):
    u = os.path.basename(f)[:-4]; occ = np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
    big = np.pad(occ, P); cl = ndimage.binary_closing(big, S6, iterations=a.close) | big if a.close else big
    lab, _ = ndimage.label(~cl, S6); ext = np.isin(lab, np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])))
    ext &= ~cl; shell = cl & ndimage.binary_dilation(ext, S6)
    near = ndimage.binary_dilation(ext, S6, iterations=a.band)
    shell = shell[P:-P, P:-P, P:-P]; near = near[P:-P, P:-P, P:-P]
    np.save(f'{a.out}/voxels/{u}.npy', np.packbits(shell.ravel()))
    n = int(occ.sum()); ST[u] = {'cat': CAT.get(u, ('?', '?'))[0], 'split': CAT.get(u, ('?', '?'))[1], 'n_occ': n, 'n_shell': int(shell.sum()),
                                 'interior_ratio': float((occ & ~near).sum() / max(n, 1)), 'shell_from_orig': float((shell & occ).sum() / max(int(shell.sum()), 1))}
json.dump({'close': a.close, 'band': a.band, 'per_obj': ST}, open(f'{a.out}/surface_stats.json', 'w'), indent=1)
by = {}
for v in ST.values(): by.setdefault(v['cat'], []).append(v['interior_ratio'])
for c, r in sorted(by.items()): print(f'SURF|{c}|n {len(r)}|실내 비율 평균 {np.mean(r):.3f} · 중앙 {np.median(r):.3f} · 10-90 % {np.percentile(r, 10):.3f} ~ {np.percentile(r, 90):.3f}', flush=True)
print(f'SURFACE_DONE {len(ST)}개 · close {a.close} · band {a.band}', flush=True)
