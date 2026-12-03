# -*- coding: utf-8 -*-
# A-6 (12-03, 사용자 확인 11:00): fMRI로 고른 학습 물체가 test 정답과 형태로 얼마나 닮았나 — 지금 생성물과 같은 자로 (학습 · 생성 없음, CPU)
#  은행 = train 1,299개 (GT 구조 잠재 있는 것): ⓐ 자극 프레임 조건 토큰(shape_targets/dino, 7×7 pool → [54, 1024], train 평균 뺌) ⓑ 묘사값 188(a6_read.py) ⓒ GT 구조 64³ 점유(zgt → 디코더)
#  test(피험자별): ⓐ′ S-3 예측 토큰(prism_a4/in/tokens/s<N>) ⓑ′ 읽은 묘사값(a6_read.py, 차원 가중 = train 5겹 상관 ≥ 0)
#  고르기: T = 토큰 코사인 거리 / D = 가중 유클리드 / TD = 두 거리를 은행 안에서 z로 바꿔 α · T + (1 − α) · D (α 0.5 고정 — 아래 주의) / R · Rgt = 예측 · 정답 category 학습 물체 전부의 평균(= 무작위 기대값)
#         O_T · O_D · O_TD = 정답 토큰 · 정답 묘사값으로 같은 식 / O2 = 정답 점유와 IoU가 가장 큰 학습 물체 (천장)
#   주의: α를 train 교차검증으로 정하려면 train 물체의 fMRI 예측 토큰(교차검증)이 있어야 하는데 없다(S-3 test 토큰만 있음) → α 0.5 고정, α 0 · 0.25 · 0.75 · 1도 표에 다 실음 (test로 고르지 않음)
#  재기: test GT 점유와 IoU(64³), CD(점유 칸 중심, 칸 단위 / 64, 양방향 최근접 거리 평균의 합). 지금 생성물 = 같은 seed 1단계 점유(ss, 미세조정 ft · 얼린 frz)
#   - 날것(raw): G-3과 같은 정의(돌리지 않음). 방향 맞춤(al): test GT를 세로축으로 30°씩 12번 돌려 IoU 최대 각도 — 모든 행에 똑같이 (정답을 쓰는 맞춤이라 참고용)
# 출력: <out>/a6_an.json (표), <out>/a6_perobj_<s>.npz (물체별 값 · 고른 학습 물체)
import os, sys, json, time, argparse, numpy as np
from scipy import ndimage, stats
from scipy.spatial import cKDTree
p = argparse.ArgumentParser()
p.add_argument('--W', default='/home/oem/jhj/MinD-3D++'); p.add_argument('--subs', default='1,6'); p.add_argument('--out', required=True)
p.add_argument('--vaxis', type=int, default=-1)   # 세로축 (64³ 점유 배열 축 번호), -1이면 GT 점유에서 자동 (아래)
a = p.parse_args(); W = a.W; t0 = time.time(); os.makedirs(a.out, exist_ok=True)
NAME = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'monitor',
        '03636649': 'lamp', '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone', '04530566': 'boat'}
SYN = {v: k for k, v in NAME.items()}
DS = np.load(f'{a.out}/a6_desc.npz'); KTR = [str(k) for k in DS['keys_tr']]; KTE = [str(k) for k in DS['keys_te']]
uid = lambda k: k.split('/')[1]; cat = lambda k: k.split('/')[0]
def occ(d, u): return np.unpackbits(np.load(f'{d}/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
GT = f'{W}/prism_a6/gt/occ'
itr = [i for i, k in enumerate(KTR) if os.path.exists(f'{GT}/{uid(k)}.npy')]; KTR = [KTR[i] for i in itr]; Dtr = DS['Dtr'][itr].astype(np.float64)
OB = np.stack([occ(GT, uid(k)) for k in KTR]); OT = np.stack([occ(GT, uid(k)) for k in KTE]); Dte = DS['Dte'].astype(np.float64)
print(f'은행 {len(KTR)} · test {len(KTE)} | 점유 읽음 {time.time() - t0:.0f}s', flush=True)
# 세로축: 차 GT의 세 축 길이 — 가장 짧은 축이 세로 (차는 높이가 가장 낮음)
if a.vaxis < 0:
    ext = np.array([[np.ptp(np.where(o)[ax]) for ax in range(3)] for o, k in zip(OT, KTE) if cat(k) == '02958343']); a.vaxis = int(ext.mean(0).argmin())
    print('세로축', a.vaxis, '| 차 축 길이 평균', ext.mean(0).round(1).tolist(), flush=True)
PL = tuple(ax for ax in range(3) if ax != a.vaxis)
def pts(o): return np.argwhere(o) / 64.0
def cd(pa, pb):
    if len(pa) == 0 or len(pb) == 0: return np.nan
    return float(cKDTree(pb).query(pa)[0].mean() + cKDTree(pa).query(pb)[0].mean())
ANG = list(range(0, 360, 30))
ROT = [[ndimage.rotate(o, g, axes=PL, reshape=False, order=0) if g else o for g in ANG] for o in OT]   # test GT 12방향
ROTP = [[pts(r) for r in rr] for rr in ROT]; GTP = [r[0] for r in ROTP]
FB = OB.reshape(len(OB), -1).astype(np.float32); NB = FB.sum(1)
def iou_bank(o):   # o: [64³] → 은행 전체 IoU
    v = o.reshape(-1).astype(np.float32); inter = FB @ v; return inter / (NB + v.sum() - inter + 1e-9)
def meas(i, o):    # test i, 후보 점유 o → raw IoU · CD, 방향 맞춘 IoU · CD
    io = [float((r & o).sum() / max((r | o).sum(), 1)) for r in ROT[i]]; j = int(np.argmax(io)); po = pts(o)
    return io[0], cd(GTP[i], po), io[j], cd(ROTP[i][j], po)
BANKP = {}
def bank_meas(i, b):
    return meas(i, OB[b])
# 토큰: 7×7 pool → [54, 1024]
def pooltok(f):
    t = np.load(f).astype(np.float32); g = t[5:].reshape(37, 37, -1)
    e = np.linspace(0, 37, 8).round().astype(int); gp = np.stack([g[e[r]:e[r + 1], e[c]:e[c + 1]].mean((0, 1)) for r in range(7) for c in range(7)])
    return np.concatenate([t[:5], gp]).reshape(-1)
TB = np.stack([pooltok(f'{W}/data/shape_targets/dino/{uid(k)}.npy') for k in KTR]); TMU = TB.mean(0)
def unit(x): x = x - TMU; return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
TBu = unit(TB); TGu = unit(np.stack([pooltok(f'{W}/data/shape_targets/dino/{uid(k)}.npy') for k in KTE]))
print(f'토큰 읽음 {time.time() - t0:.0f}s', flush=True)
z = lambda d: (d - d.mean()) / (d.std() + 1e-12)
CATB = np.array([cat(k) for k in KTR])
def pick_rows(dT, dD):   # 거리 [n_bank] 두 개 → 방법별 순위 (상위 3)
    r = {'T': np.argsort(dT)[:3], 'D': np.argsort(dD)[:3]}
    for al in (0.25, 0.5, 0.75): r[f'TD{al}'] = np.argsort(al * z(dT) + (1 - al) * z(dD))[:3]
    return r
RES = {'n_bank': len(KTR), 'n_test': len(KTE), 'vaxis': a.vaxis, 'subs': {}}
ROWS = ['T', 'D', 'TD0.25', 'TD0.5', 'TD0.75', 'R', 'Rgt', 'O_T', 'O_D', 'O_TD0.5', 'O2', 'gen_ft', 'gen_frz']
# 피험자 무관: O_* · O2 · Rgt
cache = {}
def bm(i, b):
    if (i, b) not in cache: cache[i, b] = bank_meas(i, b)
    return cache[i, b]
def cat_mean(i, c):
    m = np.array([bm(i, b) for b in np.where(CATB == c)[0]]); return m.mean(0)
COMMON = {r: [] for r in ('Rgt', 'O_T', 'O_D', 'O_TD0.5', 'O2')}; PICK_C = {r: [] for r in ('O_T', 'O_D', 'O_TD0.5', 'O2')}
for i, k in enumerate(KTE):
    dT = 1 - TBu @ TGu[i]; dD = np.sqrt(((Dtr - Dte[i]) ** 2).sum(1))
    pr = pick_rows(dT, dD); o2 = int(np.argmax(iou_bank(OT[i])))
    for r, b in (('O_T', pr['T']), ('O_D', pr['D']), ('O_TD0.5', pr['TD0.5'])): COMMON[r].append(np.array([bm(i, x) for x in b])); PICK_C[r].append(b)
    COMMON['O2'].append(np.array([bm(i, o2)] * 3)); PICK_C['O2'].append(np.array([o2] * 3))
    COMMON['Rgt'].append(np.array([cat_mean(i, cat(k))] * 3))
    if (i + 1) % 26 == 0: print(f'공통 {i + 1}/{len(KTE)} {time.time() - t0:.0f}s', flush=True)
for s in a.subs.split(','):
    S = f'sub-000{s}'; PR = json.load(open(f'{W}/prism_a4/in/s{s}/prompt_text.json'))
    pc = [SYN.get(PR[uid(k)][2:].strip(), None) for k in KTE]; assert all(pc), '예측 범주 이름 못 읽음'
    Tu = unit(np.stack([pooltok(f'{W}/prism_a4/in/tokens/s{s}/{uid(k)}.npy') for k in KTE])); P = DS[f'pred_{S}'].astype(np.float64); w = DS[f'w_{S}'].astype(np.float64)
    V = {r: [] for r in ROWS}; PK = {r: [] for r in ('T', 'D', 'TD0.25', 'TD0.5', 'TD0.75')}
    for i, k in enumerate(KTE):
        dT = 1 - TBu @ Tu[i]; dD = np.sqrt((w * (Dtr - P[i]) ** 2).sum(1)); pr = pick_rows(dT, dD)
        for r, b in pr.items(): V[r].append(np.array([bm(i, x) for x in b])); PK[r].append(b)
        V['R'].append(np.array([cat_mean(i, pc[i])] * 3))
        for g in ('ft', 'frz'):
            o = occ(f'{W}/prism_a6/gen/s{s}_{g}/occ', uid(k)); V[f'gen_{g}'].append(np.array([meas(i, o)] * 3))
        for r in COMMON: V[r].append(COMMON[r][i])
        if (i + 1) % 26 == 0: print(f'[{S}] {i + 1}/{len(KTE)} {time.time() - t0:.0f}s', flush=True)
    A = {r: np.stack(v) for r, v in V.items()}   # [104, 3(상위), 4(rawIoU, rawCD, alIoU, alCD)]
    tab = {}
    for r in ROWS:
        top1 = A[r][:, 0]; top3 = A[r].mean(1)
        tab[r] = {'iou': float(top1[:, 0].mean()), 'cd': float(np.nanmean(top1[:, 1])), 'iou_al': float(top1[:, 2].mean()), 'cd_al': float(np.nanmean(top1[:, 3])),
                  'iou_top3': float(top3[:, 0].mean()), 'cd_top3': float(np.nanmean(top3[:, 1]))}
        for ref in ('gen_ft', 'R'):   # 물체 짝 검정 (한쪽: IoU 큼 · CD 작음)
            if r == ref: continue
            d_i = top1[:, 0] - A[ref][:, 0, 0]; d_c = top1[:, 1] - A[ref][:, 0, 1]
            tab[r][f'p_iou_gt_{ref}'] = float(stats.wilcoxon(d_i, alternative='greater').pvalue) if np.any(d_i) else 1.0
            tab[r][f'p_cd_lt_{ref}'] = float(stats.wilcoxon(d_c[~np.isnan(d_c)], alternative='less').pvalue) if np.any(d_c[~np.isnan(d_c)]) else 1.0
    bycat = {}
    for c in sorted(set(cat(k) for k in KTE)):
        ix = [i for i, k in enumerate(KTE) if cat(k) == c]
        bycat[NAME[c]] = {'n': len(ix), **{r: [round(float(A[r][ix, 0, 0].mean()), 4), round(float(np.nanmean(A[r][ix, 0, 1])), 4)] for r in ROWS}}
    RES['subs'][S] = {'table': tab, 'by_cat': bycat, 'pred_cat_acc': float(np.mean([pc[i] == cat(k) for i, k in enumerate(KTE)])),
                      'top1_same_cat_as_gt': {r: float(np.mean([CATB[PK[r][i][0]] == cat(k) for i, k in enumerate(KTE)])) for r in PK}}
    np.savez(f'{a.out}/a6_perobj_{S}.npz', keys_te=np.array(KTE), keys_tr=np.array(KTR), **{f'v_{r}': A[r] for r in ROWS}, **{f'pick_{r}': np.stack(v) for r, v in PK.items()},
             **{f'pick_{r}': np.stack(v) for r, v in PICK_C.items()}, pred_cat=np.array(pc))
    print(f'[{S}] 표 (top1 raw IoU / CD | 방향 맞춤 IoU / CD):', flush=True)
    for r in ROWS: x = tab[r]; print(f'  {r:9s} {x["iou"]:.3f} / {x["cd"]:.4f} | {x["iou_al"]:.3f} / {x["cd_al"]:.4f} | p(IoU>ft) {x.get("p_iou_gt_gen_ft", float("nan")):.2g} p(IoU>R) {x.get("p_iou_gt_R", float("nan")):.2g}', flush=True)
    json.dump(RES, open(f'{a.out}/a6_an.json', 'w'), ensure_ascii=False, indent=1)
print('A6_AN_DONE', f'{time.time() - t0:.0f}s', flush=True)
