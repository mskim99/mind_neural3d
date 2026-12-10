# -*- coding: utf-8 -*-
# A-22 ⓪ · ㉠ 값 (12-11 총괄 인계, 사용자 확인 00:21): 지금 모델(P-10) 특징으로 세밀함 고유 판독 + 피질 원 신호 세밀함 값(조향용) — 학습 · 생성 없음, 7명
#  특징 (A-11 a11_read.py와 같은 뽑기): sem = Semantic 출력 sem_vec · perc = Perceptive 출력 perc_vec · app = Appearance 갈래 토큰(세밀함 머리 입력, 프레임 평균 [257, 384])
#         cortex = 피질 원 신호 (A-10b · A-11과 같은 전처리 · 마스크)
#  ⓪ 정답 = A-9 전체 표준화 s₁(app_target_global)에서 [범주 원핫 · 자극 실루엣 면적(V-5 area)]로 설명되는 몫을 train에서 최소제곱으로 맞춰 뺀 잔차 (test도 train 계수로)
#     판독기 = 커널 릿지, 커널 = 블록마다 (train 평균 빼고 단위 길이) 코사인 커널의 합(블록 같은 무게), λ = train 5겹 상관 최고 — A-11 kr과 같은 격자
#     입력 ⓐ sem+perc · ⓑ sem+perc+app · ⓒ sem+perc+cortex (+ 참고 app 혼자 · cortex 혼자)
#  ㉠ 값 = 피질 원 신호 커널 릿지로 P-10 세밀함 머리와 같은 정답(app_target.npz s₁, 범주 평균 뺀 정의)을 읽은 test 예측 (생성 피험자 1번만) — 단위를 머리 z와 맞춤
# 출력 <out>/a22_<sub>.npz : name_te · cat_te · y_te(잔차) · y_te_raw · p_<입력>_te · lam_<입력>  (+ 1번: z_cx_te · z_cx_troof · z_head_te)
import os, sys, json, time, argparse, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'tgt', 'tgt_head', 'v5', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--subs', default='sub-0001,sub-0002,sub-0003,sub-0005,sub-0006,sub-0007,sub-0008'); p.add_argument('--gen_sub', default='sub-0001')
a = p.parse_args(); dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True)
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
uid = lambda k: str(k).split('/')[-1]
def tg(path):
    T = np.load(path); return {uid(k): (T['app'][i, 0].astype(np.float64), bool(T['ok'][i])) for i, k in enumerate(T['keys'])}
TG, TH = tg(a.tgt), tg(a.tgt_head)
V5 = np.load(a.v5); IA = [str(n) for n in V5['names']].index('area'); AREA = {uid(k): float(V5['feat'][i, IA]) for i, k in enumerate(V5['keys'])}
AS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')
lab = torch.as_tensor(np.load(os.path.join(AS, 'mmp_256_regions.npy'))).long().flatten().to(dev); CMASK = lab > 0
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval(); assert model.app_head and model.app_in == 'v'
def norm_in(x):
    m = (x != 0).to(x.dtype); n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (x * m).sum((2, 3), keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; return (x - mu) / sd * m
@torch.no_grad()
def feats(sub, si, keys):
    CAP = {}; h = model.app[si].register_forward_pre_hook(lambda m, inp: CAP.__setitem__('x', inp[0].detach().float().cpu()))
    o = {'sem': [], 'perc': [], 'app': [], 'cortex': [], 'z': []}
    for i in range(0, len(keys), 8):
        x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys[i:i + 8]])).cuda()
        sv = torch.full((len(x),), si, dtype=torch.long, device=dev)
        with torch.autocast('cuda', dtype=torch.bfloat16): out = model(x, torch.tensor(FRAMES).expand(len(x), -1).cuda(), sv)
        o['sem'].append(out['sem_vec'].float().cpu()); o['perc'].append(out['perc_vec'].float().cpu()); o['app'].append(CAP['x'].half()); o['z'].append(out['app'][:, 0].float().cpu())
        o['cortex'].append(norm_in(x).mean(1).flatten(1)[:, CMASK].half().cpu())
    h.remove(); return {k: torch.cat(v) for k, v in o.items()}
LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
def kern(blocks_tr, blocks_te):
    Ktr = Kte = 0
    for Xtr, Xte in zip(blocks_tr, blocks_te):
        xtr = Xtr.flatten(1).float().to(dev); mu = xtr.mean(0, keepdim=True); xtr = F.normalize(xtr - mu, dim=-1); xte = F.normalize(Xte.flatten(1).float().to(dev) - mu, dim=-1)
        Ktr = Ktr + (xtr @ xtr.t()).double(); Kte = Kte + (xte @ xtr.t()).double(); del xtr, xte
    return Ktr, Kte
def solve(K, T, lam): return torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(len(K), device=dev, dtype=torch.float64), T)
def kr(Ktr, Kte, y):
    Tt = torch.as_tensor(y, device=dev, dtype=torch.float64)[:, None]; n = len(Ktr); fold = torch.arange(n, device=dev) % 5; cv, OOF = [], []
    for lam in LAMS:
        P = torch.zeros_like(Tt)
        for f in range(5):
            a_, b_ = fold != f, fold == f; P[b_] = Ktr[b_][:, a_] @ solve(Ktr[a_][:, a_], Tt[a_], lam)
        Pn = P[:, 0].cpu().numpy(); cv.append(np.corrcoef(Pn, y)[0, 1]); OOF.append(Pn)
    b = int(np.argmax(cv)); return (Kte @ solve(Ktr, Tt, LAMS[b]))[:, 0].cpu().numpy(), OOF[b], LAMS[b]
for sub in a.subs.split(','):
    si = SUBS.index(sub); trk = [k for k in lst('train') if os.path.exists(os.path.join(a.data_root, sub, 'npy_data', k + '.npy'))]; tek = lst('test')
    Fs = feats(sub, si, trk + tek); ntr = len(trk)
    ok_tr = np.array([TG.get(uid(k), (0, False))[1] and uid(k) in AREA for k in trk]); ok_te = np.array([TG.get(uid(k), (0, False))[1] and uid(k) in AREA for k in tek])
    cats = sorted({k.split('/')[0] for k in trk})
    def design(keys): return np.array([[1.0 * (k.split('/')[0] == c) for c in cats] + [AREA.get(uid(k), 0.0)] for k in keys])
    yr_tr = np.array([TG.get(uid(k), (0.0, False))[0] for k in trk]); yr_te = np.array([TG.get(uid(k), (0.0, False))[0] for k in tek])
    Dtr, Dte = design(trk), design(tek); beta = np.linalg.lstsq(Dtr[ok_tr], yr_tr[ok_tr], rcond=None)[0]
    y_tr = yr_tr - Dtr @ beta; y_te = yr_te - Dte @ beta
    mi = np.where(ok_tr)[0]; R = {'name_te': np.array(tek), 'cat_te': np.array([k.split('/')[0] for k in tek]), 'ok_te': ok_te, 'y_te': y_te, 'y_te_raw': yr_te, 'beta': beta, 'z_head_te': Fs['z'][ntr:].numpy()}
    INP = {'a_sp': ('sem', 'perc'), 'b_spa': ('sem', 'perc', 'app'), 'c_spc': ('sem', 'perc', 'cortex'), 'app': ('app',), 'cortex': ('cortex',)}
    msg = []
    for nm, bl in INP.items():
        Ktr, Kte = kern([Fs[b][:ntr][mi] for b in bl], [Fs[b][ntr:] for b in bl]); pte, oof, lam = kr(Ktr, Kte, y_tr[mi]); del Ktr, Kte; torch.cuda.empty_cache()
        R[f'p_{nm}_te'] = pte; R[f'lam_{nm}'] = lam; msg.append(f'{nm} r {np.corrcoef(pte[ok_te], y_te[ok_te])[0, 1]:.3f} (cv {np.corrcoef(oof, y_tr[mi])[0, 1]:.3f}, λ {lam})')
    if sub == a.gen_sub:   # ㉠ 값: 머리와 같은 정답(범주 평균 뺀 s₁)을 피질 원 신호로
        hk = np.array([TH.get(uid(k), (0.0, False))[1] for k in trk]); hy = np.array([TH.get(uid(k), (0.0, False))[0] for k in trk]); hi = np.where(hk)[0]
        Ktr, Kte = kern([Fs['cortex'][:ntr][hi]], [Fs['cortex'][ntr:]]); zc, oof, lam = kr(Ktr, Kte, hy[hi]); del Ktr, Kte; torch.cuda.empty_cache()
        R['z_cx_te'] = zc; R['z_cx_troof'] = oof; R['lam_zcx'] = lam
        ht = np.array([TH.get(uid(k), (0.0, False))[0] for k in tek]); hok = np.array([TH.get(uid(k), (0.0, False))[1] for k in tek])
        msg.append(f'| ㉠ 값 r(head 정답) 피질 {np.corrcoef(zc[hok], ht[hok])[0, 1]:.3f} · 머리 {np.corrcoef(R["z_head_te"][hok], ht[hok])[0, 1]:.3f} | sd 피질 {zc.std():.3f} · 머리 {R["z_head_te"].std():.3f} · train 5겹 밖 피질 {oof.std():.3f} λ {lam}')
    np.savez(f'{a.out}/a22_{sub}.npz', **R); del Fs; torch.cuda.empty_cache()
    print(f'A22_READ {time.strftime("%H:%M:%S")} {sub} n_tr {len(mi)} n_te {int(ok_te.sum())} | ' + ' · '.join(msg), flush=True)
print('A22_READ_DONE', f'{time.time() - t0:.0f}s', flush=True)
