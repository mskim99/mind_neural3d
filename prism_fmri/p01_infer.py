# -*- coding: utf-8 -*-
# P01 ① 추론 (12-14 총괄 인계, 사용자 확인 16:43): Perceptive = "7명 중 누구와 비슷한가"로 피험자별 머리 7개 출력을 섞는 비중 — 학습 · 생성 없음
#  사례: ⓐ 4번(학습 안 한 피험자) · ⓑ 학습한 7명 각각(하나 빼기, 분석에서 자기 머리를 뺌). 9번(AP) · APAC 안 씀
#  사례 X마다 test 104 입력을 머리 k(0 ~ 6) 모두에 넣음 (공유 몸통 그대로, prism.py 안 고침 — subj 번호로 머리 고르기):
#   표준화 (가) 머리 k의 피험자 통계 feat_mu[k] · feat_sd[k] (= forward(subj = k) 그대로)
#         (나) X 자기 통계(X의 train 입력 ViT 토큰 평균 · 표준편차, 라벨 안 씀) — feat_mu · feat_sd 버퍼를 잠시 X 통계로 바꿔 끼움
#   출력: 범주 확률 = softmax(sem_clip · prototypes / 0.07) (모델 내부 식, prism.py:460) · CLIP 벡터 sem_clip · Appearance 머리 출력 app[:, 0](세밀함)
#  비중 입력 (물체 정체 안 씀): W1 입력마다 = test 입력 하나의 ViT 토큰(프레임 평균) z = (tok − feat_mu[k]) / feat_sd[k]의 제곱 평균 (대각 마할라노비스)
#   W2 사람마다 = X 입력 전체의 토큰 평균이 k 분포에서 얼마나 먼가: mean((μ_X − feat_mu[k])² / feat_sd[k]²) — (i) X train 입력 (ii) X test 입력
# 출력 <out>/p01_<X>.npz
# 사용 (실행 위치 $W/run): python p01_infer.py <repo> <data_root> <ckpt> <out>
import os, sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
REPO, DR, CK, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True); FRAMES = list(range(2, 8)); dev = 'cuda'
lst = lambda s: [l.strip() for l in open(os.path.join(DR, 'annotations', f'core_{s}_list.txt')) if l.strip()]
ck = torch.load(CK, map_location='cpu', weights_only=False); SUBS = ck['subs']; K = len(SUBS)
model = build_from_ckpt(ck, REPO).cuda().eval(); assert model.feat_norm
MU0, SD0 = model.feat_mu.clone(), model.feat_sd.clone(); PROTO = model.prototypes.float()
def load(sub, keys):
    return torch.from_numpy(np.stack([np.load(os.path.join(DR, sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys]))
@torch.no_grad()
def vit(sub, keys):   # ViT 토큰 (in_norm · calib 포함, feat_norm 전) — 프레임 평균 [N, 257, 1024] 과 (프레임 · 물체) 합 · 제곱합
    s1 = torch.zeros(257, 1024, device=dev, dtype=torch.float64); s2 = torch.zeros_like(s1); n = 0; per = []
    for i in range(0, len(keys), 8):
        x = load(sub, keys[i:i + 8]).to(dev); sv = torch.zeros(len(x), dtype=torch.long, device=dev)
        with torch.autocast('cuda', dtype=torch.bfloat16): t = model.encode_frames(x, sv).float()
        s1 += t.double().sum((0, 1)); s2 += (t.double() ** 2).sum((0, 1)); n += t.shape[0] * t.shape[1]; per.append(t.mean(1).cpu())
    mu = s1 / n; sd = (s2 / n - mu ** 2).clamp_min(0).sqrt()
    return torch.cat(per), mu.float(), sd.float()
@torch.no_grad()
def heads(sub, keys):
    P, C, A = [], [], []
    for k in range(K):
        pk, ck_, ak = [], [], []
        for i in range(0, len(keys), 8):
            x = load(sub, keys[i:i + 8]).to(dev); sv = torch.full((len(x),), k, dtype=torch.long, device=dev)
            with torch.autocast('cuda', dtype=torch.bfloat16): out = model(x, torch.tensor(FRAMES).expand(len(x), -1).to(dev), sv)
            c = out['sem_clip'].float(); pk.append(torch.softmax(c @ PROTO.t() / 0.07, -1).cpu()); ck_.append(c.cpu()); ak.append(out['app'][:, 0].float().cpu())
        P.append(torch.cat(pk)); C.append(torch.cat(ck_)); A.append(torch.cat(ak))
    return torch.stack(P).numpy(), torch.stack(C).numpy(), torch.stack(A).numpy()   # [K, N, …]
tek = lst('test'); trk = lst('train')
for X in SUBS + ['sub-0004']:
    if os.path.exists(f'{O}/p01_{X}.npz'): continue
    trx = [k for k in trk if os.path.exists(os.path.join(DR, X, 'npy_data', k + '.npy'))]
    _, mu_tr, sd_tr = vit(X, trx); tte, mu_te, sd_te = vit(X, tek)
    d1 = torch.stack([((tte.to(dev) - MU0[k]) / SD0[k]).pow(2).mean((1, 2)).cpu() for k in range(K)]).numpy()          # [K, 104]
    d2i = np.array([float(((mu_tr - MU0[k]) ** 2 / SD0[k] ** 2).mean()) for k in range(K)]); d2ii = np.array([float(((mu_te - MU0[k]) ** 2 / SD0[k] ** 2).mean()) for k in range(K)])
    Pa, Ca, Aa = heads(X, tek)                                   # (가) 머리 k 통계
    model.feat_mu.copy_(mu_tr.expand_as(model.feat_mu)); model.feat_sd.copy_(sd_tr.clamp_min(1e-6).expand_as(model.feat_sd))
    Pb, Cb, Ab = heads(X, tek)                                   # (나) X 자기 통계 (train 입력, 라벨 안 씀)
    model.feat_mu.copy_(MU0); model.feat_sd.copy_(SD0)
    # 확인: ⓑ 사례에서 X train 통계가 모델 버퍼 feat_mu[X]와 얼마나 같은가
    chk = float(torch.nn.functional.cosine_similarity(mu_tr.flatten(), MU0[SUBS.index(X)].flatten(), 0)) if X in SUBS else float('nan')
    np.savez(f'{O}/p01_{X}.npz', keys=np.array(tek), subs=np.array(SUBS), classes=np.array([str(c) for c in ck['classes']]), d1=d1, d2_train=d2i, d2_test=d2ii,
             prob_ga=Pa, clip_ga=Ca, app_ga=Aa, prob_na=Pb, clip_na=Cb, app_na=Ab, mu_chk=chk)
    print('P01_INFER', X, 'train', len(trx), '| d2_train', np.round(d2i, 3), '| mu cos(자기 버퍼)', round(chk, 4), flush=True)
print('P01_INFER_DONE', flush=True)
