# 12-03 A-9: 디테일 정답(Statistic / Detail Regressor 정답)의 category 평균을 빼지 않으면 — 정답 다시 만들기 + Detail Regressor만 다시 학습 + 읽기 표
#  ① 정답 (prep_app_target.py와 같은 필터 통계 tex_ob 12개 · 같은 PCA 2차원): 표준화만 category별 → 학습 물체 1,300개 전체 평균 · 표준편차
#     첫 성분 부호 = 고주파 에너지(v5 band_hi, category 평균 빼지 않음)와의 train 상관이 양수. PCA · 평균 · 표준편차는 train만
#  ② 특징: 최종 인코더 S-3 고정, 피험자 한 명(기본 sub-0001)의 train · test fMRI → AppHead 입력(Variational 갈래 384의 프레임 평균 [257, 384]) 그대로 꺼냄 (fp32, 학습 때와 같음)
#  ③ AppHead(prism.AppHead, 구조 그대로 · 출력층 0 초기화)를 새로 학습: AdamW lr 1e-4 · betas (0.9, 0.95) · wd 0.01 · 배치 8 · warmup → cosine (train_prism.py와 같은 설정)
#     스텝 수 = S-3 학습에서 이 피험자 head가 본 표본 수와 같게 (2만 스텝 × 배치 8 / 7명 ≈ 22,857표본 → 2,857스텝, warmup 500 × 같은 비율 = 71)
#     정답 두 가지로 같은 절차: global(이번 정답) · cat(지금 정답 = 절차 확인용, S-3 head와 읽기가 비슷해야 절차가 맞음)
#  ④ 읽기 표: test r(ŝ₁, s₁) 전체 / category 안(정답 category · 예측 category, 범주 안 순열 2,000번 한쪽 p) — S-3 head 그대로 · 절차 확인 · 새 head
# 출력 <out>/app_target_global.npz (prep_app_target.py와 같은 키) · comp_{train,test}_{global,cat,s3}.npz (name · app) · a9_read.json
# 사용 (MinD-3D++ venv, 실행 위치 $W/run): python a9_app.py --repo $W/MinD-3D --data_root $DR --ckpt <S-3> --v9 … --v5 … --tgt_old $TGT/app_target.npz --prompt <test prompt_text.json> --out $W/prism_a9
import os, sys, json, math, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt, AppHead
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'v9', 'v5', 'tgt_old', 'prompt', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--sub', default='sub-0001'); p.add_argument('--steps', type=int, default=2857); p.add_argument('--warmup', type=int, default=71)
p.add_argument('--bs', type=int, default=8); p.add_argument('--lr', type=float, default=1e-4); p.add_argument('--wd', type=float, default=0.01); p.add_argument('--seed', type=int, default=0)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
cat = lambda k: k.split('/')[0]; uid = lambda k: str(k).split('/')[-1]

# ① 정답 (전체 표준화)
Z9 = np.load(a.v9); Z5 = np.load(a.v5); K9 = {str(k): i for i, k in enumerate(Z9['keys'])}; K5 = {str(k): i for i, k in enumerate(Z5['keys'])}
ok = set(K9) & set(K5); TR = [k for k in lst('train') if k in ok]; ALL = lst('train') + lst('test')
T_all = Z9['tex_ob'].astype(np.float64); ttr = T_all[[K9[k] for k in TR]]
mt = ttr.mean(0); rt = ttr - mt; sdt = rt.std(0); _, St, Vt = np.linalg.svd(rt / sdt, full_matrices=False)
pc = lambda X: ((X - mt) / sdt) @ Vt[:2].T
ptr = pc(ttr); mp = ptr.mean(0)
BH = Z5['feat'][:, list(Z5['names']).index('band_hi')].astype(np.float64); bh = np.array([BH[K5[k]] for k in TR])
sgn = np.sign(np.corrcoef(ptr[:, 0], bh)[0, 1]); Vt[0] *= sgn; ptr[:, 0] *= sgn; mp[0] *= sgn
sdp = (ptr - mp).std(0)
app = np.zeros((len(ALL), 2), np.float32); okv = np.zeros(len(ALL), bool)
for i, k in enumerate(ALL):
    if k in K9: app[i] = (pc(T_all[K9[k]][None])[0] - mp) / sdp; okv[i] = True
np.savez(f'{a.out}/app_target_global.npz', keys=np.array(ALL), app=app, ok=okv, Vt=Vt[:2], sdt=sdt, sdp=sdp, mt=mt, mp=mp)
O = np.load(a.tgt_old); OLD = {uid(k): (O['app'][i].astype(np.float64), bool(O['ok'][i])) for i, k in enumerate(O['keys'])}
NEW = {uid(k): (app[i].astype(np.float64), bool(okv[i])) for i, k in enumerate(ALL)}
ntr = len(TR); trk = [k for k in ALL[:len(lst('train'))] if k in K9]
cats = sorted({cat(k) for k in TR}); nt = np.array([NEW[uid(k)][0] for k in TR])
r2cat = lambda x, c: 1 - sum(((x[c == q] - x[c == q].mean(0)) ** 2).sum() for q in set(c)) / ((x - x.mean(0)) ** 2).sum()
ctr = np.array([cat(k) for k in TR])
R = {'target': {'explained_var_top3': np.round(St ** 2 / (St ** 2).sum(), 3)[:3].tolist(), 'n_ok': int(okv.sum()), 'sign': int(sgn),
                'r_s1_bandhi_train': round(float(np.corrcoef(nt[:, 0], bh)[0, 1]), 4),
                'cat_share_s1_train_new': round(float(r2cat(nt[:, 0], ctr)), 4),
                'cat_share_s1_train_old': round(float(r2cat(np.array([OLD[uid(k)][0][0] for k in TR]), ctr)), 4),
                'r_new_old_s1_train': round(float(np.corrcoef(nt[:, 0], [OLD[uid(k)][0][0] for k in TR])[0, 1]), 4),
                'r_new_old_s2_train': round(float(np.corrcoef(nt[:, 1], [OLD[uid(k)][0][1] for k in TR])[0, 1]), 4),
                'cat_mean_s1_new': {c: round(float(nt[ctr == c, 0].mean()), 3) for c in cats}}}
print('A9_TARGET', json.dumps(R['target'], ensure_ascii=False), flush=True)

# ② 특징 (S-3 고정)
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); SUBS = ck['subs']; si = SUBS.index(a.sub); FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval(); assert model.app_head and model.app_in == 'v', 'S-3 (app_in v) 체크포인트가 아님'
CAP = {}
h = model.app[si].register_forward_pre_hook(lambda m, inp: CAP.__setitem__('x', inp[0].detach().float().cpu()))
def feats(ids):
    X, A = [], []
    for i in range(0, len(ids), 8):
        ks = ids[i:i + 8]
        x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, a.sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in ks])).cuda()
        fi = torch.tensor(FRAMES).expand(len(ks), -1).cuda()
        with torch.no_grad(): out = model(x, fi, torch.full((len(ks),), si, dtype=torch.long, device='cuda'))
        X.append(CAP['x']); A.append(out['app'].float().cpu())
    return torch.cat(X), torch.cat(A).numpy()
IDTR = [k for k in lst('train') if os.path.exists(os.path.join(a.data_root, a.sub, 'npy_data', k + '.npy'))]; IDTE = lst('test')
Xtr, Atr_s3 = feats(IDTR); Xte, Ate_s3 = feats(IDTE); h.remove()
print(f'A9_FEAT train {tuple(Xtr.shape)} test {tuple(Xte.shape)}', flush=True)
del model; torch.cuda.empty_cache()

# ③ AppHead 새로 학습 (정답 global · cat)
def train(TG, tag):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    y = torch.tensor(np.array([TG.get(uid(k), (np.zeros(2), False))[0] for k in IDTR]), dtype=torch.float32)
    m = torch.tensor([TG.get(uid(k), (None, False))[1] for k in IDTR], dtype=torch.float32)
    hd = AppHead(Xtr.shape[-1]).cuda().train()
    opt = torch.optim.AdamW(hd.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    Xg = Xtr.cuda(); yg = y.cuda(); mg = m.cuda(); perm = []; L = []
    for s in range(a.steps):
        if len(perm) < a.bs: perm += rng.permutation(len(IDTR)).tolist()
        b = perm[:a.bs]; perm = perm[a.bs:]
        o = hd(Xg[b]); mm = mg[b][:, None]; loss = ((o - yg[b]) ** 2 * mm).sum() / (mm.sum() * 2).clamp_min(1)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); L.append(float(loss))
        if (s + 1) % 500 == 0 or s + 1 == a.steps: print(f'A9_TRAIN {tag} {s + 1}/{a.steps} loss(최근 200) {np.mean(L[-200:]):.4f}', flush=True)
    hd.eval()
    with torch.no_grad(): ptr_ = hd(Xg).cpu().numpy(); pte_ = hd(Xte.cuda()).cpu().numpy()
    torch.save(hd.state_dict(), f'{a.out}/apphead_{tag}.pt'); return ptr_, pte_
PRED = {'s3': (Atr_s3, Ate_s3), 'cat': train(OLD, 'cat'), 'global': train(NEW, 'global')}
for t, (ptr_, pte_) in PRED.items():
    np.savez(f'{a.out}/comp_train_{t}.npz', name=np.array(IDTR), app=ptr_.astype(np.float32)); np.savez(f'{a.out}/comp_test_{t}.npz', name=np.array(IDTE), app=pte_.astype(np.float32))

# ④ 읽기 표 (test)
P = json.load(open(a.prompt, encoding='utf-8')); import re
Ct = np.array([cat(k) for k in IDTE]); Cp = np.array([re.sub(r'^(a|an) ', '', P[uid(k)].strip()) for k in IDTE])
rng = np.random.default_rng(0)
def within(x, y, c):
    G = [np.where(c == q)[0] for q in sorted(set(c))]
    def cen(v):
        v = v.astype(float).copy()
        for g in G: v[g] -= v[g].mean()
        return v
    xa, ya = cen(x), cen(y); r = float(np.corrcoef(xa, ya)[0, 1]); nul = []
    for _ in range(2000):
        yy = ya.copy()
        for g in G: yy[g] = ya[rng.permutation(g)]
        nul.append(np.corrcoef(xa, yy)[0, 1])
    return [round(r, 3), round(float((1 + (np.array(nul) >= r).sum()) / 2001), 4)]
def table(pte_, TG):
    okm = np.array([TG.get(uid(k), (None, False))[1] for k in IDTE]); s = np.array([TG.get(uid(k), (np.zeros(2), False))[0] for k in IDTE])
    o = {}
    for d in (0, 1):
        x, y = pte_[okm, d], s[okm, d]
        o[f's{d + 1}'] = {'r_total': round(float(np.corrcoef(x, y)[0, 1]), 3), 'within_gt_cat': within(x, y, Ct[okm]), 'within_pred_cat': within(x, y, Cp[okm]),
                          'cat_share_target': round(float(r2cat(y, Ct[okm])), 3), 'cat_share_pred': round(float(r2cat(x, Ct[okm])), 3)}
    return o
R['read'] = {'s3_head_vs_cat_target': table(PRED['s3'][1], OLD), 'retrained_cat_vs_cat_target': table(PRED['cat'][1], OLD),
             'new_global_vs_global_target': table(PRED['global'][1], NEW), 'new_global_vs_cat_target': table(PRED['global'][1], OLD)}
R['setup'] = {'sub': a.sub, 'n_train': len(IDTR), 'n_test': len(IDTE), 'steps': a.steps, 'warmup': a.warmup, 'bs': a.bs, 'lr': a.lr, 'wd': a.wd, 'pred_cat_acc_test': round(float((Ct == Cp).mean()), 3)}
json.dump(R, open(f'{a.out}/a9_read.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('A9_READ', json.dumps(R['read'], ensure_ascii=False), flush=True)
