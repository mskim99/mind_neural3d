# P-15 ⓪ (12-11 총괄 인계, 사용자 확인 14:17): Perceptive ΔS "나" 쪽을 지금 입력(A)으로 바꾸면 무엇이 섞이나 — 학습 · 생성 없음
#  GPU 짧게: 7명 train 1,300 + test 104의 hc(지금 입력 Perceptive → bank_cur) · hm(고르기 입력 → match_cur)을 뽑고 Bank와 함께 저장
#  + 토큰(참고): test 104 × 7명, ΔS를 A − B로 바꿔 넣은 forward(perceptive_override = p_AB) vs 그대로 · P 끔 · 같은 범주 다른 물체
#  B − B(지금, prism.py _bank): w = softmax(r/τ), r = cn(hm)·cn(match_h[s])ᵀ (train 물체는 자기 물체 w = 0), A_s' = wᵀU_s', 나 = A_s·U_sᵀ, 남 = 6명 평균 A_s'·U_s'ᵀ, p = 나 − 남
#  A − B: 나 = cn(hc)·U_sᵀ (지금 입력과 자기 Bank 1,300의 Pearson 상관 = S-3 고르기 점수 r과 같은 계산), p_AB = 나_A − 남(B), E = 나_A − 나_B
# 사용: python p15_feat.py <ckpt> <data_root> <repo> <out>
import os, sys, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
CK, DR, REPO, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True)
ck = torch.load(CK, map_location='cpu', weights_only=False); SUBS = ck['subs']; SYN = ck['classes']; FR = list(range(2, 8)); S = len(SUBS)
model = build_from_ckpt(ck, REPO).cuda().eval()
assert model.bank_K == 1300 and getattr(model, 'match_in', '') == 'sem' and getattr(model, 'bank_in', 'perc') == 'perc' and bool(model.bank_ok.all()) and bool(model.match_ok.all())
TR = [l.strip() for l in open(f'{DR}/annotations/core_train_list.txt') if l.strip()]; TE = [l.strip() for l in open(f'{DR}/annotations/core_test_list.txt') if l.strip()]
cn = lambda x: F.normalize(x - x.mean(-1, keepdim=True), dim=-1)
U = cn(model.bank_h.float()); Um = cn(model.match_h.float()); tau = float(model.bank_t.exp().clamp(0.01, 1.0)) if hasattr(model, 'bank_t') else None
np.savez(f'{O}/bank.npz', U=U.cpu().numpy().astype(np.float32), Um=Um.cpu().numpy().astype(np.float32), tau=np.float32(tau if tau else 1.0), subs=np.array(SUBS), train=np.array(TR))
print('P15 τ', tau, 'U', tuple(U.shape), 'Um', tuple(Um.shape), flush=True)
def load(s, ks): return torch.from_numpy(np.stack([np.load(f'{DR}/{s}/npy_data/{k}.npy').astype(np.float32)[FR] for k in ks])).cuda()
def profiles(hc, hm, si, own=None):   # → 나_B [B,K], 남 [B,K], 나_A [B,K], w [B,K]
    q = cn(hc.float()); qm = cn(hm.float()); B = len(q)
    r = qm @ Um[si].t(); lg = r / tau if tau else r
    if own is not None: lg = lg.masked_fill(F.one_hot(own, 1300).bool(), float('-inf'))
    w = torch.softmax(lg, -1); A = torch.einsum('bk,skd->bsd', w, U); Sv = torch.einsum('bsd,skd->bsk', A, U)
    mine = Sv[:, si]; oth = (Sv.sum(1) - mine) / (S - 1); mineA = q @ U[si].t()
    return mine, oth, mineA, w
TOK = {k: [] for k in ('d_AB', 'd_noP', 'd_AB_noP', 'obj_ref', 'rep')}
for si, s in enumerate(SUBS):
    R = {}
    for sp, L in (('train', TR), ('test', TE)):
        hc_, hm_, mB, oT, mA, wE = [], [], [], [], [], []
        for i in range(0, len(L), 16):
            ks = L[i:i + 16]; x = load(s, ks); fi = torch.tensor(FR).expand(len(x), -1).cuda(); sj = torch.full((len(x),), si, dtype=torch.long, device='cuda')
            with torch.no_grad():
                with torch.autocast('cuda', dtype=torch.bfloat16): o = model(x, fi, sj, bank_init=True)
                hc, hm = o['bank_cur'].float(), o['match_cur'].float()
                own = torch.tensor([i + j for j in range(len(ks))], device='cuda') if sp == 'train' else None
                a, b, c, w = profiles(hc, hm, si, own)
            hc_.append(hc.cpu()); hm_.append(hm.cpu()); mB.append(a.cpu()); oT.append(b.cpu()); mA.append(c.cpu()); wE.append((-(w * torch.log(w.clamp_min(1e-30))).sum(-1)).cpu())
        cat = lambda v: torch.cat(v).numpy().astype(np.float32)
        R[sp] = dict(mineB=cat(mB), oth=cat(oT), mineA=cat(mA), w_ent=cat(wE))
        print(f'P15_FEAT {s} {sp} {len(L)} | ‖나_B‖ {float(np.linalg.norm(R[sp]["mineB"], axis=1).mean()):.3f} · ‖나_A‖ {float(np.linalg.norm(R[sp]["mineA"], axis=1).mean()):.3f} · ‖남‖ {float(np.linalg.norm(R[sp]["oth"], axis=1).mean()):.3f}', flush=True)
    np.savez(f'{O}/{s}.npz', **{f'{sp}_{k}': v for sp in R for k, v in R[sp].items()})
    # 토큰(참고): test 104, p_AB로 바꿔 넣기
    T = {'keep': [], 'AB': [], 'noP': [], 'keep5': []}; MX = []
    for bs, key in ((8, None), (5, 'keep5')):
        for i in range(0, len(TE), bs):
            ks = TE[i:i + bs]; x = load(s, ks); fi = torch.tensor(FR).expand(len(x), -1).cuda(); sj = torch.full((len(x),), si, dtype=torch.long, device='cuda')
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                o = model(x, fi, sj)
                if key: T[key].append(o['cond_tokens'].float().cpu()); continue
                pAB = torch.from_numpy(R['test']['mineA'][i:i + bs] - R['test']['oth'][i:i + bs]).cuda()
                MX.append(float((o['bank_p'].float().cpu() - torch.from_numpy(R['test']['mineB'][i:i + bs] - R['test']['oth'][i:i + bs])).abs().max()))   # 내 B − B 재구성 = 모델 bank_p 확인
                oA = model(x, fi, sj, perceptive_override=pAB)
                ms = model.drop(o['sem_feat'] + model.type_emb[0]); q = model.query.expand(len(x), -1, -1)
                for l in model.dec: q = l(q, ms, None, None)
                T['keep'].append(o['cond_tokens'].float().cpu()); T['AB'].append(oA['cond_tokens'].float().cpu()); T['noP'].append(model.tok_out(q).float().cpu())
    T = {k: torch.cat(v).flatten(1) for k, v in T.items()}
    d = lambda u, v: (1 - F.cosine_similarity(u, v, dim=-1)).numpy()
    TOK['d_AB'].append(d(T['keep'], T['AB'])); TOK['d_noP'].append(d(T['keep'], T['noP'])); TOK['d_AB_noP'].append(d(T['AB'], T['noP'])); TOK['rep'].append(d(T['keep'], T['keep5']))
    cats = [k.split('/')[0] for k in TE]
    TOK['obj_ref'].append(np.array([float(np.mean([d(T['keep'][i:i + 1], T['keep'][j:j + 1])[0] for j in range(len(TE)) if j != i and cats[j] == cats[i]])) for i in range(len(TE))]))
    print(f'P15_TOK {s} | 1−cos 그대로↔A−B {TOK["d_AB"][-1].mean():.5f} · 그대로↔P끔 {TOK["d_noP"][-1].mean():.5f} · 반복 {TOK["rep"][-1].mean():.6f} · 같은 범주 다른 물체 {TOK["obj_ref"][-1].mean():.4f} | B − B 재구성 최대 차 {max(MX):.2e}', flush=True)
np.savez(f'{O}/tokens.npz', **{k: np.stack(v) for k, v in TOK.items()})
print('P15_FEAT_DONE', flush=True)
