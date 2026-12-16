# P-12 (12-11 총괄 인계, 사용자 확인 01:12): 새 피험자 무적응 기본값 — 머리(Semantic) {피험자 1, 7명 평균} × Perceptive {1번, 항등, 7명 FiLM 평균}
#  P-10 모델(피험자별: feat_norm 통계 · Semantic 머리(sem_pool · sem_clip_proj · sem_blk · sem_tok) · Bank · 고르기 Bank / 공유: FiLM · Subject Projector · 디코더)
#  질의 한 건만 씀(다른 물체 fMRI · 정답 안 씀). 피험자 s "머리" = subj = s로 앞부분을 돌린 출력
#  머리 7명 평균: 범주 점수(sem_clip · 텍스트 프로토타입 cos, 13범주 같은 순서)를 균등 평균 → 범주 · 문장. 디코더 Semantic 특징 = 7개 sem_feat 균등 평균
#  P 7명 평균: 학습자 s마다 자기 Bank · ΔS · 피험자 코드로 z_B → FiLM(γ, β), 7개 균등 평균. 고르기(Match to Bank) 입력 = 그 조건 머리의 Semantic 출력(머리 1 → 1번 sem_vec, 머리 평균 → 평균 sem_vec)
#  Appearance α(Statistic Regressor) · 밝기는 AB-3p와 같게: 1번 머리 app → components(head1 · headavg 둘 다 같은 app)
#  조건 토큰: keep(머리 1 · P 1 = AB-3p keep 확인용) · noP(머리 1 · 항등 = AB-3p noP 확인용) · A(머리 1 · P 평균) · B(머리 평균 · 항등) · C(머리 평균 · P 평균)
# 사용: python p12_infer.py --ckpt <P-10> --data_root <fMRI-Shape> --repo <MinD-3D> --fmri_sub sub-0009 --list <목록> --out <폴더> [--n 0] [--check 0|1]
#  --check 1 (⓪): 토큰 저장 없이 조건 사이 거리와 반복 실행 오차(같은 입력, 배치 크기만 다르게)만 → <out>/<fmri_sub>_p12_check.json
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
p.add_argument('--repo', required=True); p.add_argument('--data_root', required=True); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True)
p.add_argument('--fmri_sub', required=True); p.add_argument('--list', required=True); p.add_argument('--n', type=int, default=0); p.add_argument('--bs', type=int, default=8); p.add_argument('--check', type=int, default=0)
a = p.parse_args()
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; SYN = ck['classes']; FR = list(range(2, 8)); S = len(SUBS)
model = build_from_ckpt(ck, a.repo).cuda().eval()
assert model.mem == 'branch' and not model.v_patch and model.bank_K and getattr(model, 'match_in', '') == 'sem' and not getattr(model, 'g16v_mode', False) and model.n_views == 1 and not model.v_res and not hasattr(model, 'rw')
ids = [l.strip() for l in open(a.list) if l.strip()]; ids = ids[:a.n] if a.n else ids
def load(ks): return torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, a.fmri_sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in ks])).cuda()
def fwd(x, s, mo=None):
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        return model(x, torch.tensor(FR).expand(len(x), -1).cuda(), torch.full((len(x),), s, dtype=torch.long, device='cuda'), match_override=mo)
def film(h):   # forward와 같은 식(autocast 안)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        g, b = model.film(h).chunk(2, -1)
    return g, b
def decode(sem_feat, gb=None):   # forward의 mem == 'branch' 부분 그대로 (V 메모리 없음 · 영역 가중 없음)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        ms = model.drop(sem_feat + model.type_emb[0])
        if gb is not None: g, b = gb; ms = ms * (1 + g[:, None]) + b[:, None]
        x = model.query.expand(len(sem_feat), -1, -1)
        for l in model.dec: x = l(x, ms, None, None)
        return model.tok_out(x)
def run_batch(x):
    A = [fwd(x, s) for s in range(S)]
    sv1 = A[0]['sem_vec'].float(); sva = torch.stack([o['sem_vec'].float() for o in A]).mean(0)
    sf1 = A[0]['sem_feat']; sfa = torch.stack([o['sem_feat'].float() for o in A]).mean(0).to(sf1.dtype)
    G1 = [film(fwd(x, s, sv1)['z_B']) for s in range(S)]; Ga = [film(fwd(x, s, sva)['z_B']) for s in range(S)]
    avg = lambda G: (torch.stack([g for g, _ in G]).float().mean(0), torch.stack([b for _, b in G]).float().mean(0))
    T = {'keep': decode(sf1, film(A[0]['z_B'])), 'noP': decode(sf1), 'A': decode(sf1, avg(G1)), 'B': decode(sfa), 'C': decode(sfa, avg(Ga))}
    T['keep_fwd'] = A[0]['cond_tokens']                                       # 모델 forward 그대로(확인: keep과 같아야 함)
    sc = torch.stack([(o['sem_clip'].float() @ model.prototypes.t().float()) for o in A])   # [S, B, 13]
    info = {'sc1': sc[0].cpu(), 'sca': sc.mean(0).cpu(), 'app': A[0]['app'].float().cpu() if 'app' in A[0] else None, 'sv1': sv1.cpu(), 'sva': sva.cpu(),
            'gb_nat': [torch.cat(film(o['z_B']), -1).float().cpu() for o in A]}
    return T, info
flat = lambda t: t.float().flatten(1)
def cosd(u, v): return (1 - torch.nn.functional.cosine_similarity(flat(u), flat(v), dim=-1)).cpu()
if a.check:   # ⓪ 전달 경로: 조건 사이 토큰 거리 vs 반복 실행 오차(배치 크기 8 대 5로 같은 입력)
    R = {k: [] for k in ('rep_keep', 'keep_vs_fwd', 'keep_vs_noP', 'keep_vs_A', 'noP_vs_A', 'B_vs_C', 'noP_vs_B', 'obj_ref')}; G = {'gb_spread': [], 'gb_norm': []}
    T8 = {}
    for i in range(0, len(ids), 8):
        ks = ids[i:i + 8]; T, info = run_batch(load(ks))
        for k in ('keep', 'noP', 'A', 'B', 'C', 'keep_fwd'): T8.setdefault(k, []).append(T[k].float().cpu())
        gb = torch.stack(info['gb_nat']); G['gb_spread'].append((gb - gb.mean(0)).norm(dim=-1).mean(0)); G['gb_norm'].append(gb.mean(0).norm(dim=-1))
    T8 = {k: torch.cat(v) for k, v in T8.items()}
    T5 = []
    for i in range(0, len(ids), 5): T5.append(run_batch(load(ids[i:i + 5]))[0]['keep'].float().cpu())
    T5 = torch.cat(T5)
    R['rep_keep'] = cosd(T8['keep'], T5); R['keep_vs_fwd'] = cosd(T8['keep'], T8['keep_fwd']); R['keep_vs_noP'] = cosd(T8['keep'], T8['noP']); R['keep_vs_A'] = cosd(T8['keep'], T8['A'])
    R['noP_vs_A'] = cosd(T8['noP'], T8['A']); R['B_vs_C'] = cosd(T8['B'], T8['C']); R['noP_vs_B'] = cosd(T8['noP'], T8['B'])
    cat = [k.split('/')[0] for k in ids]; ref = []
    for i in range(len(ids)):
        j = [jj for jj in range(len(ids)) if jj != i and cat[jj] == cat[i]]
        if j: ref.append(float(cosd(T8['keep'][[i] * len(j)], T8['keep'][j]).mean()))
    R['obj_ref'] = torch.tensor(ref)
    out = {k: {'mean': float(v.mean()), 'median': float(v.median()), 'max': float(v.max()), 'n': int(len(v))} for k, v in R.items()}
    out['film_gb'] = {'7명 간 퍼짐(평균 거리)': float(torch.cat(G['gb_spread']).mean()), '평균 크기': float(torch.cat(G['gb_norm']).mean())}
    os.makedirs(a.out, exist_ok=True); json.dump(out, open(f'{a.out}/{a.fmri_sub}_p12_check.json', 'w'), ensure_ascii=False, indent=1)
    for k, v in out.items(): print('P12_CHECK', k, v, flush=True)
    print('P12_CHECK_DONE', flush=True); sys.exit(0)
od = f'{a.out}/{a.fmri_sub}_p12'
for c in ('keep', 'noP', 'A', 'B', 'C'): os.makedirs(f'{od}/{c}/tokens', exist_ok=True)
comp = {k: [] for k in ('sc1', 'sca', 'app', 'sv1', 'sva')}; mx = 0.0
for i in range(0, len(ids), a.bs):
    ks = ids[i:i + a.bs]; T, info = run_batch(load(ks))
    mx = max(mx, float((T['keep'].float() - T['keep_fwd'].float()).abs().max()))
    for c in ('keep', 'noP', 'A', 'B', 'C'):
        for j, k in enumerate(ks): np.save(f'{od}/{c}/tokens/{k.split("/")[1]}.npy', T[c][j].float().half().cpu().numpy())
    for k in comp: comp[k].append(info[k])
C_ = {k: torch.cat(v).numpy() for k, v in comp.items() if v and v[0] is not None}
cls = np.array([SYN.index(k.split('/')[0]) if k.split('/')[0] in SYN else -1 for k in ids]); kn = cls >= 0
for hd, sc, sv in (('head1', C_['sc1'], C_['sv1']), ('headavg', C_['sca'], C_['sva'])):
    os.makedirs(f'{od}/{hd}', exist_ok=True)
    np.savez(f'{od}/{hd}/components.npz', name=np.array(ids), cls=cls, classes=np.array(SYN), cls_score=sc, cls_pred=sc.argmax(-1), app=C_['app'], sem=sv)
    print(f'P12 {a.fmri_sub} {hd}: {len(ids)} 물체, 범주 정확도 {float((sc.argmax(-1)[kn] == cls[kn]).mean()):.3f} (13범주 안 {int(kn.sum())}개)', flush=True)
print(f'P12 keep 재구성 대 forward 최대 차 {mx:.2e} | 범주 일치 head1 대 headavg {float((C_["sc1"].argmax(-1) == C_["sca"].argmax(-1)).mean()):.3f}', flush=True)
print('P12_INFER_DONE', flush=True)
