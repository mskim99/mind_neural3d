# G-16f 0단계 (12-09, 총괄 인계 · 사용자 확인 02:52): G-16d 연결이 생성 조건(토큰)에 닿는지 — 추론만, 피험자 1 test 104
#  ① 자기 형상 특징 f(그대로) ② gate = 0 ③ donor f = fMRI 예측 범주가 같은 다른 test 물체의 f(예측 범주 안 물체 순서에서 다음 것 순환, 1개뿐이면 제외)
#  기록: ‖gate ⊙ f‖ / ‖query 토큰‖ · 최종 조건 토큰 변화(①−② · ①−③, 같은 GT category 다른 물체 토큰 거리 평균으로 나눔 — P-6과 같은 자) · 1 − cos(GT 토큰, 프레임 0 DINOv2)
#  중단 기준: 토큰 변화 < 1 % → 1단계 생성 없이 종료
# 사용: python g16f_stage0.py --ckpt <g16d model_final_5090.pt> --out <dir> (실행 위치 $W/MinD-3D)
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser(); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True); p.add_argument('--bs', type=int, default=8); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; DR = f'{W}/data/fMRI-Shape'; FR = list(range(2, 8)); os.makedirs(a.out, exist_ok=True)
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); SUBS = ck['subs']; si = SUBS.index('sub-0001')
model = build_from_ckpt(ck, f'{W}/MinD-3D').cuda().eval(); assert model.g16v_mode, 'G-16d 체크포인트 아님'
ids = [l.strip() for l in open(f'{DR}/annotations/core_test_list.txt') if l.strip()]; U = [k.split('/')[1] for k in ids]; CAT = [k.split('/')[0] for k in ids]
orig_feat = model.g16v_feat; DON = {'f': None}
def run(mode):
    toks, fs, preds = [], [], []
    for i in range(0, len(ids), a.bs):
        ks = ids[i:i + a.bs]; x = torch.from_numpy(np.stack([np.load(f'{DR}/sub-0001/npy_data/{k}.npy').astype(np.float32)[FR] for k in ks])).cuda()
        fi = torch.tensor(FR).expand(len(ks), -1).cuda(); sb = torch.full((len(ks),), si, dtype=torch.long, device='cuda')
        if mode == 'donor': model.g16v_feat = lambda v, s, _i=i, _n=len(ks): DON['f'][_i:_i + _n].to(v.device)
        else: model.g16v_feat = orig_feat
        g0 = model.g16v_gate.data.clone()
        if mode == 'off': model.g16v_gate.data.zero_()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): out = model(x, fi, sb)
        model.g16v_gate.data.copy_(g0)
        toks.append(out['cond_tokens'].float().cpu()); fs.append(out['g16v_f'].float().cpu())
        preds.append(((out['sem_clip'].float() @ model.prototypes.t()).argmax(-1)).cpu())
    model.g16v_feat = orig_feat
    return torch.cat(toks), torch.cat(fs), torch.cat(preds).numpy()
T1, F1, P1 = run('self')
SYN = ck['classes']; pc = [SYN[i] for i in P1]
don = np.full(len(U), -1)
for c in set(pc):
    ii = [i for i in range(len(U)) if pc[i] == c]
    if len(ii) > 1:
        for t, i in enumerate(ii): don[i] = ii[(t + 1) % len(ii)]
DON['f'] = torch.stack([F1[j] if j >= 0 else F1[i] for i, j in enumerate(don)])
T2, _, _ = run('off'); T3, _, _ = run('donor')
gate = model.g16v_gate.detach().float().cpu(); q = model.query.detach().float().cpu()[0]   # [Q, dc]
gf = (gate * F1).norm(dim=-1); qn = q.norm(dim=-1).mean()
fl = lambda T: T.flatten(1)
same = [(i, j) for i in range(len(U)) for j in range(len(U)) if i != j and CAT[i] == CAT[j]]
scale = float(np.mean([(fl(T1)[i] - fl(T1)[j]).norm().item() for i, j in same]))
d12 = (fl(T1) - fl(T2)).norm(dim=1).numpy() / scale; ok3 = don >= 0; d13 = (fl(T1) - fl(T3)).norm(dim=1).numpy()[ok3] / scale
G = torch.stack([torch.from_numpy(np.load(f'{W}/data/shape_targets/dino/{u}.npy').astype(np.float32)) for u in U])
cos_err = lambda T: float((1 - torch.nn.functional.cosine_similarity(T, G, dim=-1)).mean())
R = {'gate_f_over_query': float(gf.mean() / qn), 'gate_abs_mean': float(gate.abs().mean()), 'tok_change_self_vs_off': float(d12.mean()), 'tok_change_self_vs_donor': float(d13.mean()),
     'n_donor': int(ok3.sum()), 'same_cat_scale': scale, 'one_minus_cos': {'self': cos_err(T1), 'off': cos_err(T2), 'donor': cos_err(T3)}, 'cls_acc': float(np.mean([pc[i] == CAT[i] for i in range(len(U))]))}
R['stop'] = bool(max(R['tok_change_self_vs_off'], R['tok_change_self_vs_donor']) < 0.01)
json.dump(R, open(f'{a.out}/stage0.json', 'w'), indent=1); np.save(f'{a.out}/donor_idx.npy', don)
torch.save({'T1': T1.half(), 'T2': T2.half(), 'T3': T3.half(), 'names': U}, f'{a.out}/stage0_tokens.pt')
print(json.dumps(R, ensure_ascii=False, indent=1)); print('G16F_STAGE0_DONE', flush=True)
