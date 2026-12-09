# G-19p 추출 (GPU, 학습 없음): P-10(얼림)으로 피험자 7명 train 1,300의 고정 ViT 몸통 x(프레임 · 토큰 평균 1,024, g13_feat.py와 같은 식)와
#  피험자 코드 z_s = Subject Projector 출력(z_B, FiLM 직전 256). **질의 물체 자신의 UID를 모든 피험자 Bank에서 가림**:
#   매칭 w_{k*} = 0(bank_idx — 혼합 A = Σ w U_s'가 모든 피험자에서 k*를 뺌) + Profile p의 k* 성분 = 0(ΔS 열)
#  Semantic 예측 범주(cls_pred)도 같이. → <out>/<sub>.npz (name, x, z, cls_pred), 결과는 "기존 P-10 조건부 개발 결과"
# 사용 (MinD-3D++ venv, 실행 위치 $W/MinD-3D): python g19p_extract.py --repo $W/MinD-3D --data_root $DR --ckpt <p10.pt> --out <dir>
import os, sys, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--bs', type=int, default=8); p.add_argument('--subs', default='')
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FR = list(range(2, 8)); SYN = ck['classes']
model = build_from_ckpt(ck, a.repo).cuda().eval(); assert model.bank_K == 1300, model.bank_K
ids = [l.strip() for l in open(os.path.join(a.data_root, 'annotations', 'core_train_list.txt')) if l.strip()]; assert len(ids) == 1300
_orig = model._bank
def _masked(pp, subj, bank_idx, sm=None):
    pv, info = _orig(pp, subj, bank_idx, sm); pv = pv.clone(); pv[torch.arange(pv.shape[0], device=pv.device), bank_idx] = 0; return pv, info
model._bank = _masked
for sub in (a.subs.split(',') if a.subs else SUBS):
    si = SUBS.index(sub); X, Zs, CP = [], [], []
    for i in range(0, len(ids), a.bs):
        ks = ids[i:i + a.bs]; x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in ks])).cuda()
        sj = torch.full((len(ks),), si, dtype=torch.long, device='cuda'); fi = torch.tensor(FR).expand(len(ks), -1).cuda(); bi = torch.arange(i, i + len(ks), device='cuda')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            X.append(model.encode_frames(x, sj).float().mean((1, 2)).cpu()); out = model(x, fi, sj, perceptive_override=None, sil=None, bank_idx=bi)
        Zs.append(out['z_B'].float().cpu()); CP.append((out['sem_clip'].float() @ model.prototypes.t().float()).argmax(-1).cpu())
    cp = torch.cat(CP).numpy(); acc = float(np.mean([SYN[c] == k.split('/')[0] for c, k in zip(cp, ids)]))
    np.savez(f'{a.out}/{sub}.npz', name=np.array(ids), x=torch.cat(X).numpy(), z=torch.cat(Zs).numpy(), cls_pred=np.array([SYN[c] for c in cp]))
    print(f'{sub}: x {torch.cat(X).shape} z {torch.cat(Zs).shape} 범주 정확도 {acc:.3f}', flush=True)
print('G19P_EXTRACT_DONE', flush=True)
