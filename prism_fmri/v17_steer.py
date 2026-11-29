# -*- coding: utf-8 -*-
# 11-30 V-17: 5090이 준 H3 읽기 예측값(data/v17/h3_pred_s0N.json) → 조향 json (V-13 steer 형식, 쌍1 문장)
#  표준화는 V-13과 같음: z = (ŝ_PC1 − μ_OOF) / σ_OOF → α = k × clip(z, ±2), k = 0.5
#  예측 파일 키는 5090 쪽 이름이 조금 달라도 받도록 몇 가지를 찾음 — 못 찾으면 멈춤(추측으로 채우지 않음)
#   μ: oof_mu | mu | (oof.mu)   σ: oof_sd | sd | sigma | (oof.sd|sigma)   예측: pred | test | preds  {uid: ŝ 또는 [PC1, PC2] 또는 {PC1: …}}
# 사용: python v17_steer.py --pred data/v17/h3_pred_s01.json --base_prompt …/prompt_text.json --test_list …/core_test_list.txt --out …/steer_h3_s01.json
import json, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('pred', 'base_prompt', 'test_list', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--k', type=float, default=0.5)
p.add_argument('--plus', default='{an} with fine surface details and patterns'); p.add_argument('--minus', default='{an} with a smooth plain surface')
a = p.parse_args()
J = json.load(open(a.pred, encoding='utf-8'))
def pick(d, names):
    for n in names:
        if isinstance(d, dict) and n in d: return d[n]
    return None
oo = pick(J, ('oof', 'oof_stats', 'norm')) or {}
mu = pick(J, ('oof_mu', 'mu', 'mu_oof')); mu = pick(oo, ('mu', 'oof_mu', 'mean')) if mu is None else mu
sd = pick(J, ('oof_sd', 'sd', 'sigma', 'sd_oof', 'oof_sigma')); sd = pick(oo, ('sd', 'sigma', 'oof_sd', 'std')) if sd is None else sd
PR = pick(J, ('pred', 'test', 'preds', 'test_pred'))
if isinstance(mu, (list, tuple)): mu = mu[0]
if isinstance(sd, (list, tuple)): sd = sd[0]
assert mu is not None and sd is not None and PR is not None, f'키를 못 찾음: {list(J)[:20]}'
def pc1(v):
    if isinstance(v, dict): return float(pick(v, ('PC1', 'pc1', 's', 'pred')))
    if isinstance(v, (list, tuple)): return float(v[0])
    return float(v)
TE = [l.strip() for l in open(a.test_list) if l.strip()]; U = [k.split('/')[-1] for k in TE]
PR = {str(k).split('/')[-1]: pc1(v) for k, v in PR.items()}
miss = [u for u in U if u not in PR]; assert not miss, f'예측 없는 물체 {len(miss)}개: {miss[:5]}'
BASE = json.load(open(a.base_prompt, encoding='utf-8'))
s = np.array([PR[u] for u in U]); z = (s - float(mu)) / float(sd); out = {}
for u, v in zip(U, z):
    out[u] = {'plus': a.plus.format(an=BASE[u]), 'minus': a.minus.format(an=BASE[u]), 'alpha': round(a.k * float(np.clip(v, -2, 2)), 4), 'z': round(float(v), 4)}
json.dump(out, open(a.out, 'w'), indent=1)
al = np.array([v['alpha'] for v in out.values()])
print(f'V17_STEER {a.out} | μ {float(mu):.4f} σ {float(sd):.4f} | test ŝ σ {s.std():.3f} → z σ {z.std():.3f} | α {al.min():.2f} ~ {al.max():.2f} · 평균 |α| {np.abs(al).mean():.3f} · |α|>0.3 {(np.abs(al) > 0.3).sum()}개 · 끝 {(np.abs(al) >= a.k * 2 - 1e-9).sum()}개', flush=True)
