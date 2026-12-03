# 12-03 A-7 (받은 문서 Appearance 방식 확인): Prototype weighting → 외형 단계 임베딩 보간 가중 w = π⁺ − π⁻
#  정답 s = Statistic Regressor 정답(app_target.npz app [N, 2], 지금 Detail Regressor 정답 그대로), 예측 ŝ = components.npz app [N, 2]
#  원형: 학습 물체 정답 s를 첫 성분 부호로 G⁺(s₁ > 0, 세부 많음) · G⁻로 나눠 벡터 평균 μ⁺ · μ⁻
#  π± = softmax(−‖ŝ − μ±‖² / τ) → w = π⁺ − π⁻ = tanh((‖ŝ − μ⁻‖² − ‖ŝ − μ⁺‖²) / (2τ))
#  τ: 학습 물체의 fMRI 예측 ŝ로만 — |w|의 중앙값이 0.5가 되는 값 (test는 보지 않음)
#  문장(문서 예시 그대로): c⁺ = "a highly detailed, intricately textured {category}", c⁻ = "a smooth, plain {category}", category = 예측 범주(prompt_text의 "a {범주}")
# 출력 <out>/mix_{fmri,gt,neutral}.json ({이름: {plus, minus, w}}) + a7_stats.json
# 사용: python a7_mix_json.py --test_comp … --train_comp … --tgt app_target.npz --prompt prompt_text.json --steer steer.json --out <폴더>
import os, re, json, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('test_comp', 'train_comp', 'tgt', 'prompt', 'steer', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--target_med', type=float, default=0.5)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
uid = lambda x: str(x).split('/')[-1]
T = np.load(a.tgt); S = {uid(k): (T['app'][i].astype(np.float64), bool(T['ok'][i])) for i, k in enumerate(T['keys'])}
Ctr = np.load(a.train_comp); Cte = np.load(a.test_comp)
tr = [(uid(n), Ctr['app'][i].astype(np.float64)) for i, n in enumerate(Ctr['name'])]
s_tr = np.array([S[u][0] for u, _ in tr if u in S and S[u][1]]); g = s_tr[:, 0] > 0
mu_p, mu_m = s_tr[g].mean(0), s_tr[~g].mean(0)
def wfun(x, tau): x = np.atleast_2d(x); return np.tanh((((x - mu_m) ** 2).sum(1) - ((x - mu_p) ** 2).sum(1)) / (2 * tau))
sh_tr = np.array([v for _, v in tr])
lo, hi = 1e-4, 1e4                                      # |w| 중앙값은 τ에 대해 줄어듦 → 로그 이분법
for _ in range(200):
    mid = np.sqrt(lo * hi); m = np.median(np.abs(wfun(sh_tr, mid)))
    lo, hi = (mid, hi) if m > a.target_med else (lo, mid)
tau = float(np.sqrt(lo * hi))
P = json.load(open(a.prompt, encoding='utf-8')); ST = json.load(open(a.steer, encoding='utf-8'))
cat = lambda u: re.sub(r'^(a|an) ', '', P[u].strip())
names = [uid(n) for n in Cte['name']]; sh_te = Cte['app'].astype(np.float64)
w_f = wfun(sh_te, tau)
ok_te = np.array([n in S and S[n][1] for n in names]); s_te = np.array([S[n][0] if n in S else [np.nan, np.nan] for n in names])
w_g = np.where(ok_te, wfun(np.nan_to_num(s_te), tau), 0.0)
al = np.array([ST[n]['alpha'] if n in ST else np.nan for n in names])
def dump(tag, w):
    out = {n: {'plus': f'a highly detailed, intricately textured {cat(n)}', 'minus': f'a smooth, plain {cat(n)}', 'w': round(float(x), 5)} for n, x in zip(names, w) if n in P}
    json.dump(out, open(f'{a.out}/mix_{tag}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); return len(out)
n = {t: dump(t, w) for t, w in (('fmri', w_f), ('gt', w_g), ('neutral', np.zeros(len(names))))}
r = lambda x, y: round(float(np.corrcoef(x, y)[0, 1]), 4)
q = lambda x: [round(float(v), 3) for v in np.quantile(x, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])]
m = np.isfinite(al)
R = {'tau': tau, 'mu_plus': mu_p.round(4).tolist(), 'mu_minus': mu_m.round(4).tolist(), 'n_train_target': int(len(s_tr)), 'n_Gplus': int(g.sum()), 'n_train_pred': len(tr),
     'train_absw_median': round(float(np.median(np.abs(wfun(sh_tr, tau)))), 4),
     'test': {'n': len(names), 'n_json': n, 'r_wf_shat1': r(w_f, sh_te[:, 0]), 'r_wf_alpha': r(w_f[m], al[m]), 'r_wf_shat2': r(w_f, sh_te[:, 1]),
              'r_wg_s1': r(w_g[ok_te], s_te[ok_te, 0]), 'r_wf_wg': r(w_f[ok_te], w_g[ok_te]), 'q_wf': q(w_f), 'q_wg': q(w_g[ok_te]), 'q_alpha': q(al[m]), 'n_gt_ok': int(ok_te.sum())}}
json.dump(R, open(f'{a.out}/a7_stats.json', 'w'), indent=1)
print('A7_MIX', json.dumps(R, ensure_ascii=False), flush=True)
