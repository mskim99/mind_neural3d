# P-6 ②: 토큰 대조 — ① 4090 FiLM 켬 추론 vs 5090 S-3 토큰(T-1 입력) ② FiLM 끔 vs 4090 FiLM 켬 (P-6 ① ㉮ 1번: d 평균 67.51 · 상대 0.0701 · 코사인 0.99698)
import sys, os, numpy as np
def cmp(a, b):
    ks = sorted(f for f in os.listdir(a) if f.endswith('.npy')); assert ks == sorted(f for f in os.listdir(b) if f.endswith('.npy')), '물체 목록 다름'
    d, r, c = [], [], []
    for k in ks:
        x = np.load(f'{a}/{k}').astype(np.float32).ravel(); y = np.load(f'{b}/{k}').astype(np.float32).ravel()
        dd = np.linalg.norm(x - y); d.append(dd); r.append(dd / np.linalg.norm(y)); c.append(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
    return len(ks), float(np.mean(d)), float(np.mean(r)), float(np.mean(c)), float(np.max(r))
base, ref5090, off = sys.argv[1:4]
print('TOKCMP|4090 켬 vs 5090 S-3|n %d | d %.3f | rel %.5f | cos %.6f | rel 최대 %.5f' % cmp(base, ref5090), flush=True)
print('TOKCMP|4090 끔 vs 4090 켬|n %d | d %.3f | rel %.5f | cos %.6f | rel 최대 %.5f  (① ㉮ 1번: d 67.505 · rel 0.07012 · cos 0.996977)' % cmp(off, base), flush=True)
