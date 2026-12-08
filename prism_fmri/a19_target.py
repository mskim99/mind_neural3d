# A-19 정답 (12-08): train 1,300 자극 프레임 0 물체 영역 평균 L*(min RGB < 235, A-18 읽기와 같음) → train 200 GT 렌더 L*(5090 R2)와 선형 맞춤 → 렌더 척도 밝기 → train 평균 · 표준편차로 표준화
# 사용: python a19_target.py <annotations> <frames> <train200_renderL.json> <출력 npz> <출력 json>
import sys, json, numpy as np
from PIL import Image
AN, FR, RJ, ON, OJ = sys.argv[1:6]
def lstar(u):
    a = np.asarray(Image.open(f'{FR}/{u}/0.png').convert('RGB')).astype(np.float64); a = a[a.min(2) < 235] / 255
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4); Y = lin @ np.array([0.2126, 0.7152, 0.0722])
    return float(np.mean(np.where(Y > 216 / 24389, 116 * np.cbrt(Y) - 16, Y * 24389 / 27)))
tr = [l.strip().split('/')[1] for l in open(f'{AN}/core_train_list.txt') if l.strip()]; te = [l.strip().split('/')[1] for l in open(f'{AN}/core_test_list.txt') if l.strip()]
L0 = {u: lstar(u) for u in tr + te}; R = json.load(open(RJ)); fit = [u for u in R if u in L0 and u in tr]
x = np.array([L0[u] for u in fit]); y = np.array([R[u] for u in fit]); k, b = np.polyfit(x, y, 1); r = float(np.corrcoef(x, y)[0, 1])
rend = {u: k * L0[u] + b for u in tr + te}; m, s = np.mean([rend[u] for u in tr]), np.std([rend[u] for u in tr])
np.savez(ON, keys=np.array(tr), bri=np.array([(rend[u] - m) / s for u in tr], np.float32), ok=np.ones(len(tr), bool))
json.dump({'fit_n': len(fit), 'slope': round(float(k), 4), 'intercept': round(float(b), 3), 'r': round(r, 4), 'train_mean': round(float(m), 3), 'train_sd': round(float(s), 3),
           'L0': {u: round(v, 3) for u, v in L0.items()}, 'render_scale': {u: round(float(v), 3) for u, v in rend.items()}}, open(OJ, 'w'), indent=0)
print(f'A19_TGT 맞춤 n {len(fit)} · 렌더 L* = {k:.3f} × 프레임0 L* + {b:.2f} · r {r:.3f} · train 정답 평균 {m:.2f} sd {s:.2f}')
