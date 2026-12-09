# A-21: ① pick — ⓐ(β 0) 색으로 train 16 고르기(유채색 C* ≥ 15 · 무채색 C* < 8, category 이름순 돌아가며 1개씩, category 안에서는 uid 순)
#       ② score — 조건별 ⓐ 대비 색 지표: 평균 L* · ΔL* · 유채색 C* 유지율(조건 C* / ⓐ C*) · hue 변화(원형 °) · ΔE00(평균 Lab) · 무채색 C* +10 넘게 오른 비율 · 기존 채도
# 사용: python a21_eval.py pick <color json> <train104.txt> <out 목록>   /   python a21_eval.py score <color json> <16 목록> <out json> [기준 태그 a_b0]
import sys, json, numpy as np
def de00(l1, l2):
    L1, a1, b1 = l1; L2, a2, b2 = l2; C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2); Cm = (C1 + C2) / 2; G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2; C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2); h1, h2 = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dL, dC = L2 - L1, C2p - C1p; dh = h2 - h1; dh = dh - 360 if dh > 180 else dh + 360 if dh < -180 else dh; dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2; hm = (h1 + h2) / 2 if abs(h1 - h2) <= 180 else (h1 + h2 + 360) / 2
    T = 1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm)) + 0.32 * np.cos(np.radians(3 * hm + 6)) - 0.2 * np.cos(np.radians(4 * hm - 63))
    SL = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2); SC = 1 + 0.045 * Cpm; SH = 1 + 0.015 * Cpm * T
    RT = -2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25 ** 7)) * np.sin(np.radians(60 * np.exp(-((hm - 275) / 25) ** 2)))
    return float(np.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2 + RT * (dC / SC) * (dH / SH)))
mode = sys.argv[1]; R = json.load(open(sys.argv[2]))
if mode == 'pick':
    A = R['a_b0']; keys = [l.strip() for l in open(sys.argv[3]) if l.strip()]; cats = sorted(set(k.split('/')[0] for k in keys)); out = []
    for kind, ok in (('chrom', lambda v: v['C'] >= 15), ('achrom', lambda v: v['C'] < 8)):
        pool = {c: sorted(k.split('/')[1] for k in keys if k.split('/')[0] == c and k.split('/')[1] in A and ok(A[k.split('/')[1]])) for c in cats}; got = []
        while len(got) < 8 and any(pool.values()):
            for c in cats:
                if pool[c] and len(got) < 8: got.append((kind, c, pool[c].pop(0)))
        out += got
    open(sys.argv[4], 'w').write('\n'.join(f'{u}' for _, _, u in out) + '\n'); json.dump([{'kind': k, 'cat': c, 'uid': u, 'C': A[u]['C'], 'L': A[u]['L']} for k, c, u in out], open(sys.argv[4] + '.json', 'w'), indent=0)
    print('A21_PICK', {k: sum(1 for x in out if x[0] == k) for k in ('chrom', 'achrom')}, [(k, c[:4], u[:6], A[u]['C']) for k, c, u in out], file=sys.stderr)
else:
    P = json.load(open(sys.argv[3] + '.json')) if sys.argv[3].endswith('.txt') else None; base = sys.argv[5] if len(sys.argv) > 5 else 'a_b0'
    pick = json.load(open(sys.argv[3] + '.json')); kind = {p['uid']: p['kind'] for p in pick}; A = R[base]; S = {}
    for tag, r in R.items():
        U = [u for u in kind if u in r and u in A]
        if not U: continue
        ch = [u for u in U if kind[u] == 'chrom']; ac = [u for u in U if kind[u] == 'achrom']
        dh = lambda u: abs((r[u]['hue'] - A[u]['hue'] + 180) % 360 - 180)
        S[tag] = {'n': len(U), 'L': round(float(np.mean([r[u]['L'] for u in U])), 2), 'dL': round(float(np.mean([r[u]['L'] - A[u]['L'] for u in U])), 2),
                  'chrom_C_keep': round(float(np.mean([r[u]['C'] / A[u]['C'] for u in ch])), 3) if ch else None, 'chrom_hue_shift': round(float(np.mean([dh(u) for u in ch])), 1) if ch else None,
                  'chrom_de00': round(float(np.mean([de00((A[u]['L'], A[u]['a'], A[u]['b']), (r[u]['L'], r[u]['a'], r[u]['b'])) for u in ch])), 2) if ch else None,
                  'achrom_fake_rate': round(float(np.mean([r[u]['C'] - A[u]['C'] > 10 for u in ac])), 3) if ac else None, 'achrom_dC': round(float(np.mean([r[u]['C'] - A[u]['C'] for u in ac])), 2) if ac else None,
                  'dC_all': round(float(np.mean([r[u]['C'] - A[u]['C'] for u in U])), 2), 'dC_sign_pos': int(sum(r[u]['C'] > A[u]['C'] for u in U)), 'sat': round(float(np.mean([r[u]['sat'] for u in U])), 2),
                  'per_keep': {u: round(r[u]['C'] / A[u]['C'], 3) for u in ch}, 'per_hue': {u: round(dh(u), 1) for u in ch}}
        print(tag, {k: v for k, v in S[tag].items() if not k.startswith('per_')}, file=sys.stderr, flush=True)
    json.dump(S, open(sys.argv[4], 'w'), indent=0)
