# A71 평가 (4090): 검증 물체(--holdout 8) 104개 · 학습 물체 1,196개의 category · tok_mse · tok_cos(1 − cos). 재는 법은 a70_eval.py와 같음. dcvg만 토큰 바꾸기 · 어텐션 비율. test는 읽지 않음
# 사용: a71_eval.py <repo> <data_root> <tgt> <out.json> 이름=ckpt …
import sys, json, numpy as np, torch, torch.nn.functional as F
REPO, DR, TGT, OUT = sys.argv[1:5]; sys.path.insert(0, REPO); import prism
dev = 'cuda'; FR = list(range(2, 8)); uid = lambda k: k.split('/')[-1]; ids = [l.strip() for l in open(f'{DR}/annotations/core_train_list.txt') if l.strip()]; by = {}
for k in ids: by.setdefault(k.split('/')[0], []).append(k)
H = {k for v in by.values() for k in v[-8:]}; SP = {'hold': [k for k in ids if k in H], 'train': [k for k in ids if k not in H]}; print({s: len(v) for s, v in SP.items()}, flush=True); R = {'keys': SP, 'sets': {}}
RD = ('sem_pool', 'sem_clip_proj', 'sem_vred', 'sem_vlin', 'sem_cnx', 'sem_down', 'sem_flat', 'sem_grid'); GT = lambda kb: torch.from_numpy(np.stack([np.load(f'{TGT}/dino/{uid(k)}.npy').astype(np.float32) for k in kb])).to(dev); cos = lambda t, g: (1 - F.cosine_similarity(t.float(), g, dim=-1)).mean(1)
for name, ck_ in (s.split('=') for s in sys.argv[5:]):
    ck = torch.load(ck_, map_location='cpu', weights_only=False); ck['enc_paths'] = [p.replace('/home/oem/jhj/', '/home/jhj/neuro3d_work/jhj/') for p in ck['enc_paths']]; m = prism.build_from_ckpt(ck, REPO).to(dev).eval(); C = list(ck['classes']); npar = lambda f: sum(p.numel() for k, p in m.named_parameters() if f(k))
    r = {'step': int(ck['step']), 'sem_read': m.sem_read, 'n_param': npar(lambda k: not k.startswith('encoders.')), 'n_read': npar(lambda k: k.startswith(RD)), 'n_blk': npar(lambda k: k.startswith('sem_blk'))}; SF, G0, T0 = [], [], []
    for sp, bs in (('hold', 1), ('train', 26)):
        r[sp] = {'hit': [], 'mse': [], 'cos': []}
        for i in range(0, len(SP[sp]), bs):
            kb = SP[sp][i:i + bs]; x = torch.from_numpy(np.stack([np.load(f'{DR}/sub-0001/npy_data/{k}.npy').astype(np.float32)[FR] for k in kb])).to(dev); g = GT(kb)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): o = m(x, torch.tensor(FR).expand(len(x), -1).to(dev), torch.zeros(len(x), dtype=torch.long, device=dev))
            t = o['cond_tokens'].float(); y = torch.tensor([C.index(k.split('/')[0]) for k in kb], device=dev)
            r[sp]['hit'] += ((o['sem_clip'].float() @ m.prototypes.t()).argmax(-1) == y).int().tolist(); r[sp]['mse'] += ((t - g) ** 2).mean((1, 2)).tolist(); r[sp]['cos'] += cos(t, g).tolist()
            if sp == 'hold' and m.sem_read == 'dcvg': SF.append(o['sem_feat'].float()); G0.append(g); T0.append(t)
    R['sets'][name] = r; print('EVAL|' + name, r['step'], r['sem_read'], f"{r['n_param']:,} {r['n_read']:,} {r['n_blk']:,}", {sp: {k: round(float(np.mean(v)), 4) for k, v in r[sp].items()} for sp in ('hold', 'train')}, flush=True)
    if SF:   # 토큰 바꾸기: 물체마다 다른 검증 물체 7개(같은 category 전부 / 다른 category 무작위, 시드 42) 것으로 → 7개 평균
        S = torch.cat(SF); G0 = torch.cat(G0); T0 = torch.cat(T0); K = SP['hold']; cat = np.array([k.split('/')[0] for k in K]); rg = np.random.default_rng(42)
        def dec(ms):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                ms = ms + m.type_emb[0]; q = m.query.expand(len(ms), -1, -1)
                for l in m.dec: q = l(q, ms, None, None)
                return m.tok_out(q)
        c0 = torch.cat([cos(dec(S[i:i + 1]), G0[i:i + 1]) for i in range(len(K))]).cpu().numpy(); print('CHECK|디코더만 다시 돌린 값 = 원래 값', f"최대 차 {np.abs(c0 - np.array(r['hold']['cos'])).max():.1e}"); w = {'self': c0.tolist()}
        for wh, sel in (('same', lambda i: np.where((cat == cat[i]) & (np.arange(len(K)) != i))[0]), ('other', lambda i: rg.choice(np.where(cat != cat[i])[0], 7, replace=False))):
            res = {'grid': [], 'vec': [], 'both': []}; shift = {'grid': [], 'vec': [], 'both': []}
            for i in range(len(K)):
                j = sel(i); A = S[i:i + 1].repeat(len(j), 1, 1); B = S[j]
                for q, ms in (('grid', torch.cat([A[:, :1], B[:, 1:]], 1)), ('vec', torch.cat([B[:, :1], A[:, 1:]], 1)), ('both', B)):
                    t = dec(ms); res[q].append(float(cos(t, G0[i:i + 1].expand(len(j), -1, -1)).mean())); shift[q].append(float(cos(t, T0[i:i + 1].expand(len(j), -1, -1)).mean()))
            w[wh] = res; w[wh + '_shift'] = shift
        at = []
        def hook(mod, args_, kw): 
            with torch.no_grad(): at[-1].append(mod.forward(*args_, need_weights=True, average_attn_weights=True)[1][..., 0].float().mean().item())
        hs = [l.ca_s.register_forward_pre_hook(hook, with_kwargs=True) for l in m.dec]
        for i in range(len(K)): at.append([]); dec(S[i:i + 1])
        for h in hs: h.remove()
        w['att_vec'] = at; r['swap'] = w; print('ATT|벡터에 가는 비율 (층마다)', np.mean(at, 0).round(4), '평균', np.mean(at).round(4), '균등이면', round(1 / S.shape[1], 4))
        n_ = S.float().norm(dim=-1).mean(0); print('NORM|토큰 크기 벡터', float(n_[0]), '격자 평균', float(n_[1:].mean()), '| 격자 토큰이 물체마다 다른 정도(표준편차 / 크기)', float((S[:, 1:].std(0).norm(dim=-1) / n_[1:]).mean()))
    del m; torch.cuda.empty_cache()
S = R['sets']; ix = np.random.default_rng(42).integers(0, len(SP['hold']), (20000, len(SP['hold']))); D = {}
def pr(nm, d): lo, hi = np.percentile(d[ix].mean(1), [2.5, 97.5]); D[nm] = [float(d.mean()), float(lo), float(hi)]; print(f'PAIR|{nm}|{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]')
for a, b in (('dcvg', 'dcv'), ('dcv', 'lin'), ('dcvg', 'lin'), ('lin', 'base'), ('dcv', 'base'), ('dcvg', 'base')):
    if a in S and b in S: [pr(f'{a}-{b} {k}', np.array(S[a]['hold'][k], float) - np.array(S[b]['hold'][k], float)) for k in ('hit', 'mse', 'cos')]
if 'dcvg' in S:
    w = S['dcvg']['swap']; s0 = np.array(w['self'])
    for wh in ('same', 'other'):
        for q in ('grid', 'vec', 'both'): pr(f'swap {wh} {q} − 원래', np.array(w[wh][q]) - s0); print(f"SHIFT|{wh} {q}|원래 출력과의 1 − cos {np.mean(w[wh + '_shift'][q]):.4f}")
R['pair'] = D; json.dump(R, open(OUT, 'w')); print('A71_EVAL_DONE')
