# A70 평가: 검증 물체(--holdout 8) 104개 · 학습 물체 1,196개. 한 물체씩 학습 때 [hold]와 같은 손실 함수(prism_losses)로 category · tok_mse · tok_cos(1 − cos). test는 읽지 않음
# 사용: a70_eval.py <repo> <data_root> <tgt> <out.json> 이름=ckpt …
import sys, os, json, numpy as np, torch
REPO, DR, TGT, OUT = sys.argv[1:5]; sys.path.insert(0, REPO); import prism
dev = 'cuda'; FR = list(range(2, 8)); uid = lambda k: k.split('/')[-1]
ids = [l.strip() for l in open(f'{DR}/annotations/core_train_list.txt') if l.strip()]; by = {}
for k in ids: by.setdefault(k.split('/')[0], []).append(k)
H = {k for v in by.values() for k in v[-8:]}; SP = {'hold': [k for k in ids if k in H], 'train': [k for k in ids if k not in H]}; print({s: len(v) for s, v in SP.items()}, flush=True)
R = {'keys': SP, 'sets': {}}
for name, ck_ in (s.split('=') for s in sys.argv[5:]):
    ck = torch.load(ck_, map_location='cpu', weights_only=False); ck['enc_paths'] = [p.replace('/home/jhj/neuro3d_work/jhj/', '/home/oem/jhj/') for p in ck['enc_paths']]; m = prism.build_from_ckpt(ck, REPO).to(dev).eval(); C = list(ck['classes']); r = {'step': int(ck['step']), 'sem_read': m.sem_read, 'n_param': sum(p.numel() for k, p in m.named_parameters() if not k.startswith('encoders.')), 'n_read': sum(p.numel() for k, p in m.named_parameters() if k.startswith(('sem_pool', 'sem_clip_proj', 'sem_vred', 'sem_vlin', 'sem_cnx')))}
    for sp, bs in (('hold', 1), ('train', 26)):
        r[sp] = {'hit': [], 'mse': [], 'cos': []}
        for i in range(0, len(SP[sp]), bs):
            kb = SP[sp][i:i + bs]; x = torch.from_numpy(np.stack([np.load(f'{DR}/sub-0001/npy_data/{k}.npy').astype(np.float32)[FR] for k in kb])).to(dev); g = torch.from_numpy(np.stack([np.load(f'{TGT}/dino/{uid(k)}.npy').astype(np.float32) for k in kb])).to(dev)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): o = m(x, torch.tensor(FR).expand(len(x), -1).to(dev), torch.zeros(len(x), dtype=torch.long, device=dev))
            t = o['cond_tokens'].float(); y = torch.tensor([C.index(k.split('/')[0]) for k in kb], device=dev)
            r[sp]['hit'] += ((o['sem_clip'].float() @ m.prototypes.t()).argmax(-1) == y).int().tolist(); r[sp]['mse'] += ((t - g) ** 2).mean((1, 2)).tolist(); r[sp]['cos'] += (1 - torch.nn.functional.cosine_similarity(t, g, dim=-1)).mean(1).tolist()
    R['sets'][name] = r; print('EVAL|' + name, r['step'], r['sem_read'], f"{r['n_param']:,} {r['n_read']:,}", {sp: {k: round(float(np.mean(v)), 4) for k, v in r[sp].items()} for sp in ('hold', 'train')}, flush=True); del m; torch.cuda.empty_cache()
json.dump(R, open(OUT, 'w')); S = R['sets']; ix = np.random.default_rng(42).integers(0, len(SP['hold']), (20000, len(SP['hold']))); D = {}
for a, b in (('cnx', 'lin'), ('lin', 'base'), ('cnx', 'base')):
    if a in S and b in S:
        for k in ('hit', 'mse', 'cos'):
            d = np.array(S[a]['hold'][k]) - np.array(S[b]['hold'][k]); lo, hi = np.percentile(d[ix].mean(1), [2.5, 97.5]); D[f'{a}-{b} {k}'] = [float(d.mean()), float(lo), float(hi)]; print(f'PAIR|{a} − {b}|{k}|{d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]' + (f" · 이쪽만 맞음 {(d > 0).sum()} 저쪽만 맞음 {(d < 0).sum()}" if k == 'hit' else ''))
R['pair'] = D; json.dump(R, open(OUT, 'w'))
