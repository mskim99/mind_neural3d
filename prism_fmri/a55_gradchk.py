# A55 학습 전 점검: 7명 배치(피험자마다 2개)를 통과시켜 피험자 하나 표본의 손실만 역전파 → 피험자별 모듈은 자기 것만, 함께 쓰는 Decoder · 출력층은 기울기를 받는지
# 사용: python a55_gradchk.py <ckpt> <data_root> <repo> <tgt>
import os, sys, re, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
CK, DR, REPO, TGT = sys.argv[1:5]; ck = torch.load(CK, map_location='cpu', weights_only=False); SUBS = ck['subs']; SYN = [str(c) for c in ck['classes']]; FR = list(range(2, 8))
m = build_from_ckpt(ck, REPO).cuda().train(); K = [l.strip() for l in open(f'{DR}/annotations/core_train_list.txt') if l.strip()][::97][:14]
x = torch.from_numpy(np.stack([np.load(f'{DR}/{SUBS[i // 2]}/npy_data/{k}.npy').astype(np.float32)[FR] for i, k in enumerate(K)])).cuda(); sb = torch.arange(14).cuda() // 2
t = torch.from_numpy(np.stack([np.load(f'{TGT}/dino/{k.split("/")[1]}.npy') for k in K])).cuda().float(); y = torch.tensor([SYN.index(k.split('/')[0]) for k in K]).cuda()
print('피험자', SUBS, '| front', m.front, '| 피험자별 묶음', sorted({n.split('.')[0] for n, q in m.named_parameters() if q.requires_grad and re.match(r'\w+\.\d+\.', n)}))
for tgt in (0, 3):
    m.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16): o = m(x, torch.tensor(FR).expand(14, -1).cuda(), sb)
    s = sb == tgt; L = F.mse_loss(o['cond_tokens'].float()[s], t[s]) + F.cross_entropy(o['sem_clip'].float()[s] @ m.prototypes.float().t() / 0.07, y[s]) + o['app'].float()[s].pow(2).mean(); L.backward(); G = {}
    for n, q in m.named_parameters():
        if not q.requires_grad: continue
        a = n.split('.'); per = len(getattr(m, a[0])) == len(SUBS) if isinstance(getattr(m, a[0], None), torch.nn.ModuleList) and a[0].startswith(('sem_', 'app')) else False
        G.setdefault((a[0], a[1] if per else '함께'), []).append(0. if q.grad is None else float(q.grad.abs().sum()))
    leak = [k for k, v in G.items() if k[1] not in ('함께', str(tgt)) and sum(v) > 0]; own = sorted(k[0] for k, v in G.items() if k[1] == str(tgt) and sum(v) > 0); sh = {k[0]: sum(v) > 0 for k, v in G.items() if k[1] == '함께'}
    print(f'{SUBS[tgt]} 표본만 역전파 | 다른 피험자 모듈로 샌 것 {leak or "없음"} | 자기 모듈 {own} | 함께 쓰는 것(기울기 받음) {sh}')
    dec = [(n, q.grad is not None and float(q.grad.abs().sum()) > 0) for n, q in m.named_parameters() if n.startswith(('dec.', 'tok_out.', 'query')) and q.requires_grad]; print(f'  Decoder · 출력층 파라미터 {len(dec)}개 중 기울기 받음 {sum(b for _, b in dec)} | 못 받음 {[n for n, b in dec if not b][:6]}')
