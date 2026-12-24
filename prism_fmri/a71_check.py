# A71 학습 전 확인 (4090): ① 기본(both) · lin 가중치 출력 = 고치기 전 코드(차 0) ② dcv · dcvg 벡터 쪽 시작값 같음 · 토큰 수 1 / 65 ③ patch 순서: ViT 격자 (3, 5)칸 신호 → 8×8의 (1, 2)칸 = 격자 토큰 10번 ④ 저장 → 다시 읽기 ⑤ 파라미터 수
# 사용: a71_check.py <repo> <data_root> <옛 코드> <새 코드> <기준 ckpt> <lin ckpt>
import sys, importlib.util, copy, numpy as np, torch
REPO, DR, OLD, NEW, CK, LK = sys.argv[1:7]; sys.path.insert(0, REPO); dev = 'cuda'; FR = list(range(2, 8))
def imp(p, n): s = importlib.util.spec_from_file_location(n, p + '/prism.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
O, N = imp(OLD, 'p_old'), imp(NEW, 'p_new')
def rd(p): c = torch.load(p, map_location='cpu', weights_only=False); c['enc_paths'] = [q.replace('/home/oem/jhj/', '/home/jhj/neuro3d_work/jhj/') for q in c['enc_paths']]; return c
ck = rd(CK); ids = [l.strip() for l in open(f'{DR}/annotations/core_train_list.txt') if l.strip()][:8]
x = torch.from_numpy(np.stack([np.load(f'{DR}/sub-0001/npy_data/{k}.npy').astype(np.float32)[FR] for k in ids])).to(dev); a = (x, torch.tensor(FR).expand(len(x), -1).to(dev), torch.zeros(len(x), dtype=torch.long, device=dev))
def run(m):
    m = m.to(dev).eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): return {k: v.float() for k, v in m(*a).items() if torch.is_tensor(v) and v.is_floating_point()}
for nm, c in (('both', ck), ('lin', rd(LK))):
    o, n = run(O.build_from_ckpt(copy.deepcopy(c), REPO)), run(N.build_from_ckpt(copy.deepcopy(c), REPO)); d = max(float((o[k] - n[k]).abs().max()) for k in o); print(f'CHECK|① 옛 코드 = 새 코드({nm})|출력 {len(o)}개 · 최대 차 {d:.2e}|' + ('OK' if d == 0 and set(o) == set(n) else 'FAIL'))
def fresh(mode):
    c = copy.deepcopy(ck); c['args']['sem_read'] = mode; c['model'] = {k: v for k, v in c['model'].items() if not k.startswith(('sem_pool', 'sem_clip_proj', 'sem_vlin', 'sem_vred', 'sem_blk'))}; f = N.check_load; N.check_load = lambda m, sd: m.load_state_dict(sd, strict=False); m = N.build_from_ckpt(c, REPO); N.check_load = f; return m, c
(V, cv), (G, cg) = fresh('dcv'), fresh('dcvg'); v, g = run(V), run(G); d = max(float((v[k] - g[k]).abs().max()) for k in ('sem_clip', 'sem_vec')); ok = d == 0 and v['sem_feat'].shape[1:] == (1, 768) and g['sem_feat'].shape[1:] == (65, 768) and not hasattr(G, 'sem_blk')
print(f"CHECK|② dcv · dcvg 벡터 시작값|최대 차 {d:.2e} · 토큰 {tuple(v['sem_feat'].shape)} · {tuple(g['sem_feat'].shape)} · 조건 토큰 {tuple(g['cond_tokens'].shape)}|" + ('OK' if ok else 'FAIL'))
pe = G.encoders[0].patch_embed; t = torch.zeros(1, 1, 256, 256, device=dev); t[0, 0, 3 * 16 + 4, 5 * 16 + 4] = 1.0
with torch.no_grad():
    e = (pe(t) - pe(torch.zeros_like(t))).abs().sum(-1)[0]; i = e.nonzero().flatten().tolist(); z = torch.zeros(1, 256, 1024, device=dev); y = z.clone(); y[0, i[0]] = torch.randn(1024, device=dev)
    f = lambda q: G.sem_down[0](q.transpose(1, 2).reshape(1, -1, 16, 16)).flatten(2).transpose(1, 2); j = (f(y) - f(z)).abs().sum(-1)[0].nonzero().flatten().tolist()
print(f'CHECK|③ patch 순서|신호 토큰 {i} (행 우선이면 53) → 격자 토큰 {j} (10이어야 함)|' + ('OK' if i == [53] and j == [10] else 'FAIL'))
cg['model'] = G.trainable_state_dict(); g2 = run(N.build_from_ckpt(cg, REPO)); d = float((g['cond_tokens'] - g2['cond_tokens']).abs().max()); print(f'CHECK|④ 저장 → 읽기|최대 차 {d:.2e}|' + ('OK' if d == 0 else 'FAIL'))
for nm, m in (('dcv', V), ('dcvg', G)):
    s = lambda pre: sum(p.numel() for k, p in m.named_parameters() if k.startswith(pre)); print(f'PARAM|{nm}|ViT 뺀 전체 {sum(p.numel() for k, p in m.named_parameters() if not k.startswith("encoders.")):,} · conv {s("sem_down") + s("sem_cnx"):,} · 벡터 Linear {s("sem_flat"):,} · 격자 {s("sem_grid"):,}')
