# A70 학습 전 확인: ① 기본 인자(both)로 기준 ② 가중치를 읽은 출력 = 고치기 전 코드 출력 ② cnx 시작 출력 = lin 시작 출력 ③ 16×16 격자 펴기 · 되돌리기 · ViT patch 순서
# 사용: a70_check.py <repo> <data_root> <옛 코드 폴더> <새 코드 폴더> <ckpt>
import sys, importlib.util, copy, numpy as np, torch
REPO, DR, OLD, NEW, CK = sys.argv[1:6]; sys.path.insert(0, REPO); dev = 'cuda'; FR = list(range(2, 8))
def imp(p, n): s = importlib.util.spec_from_file_location(n, p + '/prism.py'); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
O, N = imp(OLD, 'p_old'), imp(NEW, 'p_new'); ck = torch.load(CK, map_location='cpu', weights_only=False); ck['enc_paths'] = [p.replace('/home/jhj/neuro3d_work/jhj/', '/home/oem/jhj/') for p in ck['enc_paths']]
ids = [l.strip() for l in open(f'{DR}/annotations/core_train_list.txt') if l.strip()][:8]
x = torch.from_numpy(np.stack([np.load(f'{DR}/sub-0001/npy_data/{k}.npy').astype(np.float32)[FR] for k in ids])).to(dev); a = (x, torch.tensor(FR).expand(len(x), -1).to(dev), torch.zeros(len(x), dtype=torch.long, device=dev))
def run(m):
    m = m.to(dev).eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): return {k: v.float() for k, v in m(*a).items() if torch.is_tensor(v) and v.is_floating_point()}
o, n = run(O.build_from_ckpt(copy.deepcopy(ck), REPO)), run(N.build_from_ckpt(copy.deepcopy(ck), REPO)); d = max(float((o[k] - n[k]).abs().max()) for k in o)
print(f'CHECK|① 옛 코드 = 새 코드(both)|출력 {len(o)}개 · 키 같음 {set(o) == set(n)} · 최대 차 {d:.2e}|' + ('OK' if d == 0 and set(o) == set(n) else 'FAIL'))
def fresh(mode):   # 디코더 등은 기준 가중치, Semantic 읽기는 시작값
    c = copy.deepcopy(ck); c['args']['sem_read'] = mode; c['model'] = {k: v for k, v in c['model'].items() if not k.startswith(('sem_pool', 'sem_clip_proj', 'sem_vlin'))}; f = N.check_load; N.check_load = lambda m, sd: m.load_state_dict(sd, strict=False); m = N.build_from_ckpt(c, REPO); N.check_load = f; return m
L, C = fresh('lin'), fresh('cnx'); l, c = run(L), run(C); d = max(float((l[k] - c[k]).abs().max()) for k in l); nz = float(L.sem_vlin[0].weight.abs().mean())
print(f'CHECK|② cnx 시작 = lin 시작|최대 차 {d:.2e} · sem_vlin 시작 |w| 평균 {nz:.4f}|' + ('OK' if d == 0 and nz > 0 and 'sem_attn' not in l else 'FAIL'))
g = torch.arange(256.).view(1, 256, 1).expand(1, 256, 4); im = g.transpose(1, 2).reshape(1, -1, 16, 16); bk = im.flatten(2).transpose(1, 2); ok1 = bool((bk == g).all()) and float(im[0, 0, 3, 5]) == 3 * 16 + 5
pe = L.encoders[0].patch_embed; t = torch.zeros(1, 1, 256, 256, device=dev); t[0, 0, 3 * 16 + 4, 5 * 16 + 4] = 1.0   # 격자 (3, 5)에만 신호
with torch.no_grad(): e = (pe(t) - pe(torch.zeros_like(t))).abs().sum(-1)[0]
i = e.nonzero().flatten().tolist(); print(f'CHECK|③ patch 순서|왕복 {ok1} · (3, 5) 칸 신호가 나온 토큰 {i} (행 우선이면 53)|' + ('OK' if ok1 and i == [53] else 'FAIL'))
for nm, m in (('기준', N.build_from_ckpt(copy.deepcopy(ck), REPO)), ('lin', L), ('cnx', C)):
    s = lambda pre: sum(p.numel() for k, p in m.named_parameters() if k.startswith(pre)); print(f'PARAM|{nm}|ViT 뺀 전체 {sum(p.numel() for k, p in m.named_parameters() if not k.startswith("encoders.")):,} · Semantic 읽기 {s("sem_pool") + s("sem_clip_proj") + s("sem_vred") + s("sem_vlin") + s("sem_cnx"):,}')
