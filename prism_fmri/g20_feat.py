# G-20 1단계 ②: 후보 특징 · 정답 — 후보마다 GT 1단계 IoU(G-18과 같은 축) · 점유 규칙 Uni3D(1,024) · 16³ 축소 점유(4 × 4 × 4 칸 평균, 4,096)
# 사용 (MinD-3D++ venv, GPU): python g20_feat.py <Uni3D> <shape_targets> <후보 폴더 접두(…/seed)> <seeds 쉼표> <uid 목록> <out npz>
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g18_uni3d import load_encoder, occ_points, embed, gt_occ, load_occ
U3, TG, SP, SEEDS, LST, O = sys.argv[1:7]; SEEDS = [int(s) for s in SEEDS.split(',')]; U = [l.strip().split('/')[-1] for l in open(LST) if l.strip()]
enc = load_encoder(U3); K = len(SEEDS); IOU = np.zeros((len(U), K), np.float32); EMB = np.zeros((len(U), K, 1024), np.float16); OCC = np.zeros((len(U), K, 4096), np.float16); OK = np.ones((len(U), K), bool)
for i, u in enumerate(U):
    g = gt_occ(TG, u); occs = []
    for k, s in enumerate(SEEDS):
        f = f'{SP}{s}/{u}/occ.npy'
        o = load_occ(f) if os.path.exists(f) else np.zeros((64, 64, 64), bool); OK[i, k] = os.path.exists(f) and o.any(); occs.append(o)
        IOU[i, k] = (g & o).sum() / max((g | o).sum(), 1); OCC[i, k] = o.reshape(16, 4, 16, 4, 16, 4).mean((1, 3, 5)).ravel()
    EMB[i] = embed(enc, [occ_points(o, seed=0) if o.any() else None for o in occs])
    if (i + 1) % 200 == 0: print(f'[{i + 1}/{len(U)}]', flush=True)
np.savez(O, uid=np.array(U), seeds=np.array(SEEDS), iou=IOU, emb=EMB, occ16=OCC, ok=OK); print('G20_FEAT_DONE', len(U), 'IoU 평균', round(float(IOU.mean()), 4), '오라클', round(float(IOU.max(1).mean()), 4), flush=True)
