# G-18 · G-19: train 1,300(+ test 안 씀) GT 64³ 점유 → 같은 점유 규칙 Uni3D 임베딩 (후보와 같은 점 규칙의 목표 · g 정답)
# 사용 (MinD-3D++ venv): python g18_gtemb.py <Uni3D 폴더> <shape_targets> <annotations> <out npz>
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g18_uni3d import load_encoder, occ_points, embed, gt_occ
U3, TG, AN, O = sys.argv[1:5]; enc = load_encoder(U3)
keys = [l.strip() for l in open(f'{AN}/core_train_list.txt') if l.strip()]; ok = np.array([os.path.exists(f'{TG}/voxels/{k.split("/")[1]}.npy') for k in keys])
cl = [occ_points(gt_occ(TG, k.split('/')[1]), seed=0) if m else None for k, m in zip(keys, ok)]
E = embed(enc, cl); np.savez(O, name=np.array(keys), emb=E, ok=ok & np.array([c is not None for c in cl])); print('G18_GTEMB', E.shape, int(ok.sum()), flush=True)
