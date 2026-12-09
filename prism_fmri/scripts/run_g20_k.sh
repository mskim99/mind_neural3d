#!/bin/bash
# G-20 ⓚ (사용자 14:22 추가): 범주 평균 임베딩으로 고른 seed(G-18 ⓒ, K = 4 · 8) + 약한 가이던스 s 0.01(목표 = 예측 category 평균 Uni3D, G-19f cmean, 앞 60 %) — train 검증 104, 1단계만. GPU 0에서 후보 생성과 같이(잠금 따로)
W=~/neuro3d_work/jhj/MinD-3D++; G=$W/prism_g20; PR=$W/mind_neural3d/prism_fmri; MG=~/neuro3d_work/jhj/meshgen_tools; source $PR/scripts/common.sh > /dev/null
mkdir -p $G/k $G/logs; python3 - <<PY
import json
S = json.load(open("$G/stage0.json")); U = S['uid']; seeds = [42, 0, 1, 2, 3, 4, 5, 6]
json.dump({u: f"$G/from_g19f/emb/{u}_cmean.npy" for u in U}, open("$G/k/guide_cmean.json", 'w'), indent=0)
for K in (4, 8):
    pick = S[f'K{K}_sel']['c_catmean_gt']
    for s in set(seeds[p] for p in pick): open(f"$G/k/K{K}_seed{s}.txt", 'w').write('\n'.join(u for u, p in zip(U, pick) if seeds[p] == s) + '\n')
    json.dump({u: seeds[p] for u, p in zip(U, pick)}, open(f"$G/k/K{K}_pick.json", 'w'))
PY
export CUDA_VISIBLE_DEVICES=0 GEN_LOCK=$G/k/gen_k.lock
for K in 4 8; do for f in $G/k/K${K}_seed*.txt; do s=$(basename $f .txt | sed 's/.*seed//')
  (cd $MG && source mg_guard.sh > /dev/null && HF_HUB_OFFLINE=1 python $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $W/prism_g18/infer_train/sub-0001_keep/tokens --gen_names $f --ss_only 1 --seed $s --ss_g3d $G/k/guide_cmean.json --ss_g3d_g $W/prism_g19/g/g.pt --ss_g3d_s 0.01 --ss_g3d_frac 0.6 --out $G/k/raw_K${K}_seed$s 2>&1 | grep -aE "GEN_DONE|Error|Traceback")
done; mkdir -p $G/k/K${K}_s001; for d in $G/k/raw_K${K}_seed*; do for u in $(ls $d); do ln -sfn $d/$u $G/k/K${K}_s001/$u; done; done; done
cd $G && $W/venv/bin/python $PR/g19_score.py $W/data/shape_targets $W/prism_g18/train104_uid.txt $G/k/score_k.json base=$W/prism_g18/seed42 K4_s001=$G/k/K4_s001 K8_s001=$G/k/K8_s001
echo G20_K_DONE $(date +%H:%M:%S)
