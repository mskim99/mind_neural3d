#!/bin/bash
# G-20k (12-09 총괄 인계, 사용자 16:14): test 104 피험자 1 P-10 — 후보 K 4(seed 42 · 0 · 1 · 2, 1단계만) → 예측 category train 평균 Uni3D cos 최대 seed → 그 seed로 가이던스 s 0.01(앞 60 %) + 외형 A-18 s3_b06 설정(β 0.6)
#  GPU 3 지금, GPU 0은 qual26(β 0.6)이 끝나면 역순 목록으로 같이(이미 있는 glb 건너뜀). 고정: K 4 · s 0.01 · 앞 60 % (test GT로 안 고름)
W=~/neuro3d_work/jhj/MinD-3D++; K=$W/prism_g20k; PR=$W/mind_neural3d/prism_fmri; MG=~/neuro3d_work/jhj/meshgen_tools; P=$W/prism_p10; A=$W/prism_a18
source $PR/scripts/common.sh > /dev/null; mkdir -p $K/logs $K/cand
TOK=$P/infer_test/sub-0001_keep/tokens; RUNS=$A/in/runs_s3_b06_0.6.json
$W/venv/bin/python -c "import numpy as np;c=np.load('$P/infer_test/sub-0001_keep/components.npz',allow_pickle=True);open('$K/test104.txt','w').write('\n'.join(str(n).split('/')[-1] for n in c['name'])+'\n')"
mg() { g=$1; shift; (export CUDA_VISIBLE_DEVICES=$g GEN_LOCK=$K/gen_gpu$g.lock; cd $MG && source mg_guard.sh > /dev/null && HF_HUB_OFFLINE=1 python $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $TOK "$@" 2>&1 | grep -aE "GEN_DONE|Error|Traceback" | sed "s/^/[gpu$g] /"); }
for s in 42 0 1 2; do mg 3 --gen_names $K/test104.txt --ss_only 1 --seed $s --out $K/cand/seed$s; done; echo CAND_DONE $(date +%H:%M:%S)
CUDA_VISIBLE_DEVICES=3 taskset -c 5-9,15-19 nice -n 10 $W/venv/bin/python $PR/g20k_pick.py $W/from5090/tools/Uni3D $W/prism_g19/gt_emb_train.npz $P/infer_test/sub-0001_keep/components.npz $K/cand/seed $W/data/shape_targets $K 2>&1 | grep -aE "G20K_PICK|Error|Traceback"
full() { g=$1; rev=$2; for s in 42 0 1 2; do f=$K/pick_seed$s.txt; [ -f $f ] || continue; L=$f; [ $rev = 1 ] && { tac $f > $K/rev_$s.txt; L=$K/rev_$s.txt; }
  mg $g --gen_names $L --slat_text $P/in/prompt_text.json --steer_runs $RUNS --text_model microsoft/TRELLIS-text-base --seed $s --save_occ 1 --ss_g3d $K/guide_cmean.json --ss_g3d_g $W/prism_g19/g/g.pt --ss_g3d_s 0.01 --ss_g3d_frac 0.6 --out $K/gen; done; }
( full 3 0 ) & ( until grep -q G20_B06_DONE $W/prism_g20/logs/full26_b06.log; do sleep 20; done; [ -z "$(CUDA_VISIBLE_DEVICES=0 others_on_gpu)" ] && full 0 1 ) & wait
cd $K/gen/s3_b06 && ls */*.glb | wc -l && sha256sum */*.glb > glb.sha256; echo G20K_GEN_DONE $(date +%H:%M:%S)
