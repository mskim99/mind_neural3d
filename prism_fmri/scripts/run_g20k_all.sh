#!/bin/bash
# G-20k-all (12-09 총괄 인계, 사용자 확인 19:52): 현재 구성(P-10 + 밝기 β 0.6 + 범주 평균 후보 고르기 K 4 + s 0.01 앞 60 %)으로 P-10 학습 피험자 중 1번 뺀 6명 test 104 생성
#  피험자 1(prism_g20k)과 같은 절차: P-10 추론 → 문장 · 세밀함 α(text_prompts · f1_steer_json, 1번 재현 확인함) → a18_prep s3_b06=0.6 → 후보 4 → g20k_pick → 고른 seed로 가이던스 + 외형
#  GPU 0 = 2 · 5 · 7, GPU 3 = 3 · 6 · 8 (GPU별 잠금). 피험자마다 끝나면 s<N>/GEN_DONE
# 사용: GPU=<0|3> SUBS="2 5 7" nohup bash run_g20k_all.sh > <로그> 2>&1 &
W=/home/jhj/neuro3d_work/jhj/MinD-3D++; K=$W/prism_g20k; PR=$W/mind_neural3d/prism_fmri; MG=/home/jhj/neuro3d_work/jhj/meshgen_tools; P=$W/prism_p10
source $PR/scripts/common.sh > /dev/null; export CUDA_VISIBLE_DEVICES=$GPU
[ -z "$(others_on_gpu)" ] || { echo "GPU $GPU에 다른 사람 — 멈춤"; exit 1; }
PY=$W/venv/bin/python; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"
mg() { (export GEN_LOCK=$K/gen_gpu$GPU.lock; cd $MG && source mg_guard.sh > /dev/null && HF_HUB_OFFLINE=1 $CPU python $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS "$@" 2>&1 | grep -aE "GEN_DONE|빈 형상|Error|Traceback"); }
for n in $SUBS; do S=sub-000$n; D=$K/s$n; I=$D/infer/${S}_keep; mkdir -p $D/in $D/cand
  [ -f $D/GEN_DONE ] && continue; echo "=== $S 시작 $(date '+%m-%d %H:%M:%S') GPU $GPU"
  [ $(ls $I/tokens 2>/dev/null | wc -l) -ge 104 ] || (cd $W/MinD-3D && $CPU $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $W/data/fMRI-Shape --ckpt $P/run/model_final.pt --subs $S --split test --perceptive keep --out $D/infer 2>&1 | grep -aE "범주 정확도|Error|Traceback")
  $PY -c "import numpy as np;c=np.load('$I/components.npz',allow_pickle=True);open('$D/test104.txt','w').write('\n'.join(str(x).split('/')[-1] for x in c['name'])+'\n')"
  $PY $PR/text_prompts.py --comp $I/components.npz --out $D/in/prompt_text.json | cut -c1-60; $PY $PR/f1_steer_json.py --comp $I/components.npz --base $D/in/prompt_text.json --out $D/in/steer.json
  $PY $PR/a18_prep.py $D/in $D/in/runs_s3_b06.json s3_b06=0.6
  for s in 42 0 1 2; do mg --pred $I/tokens --gen_names $D/test104.txt --ss_only 1 --seed $s --out $D/cand/seed$s; done; echo "$S 후보 끝 $(date +%H:%M:%S)"
  $CPU $PY $PR/g20k_pick.py $W/from5090/tools/Uni3D $W/prism_g19/gt_emb_train.npz $I/components.npz $D/cand/seed $W/data/shape_targets $D 2>&1 | grep -aE "G20K_PICK|Error|Traceback"
  for s in 42 0 1 2; do f=$D/pick_seed$s.txt; [ -f $f ] || continue
    mg --pred $I/tokens --gen_names $f --slat_text $D/in/prompt_text.json --steer_runs $D/in/runs_s3_b06.json --text_model microsoft/TRELLIS-text-base --seed $s --save_occ 1 \
       --ss_g3d $D/guide_cmean.json --ss_g3d_g $W/prism_g19/g/g.pt --ss_g3d_s 0.01 --ss_g3d_frac 0.6 --out $D/gen; done
  c=$(ls $D/gen/s3_b06/*/*.glb 2>/dev/null | wc -l); (cd $D/gen/s3_b06 && sha256sum */*.glb > glb.sha256)
  echo "=== $S 생성 끝 GLB $c / 104 $(date '+%m-%d %H:%M:%S')"; [ $c -ge 104 ] && touch $D/GEN_DONE
done
echo "G20K_ALL_GPU${GPU}_DONE $(date +%H:%M:%S)"
