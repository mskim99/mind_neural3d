#!/bin/bash
# AB-3 (12-10 총괄 인계 · 사용자 15:49 확인): 갈래 끄기, 피험자 1 test 104. 기준 = a18_s3_b06 (P-10 + 1단계 seed 42 · 형상 모듈 없음 + 세밀함 조향 + 밝기 쌍 ① β 0.6, 얼린 TRELLIS)
#  noS: 디코더 Semantic 특징 + P-10 고르기 입력(sem_vec) = train 1300 평균 상수, 문장 범주 자리 "object" (바탕 "an object")
#  noA: 디코더 Appearance 특징(var_feat) = train 1300 평균 상수, 세밀함 조향 α 0
#  noP: Perceptive FiLM 끔 (γ = β = 0)
#  생성은 차례로, 평가(자기 yawsel → 8지표 · CLIP · 밝기)는 생성 끝난 세트부터 따로 차례로. GPU 0만
# 사용: nohup bash .../run_ab3.sh > /home/oem/jhj/MinD-3D++/logs/ab3.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
T=$W/prism_ab3; G=$W/prism_g20k/from4090; CK=$W/ckpt4090/p10/model_final_5090.pt; mkdir -p $T/in $T/infer
echo "=== AB-3 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
inf() { (cd $W/MinD-3D && $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $W/data/fMRI-Shape --ckpt $CK --subs sub-0001 --split test --perceptive keep --out $T/infer "$@") 2>&1 | grep -aE "off|film|범주 정확도|Error|Traceback"; }
[ -f $T/infer/sub-0001_keep_offS/components.npz ] || inf --off S
[ -f $T/infer/sub-0001_keep_offA/components.npz ] || inf --off A
[ -f $T/infer/sub-0001_keep_filmoff/components.npz ] || inf --film_off 1
declare -A TK=([noS]=$T/infer/sub-0001_keep_offS/tokens [noA]=$T/infer/sub-0001_keep_offA/tokens [noP]=$T/infer/sub-0001_keep_filmoff/tokens)
for m in noS noA noP; do $PY $PR/ab3_prep.py $G/prompt_text.json $G/runs_s3_b06_0.6.json ${m:2:1} $T/in/$m | cut -c1-400; done
gen() { for m in noS noA noP; do S=$T/in/$m; ready $S && continue; ls ${TK[$m]} | sed 's/\.npy$//' > $S/names.txt; freewait 20000
    mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred ${TK[$m]} --gen_names $S/names.txt --slat_text $S/prompt_text.json --steer_runs $S/runs.json --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $T/raw_$m > $S/gen.log 2>&1
    TAG=$(ls $T/raw_$m | head -1); ln -sfn $T/raw_$m/$TAG $S/gen; ln -sfn ${TK[$m]} $S/tokens
    (cd $S/gen && sha256sum */*.glb > $S/glb.sha256); echo "GEN|$m|$(ls $S/gen/*/*.glb | wc -l) / 104|$(date +%H:%M:%S)"; done; }
gen &
for m in noS noA noP; do until ready $T/in/$m; do sleep 60; done; evalset $T $T/in/$m ab3_$m own; done
wait
$PY $W/logs/bright_sets.py a18_s3_b06 ab3_noS ab3_noA ab3_noP 2>&1 | tail -6
echo "=== AB3_DONE $(date '+%m-%d %H:%M:%S')"
