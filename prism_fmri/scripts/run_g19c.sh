#!/bin/bash
# G-19c (12-09, 총괄 인계 · 사용자 확인 11:45): 1번 test 104 — 오늘 최종 설정(P-10 + 세밀함 조향 + 밝기 쌍 ① β 1, seed 42)에
#  1단계 가이던스(예측 category의 train 평균 Uni3D, s 0.02, 앞 60 %)만 켬 → 완성 GLB → 8지표(자기 토큰 yawsel)
#  같은 서버 기준: 가이던스 없는 같은 설정(s0)도 5090에서 다시 생성 · 평가(4090 a18_s1_b1과의 서버 차를 빼려고)
#  1단계 점유 저장(--save_occ) → g19_score.py로 GT IoU · 조각. GPU 0만
# 사용: nohup bash .../run_g19c.sh > /home/oem/jhj/MinD-3D++/logs/g19c.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
T=$W/prism_g19c; mkdir -p $T/in; CK=$W/ckpt4090/p10/model_final_5090.pt; TR=$MG/repo/third_party/TRELLIS; G19=$W/prism_g19/in
echo "=== G-19c 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | $CK"
I=$T/infer_test/sub-0001_keep
[ -f $I/components.npz ] || (cd $W/MinD-3D && $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $W/data/fMRI-Shape --ckpt $CK --subs sub-0001 --split test --perceptive keep --out $T/infer_test) 2>&1 | grep -aE "범주 정확도|Error|Traceback"
ls $I/tokens | sed 's/\.npy$//' > $T/names.txt; echo "INFER|토큰 $(wc -l < $T/names.txt)"
mkdir -p $T/gen_in; [ -f $T/gen_in/runs.json ] || $PY $PR/qtab_prep.py $I/components.npz $(paste -sd, $T/names.txt) $T/gen_in b1 2> $T/gen_in/prep.log
$PY $PR/g19c_prep.py $I/components.npz $G19/gt_emb_train.npz $T
export TK_FALLBACK=$I/tokens
gen() {  # $1 세트 · 나머지 = 가이던스 인자
  local S=$T/in/$1; mkdir -p $S; freewait 20000
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $I/tokens --gen_names $T/names.txt --slat_text $T/gen_in/prompt_text.json --steer_runs $T/gen_in/runs.json --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $S/raw "${@:2}" > $S/gen.log 2>&1
  local Q=$(dirname $(ls $S/raw/*/*/*.glb | head -1)); Q=$(dirname $Q); ln -sfn $Q $S/gen
  (cd $S/gen && sha256sum */*.glb > $S/glb.sha256); echo "GEN|$1|$(ls $S/gen/*/*.glb | wc -l) / 104|$(date +%H:%M:%S)"
}
gen g02 --ss_g3d $T/guide_cmean.json --ss_g3d_g $G19/g.pt --ss_g3d_s 0.02 --ss_g3d_frac 0.6
gen s0
evalset $T $T/in/g02 g19c_g02 own
evalset $T $T/in/s0 g19c_s0 own
$PY $PR/g19_score.py $W/data/shape_targets $W/data/fMRI-Shape/annotations/core_test_list.txt $T/out/score_occ.json s0=$T/in/s0/gen g02=$T/in/g02/gen 2>&1 | grep -v Warn
echo "=== G19C_DONE $(date +%H:%M:%S)"
