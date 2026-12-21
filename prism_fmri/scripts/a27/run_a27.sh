#!/bin/bash
# A27 1단계 (총괄 인계 12-21, 사용자 확인 15:14): Appearance 모듈 입력 a = 인코더 Appearance 갈래(머리) 값 — 피험자 1 · test 104 · 시드 42, 외형 단계만
#  A14 S3 a14_s1_42와 같은 경로(run_s3.sh gen: Base 점유 --occ_in · --app_seed 42 · 예측 범주 문장 · FiLM 3446003e · s_A = sA_pick) 에서 --a14_a 파일만 바꿈
#  a = prism_s3/s1/components.npz app(머리 출력) → 피험자 1 train 1,300 머리 출력 평균 · sd로 표준화(A20 a20ns.json 통계) → test 104로 평균 0 · sd 1 (prism_a27/check.py)
#  그 뒤 밝기 후처리(run_a15.sh base, 설정 원장 그대로) · 방향 보정 = A14S3_a14_s1과 같은 yawsel(prism_a03/yaw/base_s42) · 8지표 + CLIP → 무늬 양 상관(a19_ana --r2)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a27; A14=$W/prism_a14; S3=$A14/s3; G=$A/gen; mkdir -p $G $A/logs $A/ana
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; PY=$W/venv/bin/python; FILM=$A14/s1/rd_true_l1/film_best.pt
SNAP="90,30,-30,-90,-150,-210"; TOK=$W/prism_p16/in/s1/test_tokens; YS=$W/prism_a03/yaw/base_s42/yawsel.json; AF=$A/a_head_s1.json
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
SA=$($PY -c "import json; print(json.load(open('$S3/sA_pick.json'))['pick'] or '')"); [ "$SA" = 8 ] || { echo "s_A $SA ≠ 8 — 멈춤"; exit 1; }
[ "$(md5sum < $FILM | cut -c1-8)" = 3446003e ] || { echo "FiLM md5 다름 — 멈춤"; exit 1; }
echo "=== A27 시작 $(ts) | 코드 $(cat $A/code/COMMIT) | s_A $SA | FiLM 3446003e | a $AF ($(md5sum < $AF | cut -c1-8)) | 토큰 $(ls $TOK | wc -l) | 점유 $(ls $S3/occ/base_s1_42 | wc -l)"
O=$G/head_s1_42
for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a27
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --slat_text $W/prism_s3/s1/prompt_text.json --text_model $TM --seed 42 --snap $SNAP --snap_only 0 \
    --occ_in $S3/occ/base_s1_42 --app_seed 42 --a14_film $FILM --a14_a $AF --a14_sA $SA --out $O > $A/logs/gen_head_s1.log 2>&1
done
echo "GEN|head_s1_42|$(ls $O/*/*.glb 2>/dev/null | wc -l) / 104|$(grep -a -m1 -E 'Error|Traceback' $A/logs/gen_head_s1.log)|$(ts)"
AD=$A/pp NM=A27_head_s1 bash $SD/a15/run_a15.sh base 1 $O $YS 2>&1 | grep -aE "^(===|IT|EVAL)"
for mp in "base_s1_42=a12_Rnb,full_s1_42=A27_head_s1,noA_s1_42=A19_noA_s1,noS_s1_42=A14S3_a14_s1" "full_s1_42=A14S3_a14_s1,noS_s1_42=A27_head_s1"; do
  n=$([ ${mp:0:4} = base ] && echo r2_head || echo r2_cx)
  $PY $SD/../a19_ana.py --G $G --app_npz $W/prism_a9/app_target_global.npz --frames $W/data/shape_targets/frames --test_list $W/data/fMRI-Shape/annotations/core_test_list.txt \
    --subs 1 --seeds 42 --r2 "$mp" --out $A/ana/ana_$n.json 2>&1 | grep -aE "^\[Δr|DONE|Error"
done
echo "=== A27_END $(ts)"
