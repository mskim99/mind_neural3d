#!/bin/bash
# A14 S3 (총괄 인계 12-18, 사용자 확인 14:59): test 104, 피험자 1 · 6 · 8, 시드 42 · 43 · 44 — Base · A14 · A14 섞기
#  s_A = 0단계 결과(s3/sA_pick.json, val에서만 고름) · 판독 = a14_s3_read.py(train 전체로 맞춤 → test)
#  Base = 새 Base 생성 설정(피험자별 LoRA 1단계 · 예측 범주 문장 · 세밀함 쌍 조향 prism_s3/s<k>, 텍스트판) 그대로 5090에서 다시 생성 + 자극 카메라 GS 6뷰(--snap) + 점유 저장
#         → 기존 Base GLB와 md5 대조(1: prism_a03/gen/base_s42 · 43 · 44, 6: from4090/base_glb_s6, 8: prism_g33/s8/glb_lora)
#  A14 · 섞기 = 같은 시드 Base 점유(--occ_in) + 같은 외형 잡음(--app_seed = 시드) + 예측 범주 문장 + A14 FiLM(S1 렌더 진짜 λ1), 조향 없음 (S2a와 같은 생성 설정)
#  밝기 후처리 · 8지표 = 시드 42만 (run_a15.sh base, 설정 원장 0절: 목표 154.5, 최대 3회). Base 42는 A15 결과(1 a12_Rnb · 6 A15_nb_s6 · 8 A15_nb_s8), 6이 md5 다르면 5090 Base도 후처리 · 평가
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a14; S3=$A/s3; G=$S3/gen; mkdir -p $G $S3/occ $S3/pp $A/logs
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; PY=$W/venv/bin/python; FILM=$A/s1/rd_true_l1/film_best.pt
SNAP="90,30,-30,-90,-150,-210"
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
declare -A TOK=([1]=$W/prism_p16/in/s1/test_tokens [6]=$W/prism_p16/in/s6/test_tokens [8]=$W/prism_g33/s8/test/tokens)
declare -A FT=([1]=$W/prism_p16/in/s1/ft_best.pt [6]=$W/prism_p16/in/s6/ft_best.pt [8]=$W/prism_g33/s8/ft/ft_best.pt)
declare -A YS=([1]=$W/prism_a03/yaw/base_s42/yawsel.json [6]=$W/from4090/base_yawsel_s6.json [8]=$W/prism_g33/s8/yaw_lora/yawsel.json)
declare -A OLD=([1_42]=$W/prism_a03/gen/base_s42 [1_43]=$W/prism_a03/gen/base_s43 [1_44]=$W/prism_a03/gen/base_s44 [6_42]=$W/from4090/base_glb_s6 [8_42]=$W/prism_g33/s8/glb_lora)
SA=$($PY -c "import json; print(json.load(open('$S3/sA_pick.json'))['pick'] or '')"); [ -n "$SA" ] || { echo "s_A 고르기 결과 없음 — 멈춤"; exit 1; }
echo "=== A14 S3 시작 $(ts) | 코드 $(cat $A/code/COMMIT) | s_A $SA | FiLM $(md5sum < $FILM | cut -c1-8)"
for k in 1 6 8; do echo "IN|s$k|토큰 $(ls ${TOK[$k]} | wc -l) · LoRA $(md5sum < ${FT[$k]} | cut -c1-8) · 문장 $(md5sum < $W/prism_s3/s$k/prompt_text.json | cut -c1-8) · 조향 $(md5sum < $W/prism_s3/s$k/steer.json | cut -c1-8)"; done
wait_gpu_free a14_s3
# 1. 판독 (train 전체 → test)
[ -f $S3/a_cx8_shuf.json ] || (cd $W/MinD-3D && $PY $A/code/prism_fmri/a14_s3_read.py --data_root $W/data/fMRI-Shape --app_npz $W/prism_a9/app_target_global.npz \
  --test_list $W/data/fMRI-Shape/annotations/core_test_list.txt --prompt_root $W/prism_s3 --out $S3) 2>&1 | grep -aE "^\[|A14_S3_READ|Error|Traceback"
gen() {   # gen <세트 이름> <피험자> <시드> [추가]
  local n=$1 k=$2 s=$3; shift 3; local O=$G/$n
  for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a14_s3_$n
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred ${TOK[$k]} --slat_text $W/prism_s3/s$k/prompt_text.json --text_model $TM --seed $s --snap $SNAP "$@" --out $O > $A/logs/s3_gen_$n.log 2>&1
  done
  echo "GEN|$n|$(ls $O/*/*.glb 2>/dev/null | wc -l) / 104|$(grep -a -m1 -E 'Error|Traceback' $A/logs/s3_gen_$n.log)|$(ts)"; }
md5cmp() {   # md5cmp <새 폴더> <기존 폴더> → 같은 GLB 수
  local same=0; for d in $1/*/; do u=$(basename $d); [ -f $2/$u/$u.glb ] && [ "$(md5sum < $d/$u.glb)" = "$(md5sum < $2/$u/$u.glb)" ] && same=$((same + 1)); done; echo $same; }
for s in 42 43 44; do for k in 1 6 8; do
  b=base_s${k}_$s; gen $b $k $s --ss_ft ${FT[$k]} --slat_steer $W/prism_s3/s$k/steer.json --save_occ 1
  mkdir -p $S3/occ/$b; for d in $G/$b/*/; do u=$(basename $d); [ -f $d/occ.npy ] && ln -sf $d/occ.npy $S3/occ/$b/$u.npy; done
  [ -n "${OLD[${k}_$s]}" ] && echo "MD5|$b|기존과 같은 GLB $(md5cmp $G/$b ${OLD[${k}_$s]}) / 104|${OLD[${k}_$s]}"
  if [ $k = 1 ] && [ $s = 42 ] && [ ! -d $G/chk_occapp ]; then   # 점유 + 외형 잡음 재현 확인: Base 설정 그대로 --occ_in · --app_seed로 2개 → Base와 같은 GLB여야 함
    head -2 <(ls $G/$b) > $S3/chk_names.txt; gen chk_occapp 1 42 --slat_steer $W/prism_s3/s1/steer.json --occ_in $S3/occ/$b --app_seed 42 --gen_names $S3/chk_names.txt
    echo "CHK|점유 · 외형 잡음 재현 $(md5cmp $G/chk_occapp $G/$b) / 2 같음"; fi
  for t in a14 shuf; do f=true; [ $t = shuf ] && f=shuf
    gen ${t}_s${k}_$s $k $s --occ_in $S3/occ/$b --app_seed $s --a14_film $FILM --a14_a $S3/a_cx${k}_$f.json --a14_sA $SA; done
done
  [ $s = 42 ] && { $PY $A/code/prism_fmri/a14_s3_ana.py --G $G --app_npz $W/prism_a9/app_target_global.npz --frames $W/data/shape_targets/frames --test_list $W/data/fMRI-Shape/annotations/core_test_list.txt --seeds 42 --out $S3/ana_s42.json 2>&1 | grep -aE "^\[|DONE|Error"; }
done
$PY $A/code/prism_fmri/a14_s3_ana.py --G $G --app_npz $W/prism_a9/app_target_global.npz --frames $W/data/shape_targets/frames --test_list $W/data/fMRI-Shape/annotations/core_test_list.txt --out $S3/ana.json 2>&1 | grep -aE "^\[|DONE|Error"
echo "=== A14_S3_GEN_DONE $(ts)"
# 2. 시드 42 밝기 후처리 · 8지표
R2M="base_s1_42=a12_Rnb,base_s6_42=A15_nb_s6,base_s8_42=A15_nb_s8"
if [ "$(md5cmp $G/base_s6_42 ${OLD[6_42]})" != 104 ]; then
  AD=$S3/pp/base_s6 NM=A14S3_base_s6 bash $SD/a15/run_a15.sh base 6 $G/base_s6_42 ${YS[6]} 2>&1 | grep -aE "^(===|IT|EVAL)"; R2M="base_s1_42=a12_Rnb,base_s6_42=A14S3_base_s6,base_s8_42=A15_nb_s8"; fi
for k in 1 6 8; do for t in a14 shuf; do
  AD=$S3/pp/${t}_s$k NM=A14S3_${t}_s$k bash $SD/a15/run_a15.sh base $k $G/${t}_s${k}_42 ${YS[$k]} 2>&1 | grep -aE "^(===|IT|EVAL)"; R2M="$R2M,${t}_s${k}_42=A14S3_${t}_s$k"; done; done
echo "$R2M" > $S3/r2map.txt
$PY $A/code/prism_fmri/a14_s3_ana.py --G $G --app_npz $W/prism_a9/app_target_global.npz --frames $W/data/shape_targets/frames --test_list $W/data/fMRI-Shape/annotations/core_test_list.txt --seeds 42 --r2 "$R2M" --out $S3/ana_r2_s42.json 2>&1 | grep -aE "^\[Δr|DONE|Error"
echo "=== A14_S3_END $(ts)"
