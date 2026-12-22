#!/bin/bash
# A43 ④ test 104 (피험자 1 · 시드 42): 새 Base(A52) 점유 · 문장 위에서 외형 단계만 — off | vit <세기> | mixed <세기> (mixed = 맨 뒤 참고)
#  noise = --app_seed 42 (두 단계 한 번에 만든 A52와 같은 출발점), 방향 = A52 yawsel, 밝기 후처리 · 평가 = run_a15.sh base 그대로, 이미지 지표는 고친 GT(R2fix)로 한 번 더
#  생성(GPU)은 바로, 후처리 · 평가(CPU 위주)는 한 세트씩 (flock)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0; D=$W/prism_a43; B=$D/a52_s1; A=$D/test; L=$D/logs; T=$1; SA=$2; FILM=$D/mod/train/film_best.pt; TR=$MG/repo/third_party/TRELLIS; F=/home/oem/jhj/fair_eval; mkdir -p $A
ts() { date '+%m-%d %H:%M:%S'; }
case $T in off) X="";; vit) X="--a14_film $FILM --a14_a $B/a_vit.json --a14_sA $SA";; mixed) X="--a14_film $FILM --a14_a $D/in/a_mixed.json --a14_sA $SA";; *) exit 1;; esac
[ $T = off ] || [ -n "$SA" ] || { echo "세기 없음"; exit 1; }
[ -s $B/md5.txt ] && [ $(ls $B/occ | wc -l) = 104 ] || { echo "A52 재료 없음 — 멈춤"; exit 1; }
O=$A/gen/$T; mkdir -p $O; echo "=== A43 test $T ${SA:+세기 $SA} 시작 $(ts)"
for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a43_test
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py gen --trellis_repo $TR --pred $W/prism_p16/in/s1/test_tokens --slat_text $B/prompt_text.json --text_model microsoft/TRELLIS-text-base --seed 42 \
     --snap "90,30,-30,-90,-150,-210" --snap_only 0 --occ_in $B/occ --app_seed 42 $X --out $O) > $L/test_gen_$T.log 2>&1; done
echo "GEN|$T|$(ls $O/*/*.glb 2>/dev/null | wc -l) / 104|$(grep -a -m1 -E 'Error|Traceback' $L/test_gen_$T.log)|$(ts)"
[ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] || { echo TEST_STOP; exit 1; }
exec 9> $A/eval.lock; flock 9
AD=$A/pp_$T NM=A43_${T}_s1 bash $SD/a15/run_a15.sh base 1 $O $B/yawsel.json 2>&1 | grep -aE "^(===|R0|IT|KB|EVAL)"
E=$F/fair_eval/out/A43_${T}_s1; TORCH_HOME=$F/torch_home $F/venv/bin/python $F/fair_eval/scripts/tex.py --pred $E/render_R2 --gt $F/fair_eval/gt_render/R2fix --keys $E/keys.txt --out $E/tex_R2fix.json > $L/texfix_$T.log 2>&1
echo "TEXFIX|$T|$([ -s $E/tex_R2fix.json ] && echo 있음 || tail -1 $L/texfix_$T.log)"; echo "=== A43_TEST_END $T $(ts)"
