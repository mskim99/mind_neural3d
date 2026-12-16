#!/bin/bash
# Base 평가 (한 세트): 12방위 렌더 → 방향 보정 yawsel(그 피험자 test 토큰) → yaw_apply → 8지표(fair_eval run_eval.sh, R2) → CLIP 범주
# 사용: GLB=<base_gen 출력 glb> TOK=<test 토큰> NAME=<세트 이름> OUT=<출력> [YS=<이미 있는 yawsel.json — 주면 12방위 렌더 · yawsel 건너뜀>] bash base_eval.sh
# 필요: FE=<fair_eval 저장소 (scripts/render.py · run_eval.sh)> · FE_BLENDER · FE_PY (평가 환경은 이 저장소 밖)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
Y=$OUT/yaw; mkdir -p $Y
if [ -z "$YS" ]; then
  ls $GLB/*/*.glb > $Y/list.txt
  $FE_BLENDER -b -t 4 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0
  wait_gpu_free base_yaw; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TOK --out $Y --nview 12; YS=$Y/yawsel.json
fi
$W/venv/bin/python $PR/yaw_apply.py --glb $GLB --sel $YS --out $Y/glb
wait_gpu_free base_eval; bash $FE/run_eval.sh $NAME $Y/glb glb ${EVAL_GPU:-0}   # EVAL_GPU: 렌더 · 텍스처 지표 GPU 번호 (기본 0)
mgpy $PR/d1_clip.py --out $OUT/clip --dirs $NAME=$FE/out/$NAME/render_R2
echo "BASE_EVAL $NAME"; grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE/out/$NAME/values.txt
