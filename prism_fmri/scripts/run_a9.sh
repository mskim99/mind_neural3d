#!/bin/bash
# A-9 (12-03, 5090 GPU 0, 총괄 인계 · 사용자 확인 16:59 + 17:00 고침): 문서 방식에서 디테일 정답의 category 평균을 빼지 않으면 (피험자 1번 test 104개)
#  ① a9_app.py: 정답 전체 표준화 → Detail Regressor(AppHead)만 다시 학습(S-3 고정) → 읽기 표 (A9_READ)
#  ② a7_mix_json.py(A-7과 같은 규칙: 원형 μ± = 학습 물체 정답 s₁ 부호 두 그룹 평균, τ = 1번 학습 물체 fMRI 예측 |w| 중앙값 0.5)로 w → mix_fmri(㉯) · mix_gt(㉱)
#  ③ 세트 ㉯ g_fmri → ㉱ g_gt → ㉮ a7(A-7 mix_fmri.json 그대로) : A-4 바탕(S-3 토큰 · 같은 문장 · 미세조정 생성기 ft_A 4000 · seed 42 → 형상 구조 같음)에서 외형 단계만 두 문장 임베딩 보간
#     → 방향 보정(A-4 1번 yawsel 그대로) → 진단 렌더 · 반응 특징 → 8지표 + CLIP 범주 (세트마다 생성 끝나는 대로 뒤에서, 다음 세트 생성은 안 기다림)
#  비교(새로 안 만듦): 조향 없음 = prism_a4 s1_base, 지금 방식 = s1_p1 (8지표 fair_eval/out/a4_s1_{base,p1})
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a9.sh > /home/oem/jhj/MinD-3D++/logs/a9.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a9; G=$W/prism_a4; I=$G/in; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; mkdir -p $A/gen $A/yawg $A/diag $A/react $A/clip
FT=$I/ft_A/ft_4000.pt; TK=$I/tokens/s1; PT=$I/s1/prompt_text.json; ST=$I/s1/steer.json; YS=$G/yaw/s1/yawsel.json
CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final.pt
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
for f in $FT $PT $ST $YS $CK $TGT/app_target.npz $W/prism_v9/v9_feat.npz $W/prism_v9/v5_feat.npz $A/mix_a7.json; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ $(ls $TK | wc -l) -ge 104 ] || { echo "토큰 없음 $TK — 멈춤"; exit 1; }
echo "=== A-9 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | ft_A $(md5sum < $FT | cut -c1-8) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
cd $W/run
if [ ! -f $A/a9_read.json ]; then
  wait_gpu_free a9_read; freewait 8000
  $PY $PR/a9_app.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --v9 $W/prism_v9/v9_feat.npz --v5 $W/prism_v9/v5_feat.npz --tgt_old $TGT/app_target.npz --prompt $PT --out $A 2>&1 | grep -aE "A9_|Error|Traceback|assert"
fi
[ -f $A/a9_read.json ] || { echo "읽기 실패 — 멈춤"; exit 1; }
$PY $PR/a7_mix_json.py --test_comp $A/comp_test_global.npz --train_comp $A/comp_train_global.npz --tgt $A/app_target_global.npz --prompt $PT --steer $ST --out $A/mix_global | cut -c1-900
cp $A/mix_global/mix_fmri.json $A/mix_g_fmri.json; cp $A/mix_global/mix_gt.json $A/mix_g_gt.json
echo "=== A9_READ_DONE $(date +%H:%M:%S)"
post() {   # 세트 → 방향 보정 → 진단 렌더 · 반응 특징 → 8지표 → CLIP 범주
  local t=$1 E=a9_s1_$1
  $PY $PR/yaw_apply.py --glb $A/gen/$t --sel $YS --out $A/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  mgpy $PR/v8_diag_render.py --glb $A/yawg/$t --out $A/diag/$t 2>&1 | grep -aE "DONE|Error"
  $PY $PR/v8_react_feat.py --diag $A/diag --sets $t --out $A/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $A/yawg/$t glb 0 > $F/logs/eval_$E.log 2>&1
  mgpy $PR/d1_clip.py --out $A/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
  cp $V/out/$E/values.txt $A/values_$t.txt 2>/dev/null
  (cd $W && tar cf $A/a9_$t.tar prism_a9/a9_read.json prism_a9/mix_*.json prism_a9/mix_global prism_a9/values_$t.txt prism_a9/react/react_$t.npz prism_a9/clip/$t.json prism_a9/gen/$t.log)
  echo "CV|$t | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  echo "=== A9_SET_DONE|$t|$(date +%H:%M:%S)"; }
for t in g_fmri g_gt a7; do
  if [ $(cnt $A/gen/$t) -lt 104 ]; then
    wait_gpu_free a9_$t; freewait 22000
    echo "GEN|$t|start|$(date +%H:%M:%S)"
    mgpy $PR/trellis_tools.py gen --pred $TK --slat_text $PT --slat_mix $A/mix_$t.json --text_model $TM --ss_ft $FT --out $A/gen/$t > $A/gen/$t.log 2>&1
    grep -aE "GEN_DONE|임베딩 보간|형상 flow|Error|Traceback" $A/gen/$t.log | head -4
  fi
  echo "GLB|$t|$(cnt $A/gen/$t)/104|$(date +%H:%M:%S)"
  post $t > $W/logs/a9_post_$t.log 2>&1 &
done
wait
echo "=== A9_ALL_DONE $(date +%H:%M:%S) | $(du -sh $A | cut -f1) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
