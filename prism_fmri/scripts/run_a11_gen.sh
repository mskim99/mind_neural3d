#!/bin/bash
# A-11 ② (12-04, 5090 GPU 0, 총괄 인계 · 사용자 확인 19:13): 세밀함 예측을 피질 전체 원 신호 · 커널 릿지(①에서 1번 category 안 s₁ 최고, test · train 5겹 밖 둘 다)로 바꿔 생성 — 세트 r_raw
#  run_a9.sh와 같은 절차: a7_mix_json.py(원형 μ± = 학습 정답 s₁ 부호 두 그룹 평균, τ = 1번 train 예측 |w| 중앙값 0.5 — train 예측은 커널 릿지 5겹 밖 예측)
#  → A-4 바탕(S-3 토큰 · 같은 문장 · 미세조정 생성기 ft_A 4000 · seed 42 → 형상 구조 같음)에서 외형 단계만 두 문장 임베딩 보간
#  → 방향 보정(A-4 1번 yawsel) → 진단 렌더 · 반응 특징 → 8지표 + CLIP 범주
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a11_gen.sh > /home/oem/jhj/MinD-3D++/logs/a11_gen.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'grep -aE "A11G|GEN|GLB|CV|Error" /home/oem/jhj/MinD-3D++/logs/a11_gen.log | tail; ls /home/oem/jhj/MinD-3D++/prism_a11/gen/r_raw | wc -l'
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a11; G=$W/prism_a4; I=$G/in; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; t=r_raw; E=a11_s1_$t; mkdir -p $A/gen $A/yawg $A/diag $A/react $A/clip
FT=$I/ft_A/ft_4000.pt; TK=$I/tokens/s1; PT=$I/s1/prompt_text.json; ST=$I/s1/steer.json; YS=$G/yaw/s1/yawsel.json; TG=$W/prism_a9/app_target_global.npz
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
for f in $FT $PT $ST $YS $TG $A/pred_sub-0001.npz; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
echo "=== A-11 ② 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
# 1번 피질 전체 · 커널 릿지 예측 → comp (train = 5겹 밖 예측, 정답 있는 물체만)
$PY - <<EOF
import numpy as np
Z = np.load('$A/pred_sub-0001.npz'); m = Z['ok_tr'].astype(bool)
np.savez('$A/comp_train_rraw.npz', name=Z['name_tr'][m], app=Z['cortex_kr_tr'][m].astype(np.float32))
np.savez('$A/comp_test_rraw.npz', name=Z['name_te'], app=Z['cortex_kr_te'].astype(np.float32)); print('A11G_COMP train', int(m.sum()), 'test', len(Z['name_te']))
EOF
$PY $PR/a7_mix_json.py --test_comp $A/comp_test_rraw.npz --train_comp $A/comp_train_rraw.npz --tgt $TG --prompt $PT --steer $ST --out $A/mix_rraw | cut -c1-600
cp $A/mix_rraw/mix_fmri.json $A/mix_$t.json
wait_gpu_free a11_gen; until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 22000 ]; do sleep 30; done
echo "GEN|$t|start|$(date +%H:%M:%S)"
cd $W/run && mgpy $PR/trellis_tools.py gen --pred $TK --slat_text $PT --slat_mix $A/mix_$t.json --text_model $TM --ss_ft $FT --out $A/gen/$t > $A/gen/$t.log 2>&1
grep -aE "GEN_DONE|임베딩 보간|형상 flow|Error|Traceback" $A/gen/$t.log | head -4
echo "GLB|$t|$(ls $A/gen/$t/*/*.glb 2>/dev/null | wc -l)/104|$(date +%H:%M:%S)"
$PY $PR/yaw_apply.py --glb $A/gen/$t --sel $YS --out $A/yawg/$t | grep -o "YAWAPPLY_DONE [0-9]*개"
mgpy $PR/v8_diag_render.py --glb $A/yawg/$t --out $A/diag/$t 2>&1 | grep -aE "DONE|Error"
$PY $PR/v8_react_feat.py --diag $A/diag --sets $t --out $A/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
[ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $A/yawg/$t glb 0 > $F/logs/eval_$E.log 2>&1
mgpy $PR/d1_clip.py --out $A/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
cp $V/out/$E/values.txt $A/values_$t.txt 2>/dev/null
(cd $W && tar cf $A/a11_gen.tar prism_a11/mix_$t.json prism_a11/mix_rraw prism_a11/values_$t.txt prism_a11/react/react_$t.npz prism_a11/clip/$t.json prism_a11/gen/$t.log prism_a11/diag/$t)
echo "CV|$t | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
echo "=== A11_GEN_DONE $(date +%H:%M:%S)"
