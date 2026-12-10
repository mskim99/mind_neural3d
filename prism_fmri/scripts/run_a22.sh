#!/bin/bash
# A-22 (12-11 총괄 인계 · 사용자 확인 00:21): Appearance 세밀함 고유 기여 — ⓪ 고유 판독(7명, 학습 · 생성 없음) + ① 생성 3세트(피험자 1 test 104) + 손잡이 예시
#  ① 세트 (모두 5090 · 같은 토큰(P-10 1번 keep, AB-3과 같음) · 같은 문장(from4090) · seed 42 · 얼린 TRELLIS · 밝기 β 0.6, 세밀함 α만 다름):
#    br = 갈래 값(기준 a18_s3_b06을 5090에서 다시) · cx = 피질 원 신호 값 · cxsh = cx를 범주 안에서 섞음 / 조향 없음 = AB-3 noA (이미 있음)
#  방향 보정: 네 세트 모두 AB-3 noA의 yawsel 하나 (외형만 다르고 형상 단계는 같음) → 8지표 · CLIP + 진단 렌더 세밀함
#  생성은 gpu_heavy.lock으로 AB-3p 생성과 줄을 섬. GPU 0만
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a22.sh > /home/oem/jhj/MinD-3D++/logs/a22.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; DR=$W/data/fMRI-Shape
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
T=$W/prism_a22; G=$W/prism_g20k/from4090; CK=$W/ckpt4090/p10/model_final_5090.pt; TK=$W/prism_ab3/infer/sub-0001_keep_offA/tokens
YS_P10=$W/prism_ab3/out/yawsel_noA.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
for f in $CK $YS_P10 $G/prompt_text.json $G/runs_s3_b06_0.6.json $W/tmp/v5_feat.npz $W/data/shape_targets/app_target.npz $W/prism_a9/app_target_global.npz; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ $(ls $TK | wc -l) -eq 104 ] || { echo "토큰 모자람 — 멈춤"; exit 1; }
mkdir -p $T/read $T/in $T/diag $T/react
echo "=== A-22 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
# ⓪ 판독 (+ ㉠ 값)
if [ ! -f $T/read/a22_sub-0008.npz ]; then freewait 9000
  (cd $W/run && $PY $PR/a22_read.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --tgt $W/prism_a9/app_target_global.npz --tgt_head $W/data/shape_targets/app_target.npz --v5 $W/tmp/v5_feat.npz --out $T/read) 2>&1 | grep -aE "A22_|Error|Traceback|assert"; fi
[ -f $T/read/a22_sub-0001.npz ] || { echo "판독 실패 — 멈춤"; exit 1; }
ls $TK | sed "s/.npy$//" > $T/in/names.txt
$PY $PR/a22_prep.py $G/runs_s3_b06_0.6.json $T/read/a22_sub-0001.npz $T/in
# ① 생성: 세 세트(한 번 띄움) → 손잡이 예시
gen() { if [ $(ls $T/raw/*/*/*.glb 2>/dev/null | wc -l) -lt 312 ]; then echo "GEN|a22|start(잠금 대기 포함)|$(date +%H:%M:%S)"
    mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $TK --gen_names $T/in/names.txt --slat_text $G/prompt_text.json --steer_runs $T/in/runs_a22.json --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $T/raw > $T/in/gen.log 2>&1; fi
  for s in br cx cxsh; do S=$T/in/$s; mkdir -p $S; ln -sfn $T/raw/$s $S/gen; ln -sfn $TK $S/tokens; (cd $S/gen && sha256sum */*.glb > $S/glb.sha256); echo "GEN|$s|$(ls $S/gen/*/*.glb | wc -l) / 104|$(date +%H:%M:%S)"; done
  if [ $(ls $T/raw_knob/*/*/*.glb 2>/dev/null | wc -l) -lt $(( 2 * $(wc -l < $T/in/knob_names.txt) )) ]; then
    mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $TK --gen_names $T/in/knob_names.txt --slat_text $G/prompt_text.json --steer_runs $T/in/runs_knob.json --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $T/raw_knob > $T/in/gen_knob.log 2>&1; fi
  echo "GEN|knob|$(ls $T/raw_knob/*/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"; }
gen &
# ② 평가: 8지표 · CLIP (evalset, yawsel = noA 것) → 진단 렌더 세밀함
for s in br cx cxsh; do until ready $T/in/$s; do sleep 60; done; evalset $T $T/in/$s a22_$s p10
  [ "$(ls $T/diag/$s/*/5.png 2>/dev/null | wc -l)" -ge 104 ] || mgpy $PR/v8_diag_render.py --glb $T/yawg_$s --out $T/diag/$s 2>&1 | grep -aE "DONE|Error"; done
wait
for t in knob_m1 knob_p1; do $PY $PR/yaw_apply.py --glb $T/raw_knob/$t --sel $YS_P10 --out $T/yawg_$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  mgpy $PR/v8_diag_render.py --glb $T/yawg_$t --out $T/diag/$t 2>&1 | grep -aE "DONE|Error"; done
$PY $PR/v8_react_feat.py --diag $T/diag --sets br,cx,cxsh --out $T/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
(cd $W && tar cf $T/a22.tar prism_a22/read prism_a22/in/*.json prism_a22/in/knob_names.txt prism_a22/react prism_a22/out prism_a22/clip prism_a22/diag)
echo "=== A22_DONE $(date '+%m-%d %H:%M:%S')"
