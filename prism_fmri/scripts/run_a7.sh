#!/bin/bash
# A-7 (12-03, 총괄 인계 · 사용자 확인 11:44, Pro6000 예외 1회, GPU 1, 학습 없음): 받은 문서 Appearance 방식 — 원형 거리 가중 + 두 문장 임베딩 보간
#  바탕 = 기준 인코더 S-3의 피험자 1번 test 104개 토큰 · 같은 문장 "a {예측 범주}"의 범주 · seed 42 (형상 단계는 같은 seed라 조향 없음 · 지금 방식과 같은 구조, 얼린 생성기)
#  ① S-3로 1번 학습 물체 추론(τ를 학습 물체 예측으로만 정하려고) ② a7_mix_json.py → τ · w ③ 세트마다 외형 단계만 바꿔 생성 → 방향 보정(S-3 조향 없음의 yawsel 그대로)
#     → 진단 렌더 → 반응 특징 → 묶음 a7_<세트>.tar, 세트 순서 ㉮ fmri → ㉯ gt → ㉰ neutral. 8지표 없음
#  비교(새로 안 만듦): 조향 없음 = prism_yaw/br_s3_s1, 지금 방식 = prism_s3/s1 (react · diag는 그 묶음에 있음) — GLB 덩어리 수만 같이 셈
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a7.sh > /home/oem/jhj/MinD-3D++/logs/a7.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; A=$W/prism_a7; mkdir -p $A/react
CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final.pt; D=$W/prism_branch/subs/s3/sub-0001_keep; Y=$W/prism_yaw/br_s3_s1; S3=$W/prism_s3/s1
TM=microsoft/TRELLIS-text-base; export GEN_LOCK=$W/gpu_heavy_a7.lock
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
mgpy() { (cd $MG && source $MG/mg_guard.sh >/dev/null && python "$@"); }
for f in $CK $D/components.npz $D/prompt_text.json $Y/yawsel.json $S3/steer.json $TGT/app_target.npz; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
[ $(ls $D/tokens | wc -l) -ge 104 ] || { echo "토큰 없음 $D/tokens"; exit 1; }
echo "=== A-7 시작 $(date +%H:%M:%S) | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
wait_gpu_free a7
cd $W/run
I=$A/infer_train/sub-0001_keep
[ -f $I/components.npz ] || $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001 --split train --perceptive keep --out $A/infer_train > $W/logs/a7_infer.log 2>&1
echo "INFER|train|$(ls $I/tokens 2>/dev/null | wc -l)|$(grep -aoE '범주 정확도 [0-9.]+' $W/logs/a7_infer.log | tail -1)|$(date +%H:%M:%S)"
$PY $PR/a7_mix_json.py --test_comp $D/components.npz --train_comp $I/components.npz --tgt $TGT/app_target.npz --prompt $D/prompt_text.json --steer $S3/steer.json --out $A | cut -c1-600
glbstat() {   # <태그> <glb 폴더>: 물체마다 면 수 · 덩어리 수(면 연결) → $A/glbstat_<태그>.json
  $PY -c "
import glob, json, os, trimesh, numpy as np
R = {}
for f in sorted(glob.glob('$2/*/*.glb')):
    m = trimesh.load(f, force='mesh'); n = len(m.faces)
    R[os.path.basename(f)[:-4]] = {'faces': int(n), 'comp': int(len(trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(n), min_len=1))) if n else 0}
json.dump(R, open('$A/glbstat_$1.json', 'w')); print('GLBSTAT', '$1', len(R), 'comp 중앙값', float(np.median([v['comp'] for v in R.values()])) if R else -1)"
}
[ -f $A/glbstat_ns.json ] || glbstat ns $Y/glb; [ -f $A/glbstat_st.json ] || glbstat st $S3/yawg
for c in fmri gt neutral; do O=$A/$c; mkdir -p $O
  echo "=== $c 생성 $(date +%H:%M:%S)"; wait_gpu_free a7_$c
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || trel gen --pred $D/tokens --slat_text $D/prompt_text.json --slat_mix $A/mix_$c.json --text_model $TM --out $O/glb > $O/gen.log 2>&1
  grep -aE "GEN_DONE|Error|Traceback|A-7" $O/gen.log | head -3
  $PY $PR/yaw_apply.py --glb $O/glb --sel $Y/yawsel.json --out $O/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ $(ls $A/diag/$c 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/v8_diag_render.py --glb $O/yawg --out $A/diag/$c 2>&1 | grep -E "Error"
  $PY -I $PR/v8_react_feat.py --diag $A/diag --sets $c --out $A/react | grep -c REACT
  $PY -I $PR/v10_render_tex.py --diag $A/diag --sets $c --out $A/react | grep -c TEX
  glbstat $c $O/yawg
  (cd $W && tar cf $A/a7_$c.tar prism_a7/mix_$c.json prism_a7/a7_stats.json prism_a7/glbstat_*.json prism_a7/react/*_$c.npz prism_a7/$c/gen.log prism_a7/diag/$c)
  echo "=== A7_DONE|$c|$(date +%H:%M:%S) | 물체 $(ls $O/yawg/*/*.glb 2>/dev/null | wc -l)/104 | 물체당 $(grep -aoE '\] [0-9a-f]+ [0-9.]+s' $O/gen.log | awk '{s+=$3; n++} END {if (n) printf "%.1f s", s/n}') | $(du -h $A/a7_$c.tar | cut -f1)"
done
echo "=== A7_ALL_DONE $(date +%H:%M:%S)"
