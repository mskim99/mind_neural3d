#!/bin/bash
# V-18 본 생성 (11-30, Pro6000 GPU 1, 학습 없음 · fMRI 안 씀): 정답 값 조향 — ① c1 · ③ c3 · ④ c4 · ② a_m1 · a_m05 · a_p05 · a_p1 · V-18b ⑤ c5 · ⑥ c6
#  11-30 13:17 순서 변경 (총괄 인계 · 사용자 확인): 판정에 필요한 1번 먼저, GPU 1에 갈래(LANE) 최대 3개 동시 — 갈래마다 따로 띄움
#    LANE=1: 1번 c1 → c3 → c4 · LANE=2: 1번 a_m1 → a_m05 → a_p05 · LANE=3: V-18b 짧은 확인(run_v18b.sh) → 1번 a_p1 → 2번 c1
#    그 뒤 (판정 뒤): JOBS="<피험자>:<세트> …"로 직접 (예: V-18b 본 생성 LANE=3b JOBS="1:c5 1:c6", 2단계 LANE=4 JOBS="2:c3 3:c3")
#  쓸 문장은 파일럿 판정(로컬 v18_pilot_an.py) → USE (예: USE="pc2=pc2_b,low=low_a,mid=mid_a,high=high_b")
#  형상 · seed · 기준 문장 · 방향 보정 = V-13 기존 Ours 재사용 → 세트마다 생성 → 회전(yawsel) → 진단 렌더 → 반응 · 질감 표 → 갈래 끝에 묶음 v18_L<갈래>.tar
#  갈래마다 다른 생성 잠금 파일(GEN_LOCK) — 같은 GPU에 생성 여러 개 (남은 메모리 19 GB 확인은 그대로)
#  8지표(확인용)는 판정 뒤 고른 구성만 따로
# 필요 용량 (V-13 실측 기준 추정): 세트마다 약 0.46 GB
# 사용: LANE=1 USE="…" nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_v18.sh > /home/oem/jhj/MinD-3D++/logs/v18_L1.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; USE=${USE:?USE 필요 (파일럿 판정)}; LANE=${LANE:?LANE 필요}
case "$LANE" in 1) D_JOBS="1:c1 1:c3 1:c4";; 2) D_JOBS="1:a_m1 1:a_m05 1:a_p05";; 3) D_JOBS="1:a_p1 2:c1";; *) D_JOBS="";; esac
JOBS=${JOBS:-$D_JOBS}; [ -n "$JOBS" ] || { echo "JOBS 없음"; exit 1; }
export GEN_LOCK=$W/gpu_heavy_v18_L$LANE.lock; B_SCALES=${B_SCALES:-$W/prism_v18/v18b/s01/scales.json}
H=$W/prism_v18; mkdir -p $H
TM=microsoft/TRELLIS-text-base
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
diag() { (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $1 --out $2) 2>&1 | grep -E "DONE|Error"; }
freewait() { until [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
B_() { echo $W/prism_branch/subs/fullausvp/sub-000$1_keep; }; Y_() { echo $W/prism_yaw/br_fullausvp_s$1; }
for j in $JOBS; do k=${j%%:*}; for f in $(B_ $k)/prompt_text.json $(Y_ $k)/yawsel.json; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done; done
for f in $PR/v18_steer.py $PR/v18b_steer.py $PR/data/v18/targets.json $PR/data/v18/cands.json $PR/data/v18b/pairs.json $DR/annotations/core_test_list.txt; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
# WAIT_LANES=N (11-30): 돌고 있는 갈래(로그에 "V-18 시작"이 있고 V18_LANE_DONE이 없는 v18_L*.log, 자기 것 빼고)가 N개 밑이 될 때까지 기다렸다 시작 — 빈 자리가 나면 바로 붙이기
if [ -n "${WAIT_LANES:-}" ]; then
  running() { for f in $W/logs/v18_L*.log; do [ "$f" = "$W/logs/v18_L$LANE.log" ] && continue; grep -aq "V-18 시작" $f && ! grep -aq V18_LANE_DONE $f && echo $f; done | wc -l; }
  echo "=== 빈 자리 기다림 (갈래 $LANE, 돌고 있는 갈래 $(running)개, $WAIT_LANES개 밑이면 시작) $(date +%H:%M:%S)"
  while [ $(running) -ge $WAIT_LANES ]; do sleep 60; done
fi
echo "=== V-18 시작 $(date +%H:%M:%S) | 갈래 $LANE | 할 것 $JOBS | USE $USE | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
one() {   # one <k> <세트>
  local k=$1 n=$2 s=s0$1 O=$H/s0$1; local TOK=$(B_ $k)/tokens P0=$(B_ $k)/prompt_text.json SEL=$(Y_ $k)/yawsel.json; mkdir -p $O/$n $O/diag $O/react
  if [[ $n == c5 || $n == c6 ]]; then   # V-18b 이미지 쌍 (배율 = 짧은 확인의 scales.json)
    [ -f $B_SCALES ] || { echo "없음 $B_SCALES (V-18b 짧은 확인 먼저)"; return; }
    [ -f $O/runs_$n.json ] || $PY -I $PR/v18b_steer.py --mode main --sets $n --scales $B_SCALES --targets $PR/data/v18/targets.json --cands $PR/data/v18/cands.json \
        --pairs $PR/data/v18b/pairs.json --base_prompt $P0 --test_list $DR/annotations/core_test_list.txt --frames $TGT/frames --out $O/runs_$n.json | grep V18B_STEER
  else
    [ -f $O/runs_$n.json ] || $PY -I $PR/v18_steer.py --mode main --sets $n --use "$USE" --targets $PR/data/v18/targets.json --cands $PR/data/v18/cands.json \
        --base_prompt $P0 --test_list $DR/annotations/core_test_list.txt --out $O/runs_$n.json | grep V18_STEER
  fi
  wait_gpu_free v18_${n}_$s; freewait 19000
  echo "=== ${n}_$s 생성 시작 $(date +%H:%M:%S)"
  [ $(cnt $O/$n/glb/$n) -ge 104 ] || trel gen --pred $TOK --slat_text $P0 --steer_runs $O/runs_$n.json --text_model $TM --out $O/$n/glb | grep -E "GEN_DONE|Error|없음|Traceback"
  $PY $PR/yaw_apply.py --glb $O/$n/glb/$n --sel $SEL --out $O/$n/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ $(ls $O/diag/${n}_$s 2>/dev/null | wc -l) -ge 104 ] || diag $O/$n/yawg $O/diag/${n}_$s
  $PY -I $PR/v8_react_feat.py --diag $O/diag --sets ${n}_$s --out $O/react | grep REACT
  $PY -I $PR/v10_render_tex.py --diag $O/diag --sets ${n}_$s --out $O/react | grep TEX
  echo "STEER|${n}_$s|GLB $(cnt $O/$n/glb/$n)|진단 $(ls $O/diag/${n}_$s 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
}
[ "$LANE" = 3 ] && [ -z "${SKIP_B:-}" ] && bash $PR/scripts/run_v18b.sh   # V-18b 짧은 확인 먼저 (본 생성 배율 · 뺄 조건을 정하는 재료, 판정은 로컬)
for j in $JOBS; do one ${j%%:*} ${j#*:}; done
TAR=$H/v18_L$LANE.tar; L=""
for j in $JOBS; do k=${j%%:*}; n=${j#*:}; L="$L $(cd $W && ls -d prism_v18/s0$k/runs_$n.json prism_v18/s0$k/react/*_${n}_s0$k.npz prism_v18/s0$k/diag/${n}_s0$k 2>/dev/null | tr '\n' ' ')"; done
cd $W && tar cf $TAR $L
echo "=== V18_LANE_DONE|갈래 $LANE|$JOBS|$(date +%H:%M:%S) | $(ls -la $TAR | awk '{print $5" "$9}') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
