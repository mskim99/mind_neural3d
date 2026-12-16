#!/bin/bash
# AB-3p · P-12 평가 (12-11 06:10, 원래 스크립트 평가 루프 · eval_fix · eval_retry를 대신함 — 그것들은 사용자 kill 뒤에 이것만 띄움)
# 고친 점: ① yawsel에 --trellis_repo (4090) ② yawsel은 DINO만 GPU에(trellis_tools.py 12-11, 결과 같음 10/10 확인)
#          ③ 렌더 · yawsel이 N개 다 됐는지 확인(AP_noP 렌더가 40/104에서 끊겨 yawsel 39개로 평가된 일) — 모자라면 렌더 채우고 다시, 불완전한 산출물은 _partial로 옮겨 둠
#          ④ GPU는 0 · 3 중 빈 메모리 큰 쪽(다른 사람 없을 때), 실패하면 5분 뒤 다시
# 사용: eval_ab3p_p12_4090.sh ab3p | p12   (세트는 생성이 끝나는(glb.sha256) 차례로)
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval; DR=$W/data/fMRI-Shape
source $PR/scripts/common.sh > /dev/null
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
declare -A LS=([AP]=$DR/annotations/core_test_list.txt [APAC]=$DR/annotations/apac_sub0011_list.txt) NN=([AP]=104 [APAC]=220)
M=$1
if [ "$M" = ab3p ]; then T=$W/prism_ab3p; PFX=ab3p4090_; SETS="AP_keep AP_noP"   # 12-11 11:04 총괄: APAC 기준은 5090 값(형태 지표) → 4090은 AP 두 세트만
elif [ "$M" = p12side ]; then T=$W/prism_p12; PFX=p12_; SETS="APAC_C"   # 12-11 13:35 비게 된 GPU로 ㉠ APAC만 먼저 (본 프로세스는 마지막에 끝난 것 건너뜀)
else T=$W/prism_p12; PFX=p12_; SETS="AP_B AP_C AP_A APAC_B APAC_C APAC_A"; fi
pickgpu() { local need=${1:-4000}
  while true; do best=""; bf=0
    for g in 0 3; do [ -n "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] && continue
      f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -gt "$bf" ] && { bf=$f; best=$g; }; done
    [ -n "$best" ] && [ $bf -ge $need ] && { echo $best; return; }; sleep 120; done; }
nyaw() { [ -f $1 ] && python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $1 || echo 0; }
nrend() { local c=0; for d in $1/*/; do [ -f $d/11.png ] && c=$((c+1)); done; echo $c; }
aside() { [ -e $1 ] && mv $1 ${1}_partial_$(date +%H%M) && echo "  옮김 $1 → _partial"; }
echo "=== AB-3p · P-12 평가($M) 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)+yawsel메모리"
done_sets=""
while true; do left=0
 for t in $SETS; do case " $done_sets " in *" $t "*) continue;; esac; left=1
  X=${t%_*}; N=${NN[$X]}; St=$T/in/$t; E=$PFX$t; Y=$T/yaw_$t; O=$V/out/$E
  [ -f $St/glb.sha256 ] || continue
  echo "SET|$t | 시작 $(date +%H:%M:%S)"
  # ① 렌더 (있는 것은 render.py가 건너뜀)
  mkdir -p $Y; ls $St/gen/*/*.glb > $Y/list.txt
  for k in 1 2 3; do r=$(nrend $Y/render); [ $r -ge $N ] && break; g=$(pickgpu 3000); echo "  렌더 $r / $N → 채움(시도 $k, GPU $g)"
    CUDA_VISIBLE_DEVICES=$g $CPU $FE_BLENDER -b -t 5 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5; done
  r=$(nrend $Y/render); [ $r -ge $N ] || { echo "렌더 $r / $N — 멈춤 $E"; done_sets="$done_sets $t"; continue; }
  # ② yawsel (N개 아니면 옮기고 다시 — 뒤 산출물도 같이 옮김)
  if [ $(nyaw $Y/yawsel.json) -lt $N ]; then
    [ -f $Y/yawsel.json ] && { echo "  yawsel $(nyaw $Y/yawsel.json) / $N — 다시"; aside $Y/yawsel.json; aside $T/yawg_$t; aside $O; }
    for k in $(seq 1 12); do g=$(pickgpu 3000); echo "  yawsel 시도 $k GPU $g $(date +%H:%M:%S)"
      (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/trellis_tools.py yawsel --trellis_repo $MG/repo/third_party/TRELLIS --frames $Y/render --pred $St/tokens --out $Y --nview 12 2>&1 | grep -E "YAWSEL_DONE|Error|없음" | tail -2)
      [ $(nyaw $Y/yawsel.json) -ge $N ] && break; sleep 300; done
  fi
  [ $(nyaw $Y/yawsel.json) -ge $N ] || { echo "yawsel $(nyaw $Y/yawsel.json) / $N — 멈춤 $E"; done_sets="$done_sets $t"; continue; }
  # ③ 방향 적용
  [ $(ls $T/yawg_$t/*/*.glb 2>/dev/null | wc -l) -ge $N ] || $CPU $PY $PR/yaw_apply.py --glb $St/gen --sel $Y/yawsel.json --out $T/yawg_$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  cp $Y/yawsel.json $T/out/yawsel_$t.json
  # ④ 지표
  for k in $(seq 1 6); do [ -f $O/values.txt ] && break; g=$(pickgpu 5000); echo "  평가 시도 $k GPU $g $(date +%H:%M:%S)"
    if [ $X = AP ]; then $CPU bash $V/run_eval.sh $E $T/yawg_$t glb $g > $T/logs/eval_$t.log 2>&1
      grep -q "^CD" $O/values.txt 2>/dev/null || { [ -f $O/values.txt ] && mv $O/values.txt $O/values_fail_$k.txt; }
    else mkdir -p $O/logs; F="+x,+y,+z"
      awk -F/ -v d="$T/yawg_$t" 'NF{u=$2; sub(/\r$/,"",u); print u"\t"d"/"u"/"u".glb"}' ${LS[$X]} > $O/pairs.tsv; echo "$F" > $O/frame.txt
      (cd $V/scripts && CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY -I dist.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O --workers 5 > $O/logs/dist.log 2>&1)
      CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY $V/scripts/fpd.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O/fpd.json > $O/logs/fpd.log 2>&1 && \
      $FE_PY $V/scripts/collect.py --out $O > $O/values.txt.tmp && grep -q "^CD" $O/values.txt.tmp && mv $O/values.txt.tmp $O/values.txt; fi
    [ -f $O/values.txt ] || sleep 300; done
  [ -f $O/values.txt ] || { echo "평가 6번 실패 $E — 멈춤"; done_sets="$done_sets $t"; continue; }
  if [ $X = AP ]; then g=$(pickgpu 3000); (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/d1_clip.py --out $T/clip --dirs $t=$O/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1)
    $CPU $PY $PR/scripts/a17_lstat.py $O/render_R2 --json $T/out/L_$t.json > /dev/null
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  else echo "CV|$E | 물체 $(wc -l < $O/pairs.tsv) | $(grep -E '^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; fi
  cp $O/values.txt $T/out/values_$t.txt; cp $O/dist_perobj.csv $T/out/dist_perobj_$t.csv 2>/dev/null; echo "=== SET_DONE $t $(date +%H:%M:%S)"
  done_sets="$done_sets $t"
 done
 [ $left = 0 ] && break; sleep 120
done
if [ "$M" = p12side ]; then :
elif [ "$M" = ab3p ]; then
  (cd $W && tar cf $T/ab3p_4090.tar prism_ab3p/out prism_ab3p/clip prism_ab3p/json $(ls prism_ab3p/infer/*/components.npz)) && (cd $V/out && for c in keep noP; do tar rf $T/ab3p_4090.tar ab3p4090_AP_$c/render_R2/*/0.png; done)
else
  (cd $W && tar cf $T/p12_4090.tar prism_p12/out prism_p12/clip prism_p12/json prism_p12/check $(ls prism_p12/infer/*/head*/components.npz 2>/dev/null)) && (cd $V/out && for c in A B C; do tar rf $T/p12_4090.tar p12_AP_$c/render_R2/*/0.png; done)
fi
echo "=== EVAL_${M}_DONE $(date '+%m-%d %H:%M:%S')"
