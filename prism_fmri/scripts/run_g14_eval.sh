#!/bin/bash
# G-14 평가 (12-08, 5090 GPU 0, 총괄 인계 · 사용자 확인 12-08 13:09): 검색한 train GT 구조를 출발점으로 쓴 세트(prism_g14/in/<세트>/)의 8지표
#  A-18 평가 세트 3개가 끝난 뒤 시작(㉣은 4090 읽기 기준 미달로 안 옴). 형상이 바뀌므로 세트마다 기준 절차로 방향(자기 토큰 대 12방위 렌더 yawsel)
#  토큰: 세트 폴더에 tokens/가 있으면 그것, 없으면 P-10 토큰(같은 조건 토큰 — 형상 출발점만 다름)
#  세트 3개 끝나면 멈춤
# 사용: nohup bash .../run_g14_eval.sh > /home/oem/jhj/MinD-3D++/logs/g14_eval.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
T=$W/prism_g14; mkdir -p $T/out $T/clip; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
echo "=== G-14 평가 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until [ $(ls $W/prism_a18/out/*.done 2>/dev/null | wc -l) -ge 3 ] || grep -q "A18_DONE" $W/logs/a18_eval.log 2>/dev/null; do sleep 60; done
echo "=== A-18 세트 3개 끝 확인 → G-14 $(date +%H:%M:%S)"
done_n=0
while [ $done_n -lt 3 ]; do
  for S in $T/in/*/; do S=${S%/}; s=$(basename $S); E=g14_$s
    [ -f $T/out/$s.done ] && continue
    G=$S; [ -d $S/gen ] && G=$S/gen
    n=$(ls $G/*/*.glb 2>/dev/null | wc -l); [ $n -ge 104 ] || continue
    SH=$(ls $S/*.sha256 2>/dev/null | grep -i glb | head -1); [ -n "$SH" ] || continue
    bad=$(cd $G && sha256sum -c --quiet $SH 2>&1 | wc -l); echo "SET|$s|GLB $n|sha 불일치 $bad줄|$(date +%H:%M:%S)"
    [ $bad -eq 0 ] || { echo "SET|$s|sha 불일치 — 건너뜀"; touch $T/out/$s.done; done_n=$((done_n+1)); continue; }
    TK=$S/tokens; [ -d $TK ] || TK=$W/prism_p10/in/tokens; echo "SET|$s|토큰 $TK"
    wait_gpu_free $E
    Y=$T/yaw_$s; mkdir -p $Y
    if [ ! -f $Y/yawsel.json ]; then ls $G/*/*.glb > $Y/list.txt
      $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
      freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
    [ -f $Y/yawsel.json ] || { echo "SET|$s|yawsel 없음 — 건너뜀"; continue; }
    [ $(ls $T/yawg_$s/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $PY $PR/yaw_apply.py --glb $G --sel $Y/yawsel.json --out $T/yawg_$s | grep -o "YAWAPPLY_DONE [0-9]*개"
    [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg_$s glb 0 > $F/logs/eval_$E.log 2>&1
    mgpy $PR/d1_clip.py --out $T/clip --dirs $s=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    cp $V/out/$E/values.txt $T/out/values_$s.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_$s.csv; cp $Y/yawsel.json $T/out/yawsel_$s.json
    echo "CV|$s | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
    touch $T/out/$s.done; done_n=$((done_n+1))
    (cd $W && tar cf $T/g14_$s.tar prism_g14/out prism_g14/clip $(ls -d prism_g14/in/$s/*.json 2>/dev/null)) && (cd $V/out && tar rf $T/g14_$s.tar $E/render_R2/*/0.png)
    echo "=== G14_SET_DONE $s $(date +%H:%M:%S)"
  done
  [ $done_n -ge 3 ] || sleep 60
done
echo "=== G14_DONE $(date +%H:%M:%S)"
