#!/bin/bash
# A-18 평가 (12-08, 5090 GPU 0, 총괄 인계 · 사용자 확인 12-08 11:40): 4090이 보낸 밝기 조향 세트(prism_a18/in/<세트>/)마다 P-10 방향 파일로 방향 보정 → 8지표 + CLIP + 밝기 표
#  ⓪ A-17 run이 사용자 손으로 끝난 뒤 train 200 GT 렌더를 이어서 끝내 L_train(1024) — 이미 된 물체는 건너뜀
#  ① 세트가 오는 대로(GLB 104 + sha256 일치) 평가. ㉠ ㉡ ㉢ (+ 조건부 ㉣) — 4개 끝나거나, 3개 끝나고 새 세트 없이 3시간 지나면 멈춤
# 사용: nohup bash .../run_a18_eval.sh > /home/oem/jhj/MinD-3D++/logs/a18_eval.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
T=$W/prism_a18; A17=$W/prism_a17; mkdir -p $T/out; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
YS=$W/prism_p10/yaw/yawsel.json
echo "=== A-18 평가 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
while pgrep -f run_a17.sh > /dev/null; do sleep 30; done
echo "=== A-17 run 없음 확인 $(date +%H:%M:%S) — train 200 이어서 ($(ls $A17/train_r1024 | wc -l)개 폴더 있음)"
wait_gpu_free a18
$FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $A17/train200.txt --out_root $A17/train_r1024 --res 1024 --light 8000 --camera_dist 1.5 --fov 56 \
  --views 0:30,60:30,120:30,180:30,240:30,300:30 --name shapenet 2>&1 | grep -E "FAIL" | head -5
N6=$(for d in $A17/train_r1024/*; do [ -f $d/5.png ] && echo x; done | wc -l)
echo "LTRAIN|$($PY $SD/a17_lstat.py $A17/train_r1024 --json $T/Ltrain_1024.json)|6뷰 다 있는 물체 $N6 / 200|$(date +%H:%M:%S)"
$PY $SD/a17_lstat.py $A17/train_r1024 | awk '{print $2}' > $T/Ltrain.txt
done_n=0; last=$(date +%s)
while :; do
  for S in $T/in/*/; do S=${S%/}; s=$(basename $S); E=a18_$s
    [ -f $T/out/$s.done ] && continue
    G=$S; [ -d $S/gen ] && G=$S/gen
    n=$(ls $G/*/*.glb 2>/dev/null | wc -l); [ $n -ge 104 ] || continue
    SH=$(ls $S/*.sha256 2>/dev/null | grep -i glb | head -1); [ -n "$SH" ] || continue
    bad=$(cd $G && sha256sum -c --quiet $SH 2>&1 | wc -l); echo "SET|$s|GLB $n|sha 불일치 $bad줄|$(date +%H:%M:%S)"
    [ $bad -eq 0 ] || { echo "SET|$s|sha 불일치 — 건너뜀"; touch $T/out/$s.done; continue; }
    wait_gpu_free $E
    [ $(ls $T/yawg_$s/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $PY $PR/yaw_apply.py --glb $G --sel $YS --out $T/yawg_$s | grep -o "YAWAPPLY_DONE [0-9]*개"
    [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg_$s glb 0 > $F/logs/eval_$E.log 2>&1
    mgpy $PR/d1_clip.py --out $T/clip --dirs $s=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    cp $V/out/$E/values.txt $T/out/values_$s.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_$s.csv
    $PY $SD/a17_lstat.py $V/out/$E/render_R2 --json $T/out/L_$s.json > /dev/null
    echo "CV|$s | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
    SETS=$(ls $T/out/*.done 2>/dev/null | xargs -n1 basename 2>/dev/null | sed 's/\.done$//;s/^/a18_/' | tr '\n' ' ')
    $PY $W/logs/bright_sets.py p10_s1 $SETS $E > $T/out/bright.txt 2>&1; cp $W/logs/bright_sets.json $T/out/bright_sets.json; tail -n +1 $T/out/bright.txt | grep -vE "^없음"
    touch $T/out/$s.done; done_n=$((done_n+1)); last=$(date +%s)
    (cd $W && tar cf $T/a18_$s.tar prism_a18/out prism_a18/clip prism_a18/Ltrain*.txt prism_a18/Ltrain_1024.json $(ls -d prism_a18/in/$s/*.json 2>/dev/null)) && (cd $V/out && tar rf $T/a18_$s.tar $E/render_R2/*/0.png)
    echo "=== A18_SET_DONE $s $(date +%H:%M:%S)"
  done
  [ $done_n -ge 4 ] && break
  [ $done_n -ge 3 ] && [ $(( $(date +%s) - last )) -gt 10800 ] && break
  sleep 60
done
echo "=== A18_DONE $(date +%H:%M:%S) | 세트 $done_n"
