#!/bin/bash
# G-1b (12-01 사용자 확인 00:53, 5090 GPU 0, 학습 없음): G-1 미세조정 형상 flow(prism_g1/ft/ft_4000.pt)를 F-3 조향 있음과 똑같은 원래 생성 경로(trellis_tools.py gen --pred)에 꽂음
#  ① 경로 확인: --ss_ft 없이 피험자 1번 3개 → 기존 F-3 조향 있음 GLB(prism_f3/st_s01/glb)와 같은지 (꼭짓점 수 · 범위) / --ss_ft 있으면 달라지는지
#  ② 피험자 1 · 6 test 104: 같은 F-3 예측 토큰 · seed 42 · 외형 문장 · 조향 α(prism_f3/steer_sNN.json) · sampler, 형상 flow 가중치만 바꿈
#  ③ 방향 보정(12방위 → yawsel) → 평가 기준 번들 8지표 (yaw_g1b_sNN) → ④ CLIP 생성 범주 (d1_clip.py, CPU)
# 사용: nohup bash run_g1b.sh > $W/logs/g1b.log 2>&1 < /dev/null & disown   (진행: watch -n 1 bash status_g1b.sh)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g1b; PY=$W/venv/bin/python; C=$W/prism_full/eval_ausvp_app_v384; FT=$W/prism_g1/ft/ft_4000.pt; TM=microsoft/TRELLIS-text-base; EV="01 06"
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
gen() { local n=$1 out=$2; shift 2; mgpy $PR/trellis_tools.py gen --pred $C/infer/s$n/sub-00${n}_keep/tokens --slat_text $C/text/s$n/prompt.json --slat_steer $W/prism_f3/steer_s$n.json --text_model $TM --out $out "$@" 2>&1 | grep -aE "GEN_DONE|형상 flow|조향|Error|Traceback|없음"; }
mkdir -p $G; [ -f $FT ] || { echo "없음 $FT — 멈춤"; exit 1; }
echo "=== G-1b 시작 $(date '+%m-%d %H:%M') | 코드 $(cd $PR && git log --oneline -1 | cut -c1-50) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
wait_gpu_free g1b
# ---- ① 경로 확인
if [ ! -f $G/smoke/OK ]; then mkdir -p $G/smoke; ls $W/prism_f3/st_s01/glb | head -3 > $G/smoke/names.txt
  gen 01 $G/smoke/base --gen_names $G/smoke/names.txt; gen 01 $G/smoke/ft --gen_names $G/smoke/names.txt --ss_ft $FT
  mgpy - $G/smoke $W/prism_f3/st_s01/glb <<'PY'
import sys, os, trimesh, numpy as np
S, R = sys.argv[1], sys.argv[2]; ok = True
for u in [l.strip() for l in open(f'{S}/names.txt') if l.strip()]:
    m = {k: trimesh.load(p, force='mesh') for k, p in (('F-3', f'{R}/{u}/{u}.glb'), ('기본', f'{S}/base/{u}/{u}.glb'), ('미세조정', f'{S}/ft/{u}/{u}.glb'))}
    v = {k: (len(x.vertices), np.round(x.bounds, 3).tolist()) for k, x in m.items()}; same = v['F-3'] == v['기본']; ok &= same
    print('PATHCHK', u[:10], '| F-3', v['F-3'][0], '· 기본', v['기본'][0], '· 미세조정', v['미세조정'][0], '| F-3 == 기본', same, '| 미세조정 다름', v['미세조정'] != v['F-3'], flush=True)
print('PATHCHK_' + ('OK' if ok else 'DIFF'), flush=True)
PY
  touch $G/smoke/OK; fi
# ---- ② ③ 피험자 1 · 6
for n in $EV; do S=sub-00$n; I=$C/infer/s$n/${S}_keep; O=$G/gen/s$n; Y=$G/yaw_s$n; E=yaw_g1b_s$n; mkdir -p $O $Y
  echo "=== s$n 생성 $(date +%H:%M:%S)"
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || gen $n $O/glb --ss_ft $FT
  echo "GLB|s$n|$(ls $O/glb/*/*.glb 2>/dev/null | wc -l)|$(date +%H:%M:%S)"
  if [ ! -f $Y/yawsel.json ]; then ls $O/glb/*/*.glb > $Y/list.txt
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $I/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  [ $(ls $Y/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $PY $PR/yaw_apply.py --glb $O/glb --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $Y/glb glb 0 > $F/logs/eval_$E.log 2>&1
  echo "CV|g1b_s$n | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
done
# ---- ④ CLIP
mgpy $PR/d1_clip.py --out $W/d1_clip --dirs g1b_s01=$V/out/yaw_g1b_s01/render_R2 g1b_s06=$V/out/yaw_g1b_s06/render_R2 2>&1 | grep -aE "CLIP_DONE|ALL_DONE|Error"
echo "=== G1B_DONE $(date +%H:%M:%S)"
