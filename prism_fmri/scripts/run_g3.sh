#!/bin/bash
# G-3 (12-02, Pro6000 GPU 1, 총괄 인계 · 사용자 확인 11:43): 미세조정한 생성기에서 물체가 찢어지는 원인 — GT 구조 정답 쪽인지 학습 쪽인지. 새 학습 없음
#  대상 = 피험자 1 test 16개 (g3/g3_test16.txt: car 8개 전부 + chair · sofa · cabinet · lamp에서 G-2 A − 고정 물체별 CD 증가 큰 2개씩) + train car 20개(g3/g3_train_car20.txt, 이름 순 앞 20개, ㉰)
#  ㉮ GT 구조 넣기: prism_v4/zgt(GT 64³ 점유 → (x, −z, y) → 형상 VAE 인코더 = 미세조정 정답과 같은 것) → gen --ss_z (1단계 건너뜀) → 2단계 텍스트판 "a {범주}"(g3/prompt_gt.json), 조향 없음, seed 42 → GLB
#     → 평가와 같은 자극 카메라 R2 뷰 0(거리 1.5 · FOV 56 · 고도 30 · 1024² · Area 8000 · metallic0)로 렌더. GT z는 GT 축이라 방향 보정 없음
#  ㉯ 구조: 고정 · A(ft_A) = S-3 1번 test 토큰 → 1단계만(ss, CPU noise · bs 1 · seed 42 = G-2 생성의 1단계와 같은 z) → 디코더 점유 64³ / GT = zgt → 디코더 점유 (ssdec)
#     속 채움 비율은 로컬에서 점유로 계산 (scripts/g3_an.py)
#  생성 잠금은 G-3 전용(GEN_LOCK, 남은 메모리 19 GB 확인은 그대로) — 도는 S-2 · S-3와 같은 GPU에서 나란히
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_g3.sh > /home/oem/jhj/MinD-3D++/logs/g3.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; G3=$W/prism_g3; L=$PR/g3; mkdir -p $G3
FE2=$W/fair_eval_ref; FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender; export GEN_LOCK=$W/gpu_heavy_g3.lock; TM=microsoft/TRELLIS-text-base
D=$W/prism_branch/subs/s3/sub-0001_keep; Z=$W/prism_v4/zgt; FT=$W/prism_g2/ft_A/ft_4000.pt
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
echo "=== G-3 시작 $(date +%H:%M:%S) | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
# ⓪ 재료 확인
for f in $FT $L/prompt_gt.json $L/g3_test16.txt $L/g3_train_car20.txt; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
for u in $(cat $L/g3_test16.txt); do [ -f $D/tokens/$u.npy ] || { echo "토큰 없음 $u"; exit 1; }; done
miss=$(cat $L/g3_test16.txt $L/g3_train_car20.txt | while read u; do [ -f $Z/$u.npy ] || echo $u; done); [ -z "$miss" ] || { echo "GT 잠재 없음: $miss"; exit 1; }
echo "재료 OK | test 16 · train 차 20 GT 잠재 있음"
wait_gpu_free g3
# ㉯ 구조 (먼저 — 짧음)
mgpy $PR/trellis_tools.py ssdec --pred $Z --names $L/g3_test16.txt --out $G3/ss_gt 2>&1 | grep -aE "SS_DONE|Error|Traceback"
mgpy $PR/trellis_tools.py ssdec --pred $Z --names $L/g3_train_car20.txt --out $G3/ss_gt_train 2>&1 | grep -aE "SS_DONE|Error|Traceback"
mgpy $PR/trellis_tools.py ss --pred $D/tokens --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 --out $G3/ss_fixed 2>&1 | grep -aE "SS_DONE|Error|Traceback"
mgpy $PR/trellis_tools.py ss --pred $D/tokens --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 --ss_ft $FT --out $G3/ss_A 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback"
echo "STRUCT|점유 파일 GT $(ls $G3/ss_gt/occ | wc -l)/16 · GT train $(ls $G3/ss_gt_train/occ | wc -l)/20 · 고정 $(ls $G3/ss_fixed/occ | wc -l)/16 · A $(ls $G3/ss_A/occ | wc -l)/16 | $(date +%H:%M:%S)"
# ㉮ GT 구조 넣어 생성
mkdir -p $G3/zgt16; for u in $(cat $L/g3_test16.txt); do ln -sf $Z/$u.npy $G3/zgt16/$u.npy; done
mgpy $PR/trellis_tools.py gen --ss_z $G3/zgt16 --slat_text $L/prompt_gt.json --text_model $TM --seed 42 --out $G3/gtgen/glb 2>&1 | grep -aE "GEN_DONE|빈 형상|Error|Traceback"
ls $G3/gtgen/glb/*/*.glb > $G3/gtgen/list.txt
$FE_BLENDER -b -t 4 -P $FE2/scripts/render.py -- --list $G3/gtgen/list.txt --out_root $G3/gtgen/render --res 1024 --light 8000 \
  --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 2>&1 | grep -E "FAIL|DONE" | tail -2
echo "GTGEN|GLB $(cat $G3/gtgen/list.txt | wc -l)/16 · 렌더 $(ls $G3/gtgen/render 2>/dev/null | wc -l)/16 | $(date +%H:%M:%S)"
cd $W && tar cf $G3/g3.tar prism_g3/ss_gt/occ prism_g3/ss_gt_train/occ prism_g3/ss_fixed/occ prism_g3/ss_A/occ prism_g3/gtgen/render $(ls prism_g3/gtgen/glb/*/*_snap.png 2>/dev/null)
echo "=== G3_DONE $(date +%H:%M:%S) | $(ls -la $G3/g3.tar | awk '{print $5}')"
