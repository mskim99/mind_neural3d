#!/bin/bash
# G-27 찢어짐 줄이기 (12-12 20:43 사용자 "돌려"): G-27 GT 그림 조건 LoRA를 덜 세게 넣어 찢어짐이 줄고 형상 이득이 남는지
#  t2000 = 2,000 step 체크포인트(EMA, 세기 1) / m05 = 4,000 step(best) LoRA 세기 0.5 (바꾼 키만 θ원래 + 0.5 · Δ, --ss_ft_mix 0.5)
#  세트마다: 관문 A(정답 프레임 0 토큰) 1단계 104 + G-7 16개 끝까지 생성 / 관문 B(피험자 1 fMRI 토큰) 1단계 104. 새 학습 없음
# 사용: nohup bash .../scripts/run_g27t.sh > /home/oem/jhj/MinD-3D++/logs/g27t.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g27; TGT=$W/data/shape_targets; L=$PR/g3
I=$W/prism_a4/in/s1; PT=$I/prompt_text.json; ST=$I/steer.json; TM=microsoft/TRELLIS-text-base; TOK1=$W/prism_p10/in/tokens
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
echo "=== G-27 찢어짐 줄이기 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
wait_gpu_free g27t; freewait 22000
for s in t2000 m05; do
  case $s in t2000) X="--ss_ft $G/ft/ft_2000.pt";; m05) X="--ss_ft $G/ft/ft_best.pt --ss_ft_mix 0.5";; esac
  O=$G/T/$s
  [ $(ls $O/A/ss/occ 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py ss --pred $TGT/dino --names $G/lists/test_uids.txt --ss_noise cpu --bs 1 --seed 42 $X --out $O/A/ss 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback" | cut -c1-160
  [ $(ls $O/B/ss/occ 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py ss --pred $TOK1 --names $G/lists/test_uids.txt --ss_noise cpu --bs 1 --seed 42 $X --out $O/B/ss 2>&1 | grep -aE "SS_DONE|Error|Traceback"
  echo "SS|$s|A $(ls $O/A/ss/occ | wc -l) · B $(ls $O/B/ss/occ | wc -l)|$(date +%H:%M:%S)"
  [ $(ls $O/A/glb/*/*.glb 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py gen --pred $TGT/dino --gen_names $L/g3_test16.txt --slat_text $PT --slat_steer $ST --text_model $TM --seed 42 --save_occ 1 $X --out $O/A/glb 2>&1 | grep -aE "GEN_DONE|Error|Traceback|없음"
  echo "GEN16|$s|$(ls $O/A/glb/*/*.glb | wc -l)/16|$(date +%H:%M:%S)"
done
TL=$DR/annotations/core_test_list.txt; SV=$W/prism_g29/g28/tgt_surf/voxels
mgpy $PR/g29_iou.py $G/T/iouA.json $TL $TGT/voxels $SV frz=$G/A/frz/ss/occ ft=$G/A/ft/ss/occ t2000=$G/T/t2000/A/ss/occ m05=$G/T/m05/A/ss/occ | sed 's/^/IOU_A|/'
mgpy $PR/g29_iou.py $G/T/iouB.json $TL $TGT/voxels $SV frz=$G/B/frz/ss/occ ft=$G/B/ft/ss/occ t2000=$G/T/t2000/B/ss/occ m05=$G/T/m05/B/ss/occ | sed 's/^/IOU_B|/'
cd $W && tar cf $G/g27T.tar prism_g27/T/iouA.json prism_g27/T/iouB.json prism_g27/T/*/A/glb && echo "TAR|$G/g27T.tar|$(du -h $G/g27T.tar | cut -f1)"
echo "=== G27T_DONE $(date '+%m-%d %H:%M:%S')"
