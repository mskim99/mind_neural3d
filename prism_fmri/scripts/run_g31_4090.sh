#!/bin/bash
# G-31 (12-12 총괄 인계, 사용자 확인 21:35): 공식 방식 점유(Open3D 삼각형과 만나는 칸, 5090 G-30과 같은 스크립트)를 정답으로 형상 단계 LoRA 재학습
#  SET=off     : 공식 점유 그대로(실내 면 포함)                       (GPU 0)
#  SET=offsurf : 공식 점유 → g10_surface(닫힘 2 · band 2, 로컬에서 계산) (GPU 3)
#  정답만 바꾸고 나머지 = G-28 기준(㉯, 잡음 0): 조건 토큰 · Q·V LoRA r = α = 64 · lr 1e-4 · 4 × 누적 2 · 4,000 step · 시드 1 · EMA 0.999 · 조건 버림 0.1 · G-27 나눔
#  한 GPU 체인: tgt_<SET>/READY(로컬이 올리고 만듦, 학습 1,169 + 검증 130만) 기다림 → encz · iouz 64 → 학습 → 1단계 104 → 끝까지 16 → yaw(로컬 12방위 렌더 READY)
#  모든 대기는 시간 제한(kill 없이 끝나게). GPU 단계마다 다른 사람 프로세스 확인 — 있으면 최대 2시간 기다리고 그래도 있으면 멈춤
# 사용: SET=off GPU=0 nohup bash run_g31_4090.sh > $W/prism_g31/logs/chain_off.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
G28=$W/prism_g28; G=$W/prism_g31; F=$G28/feat/sub-0001; TR=$MG/repo/third_party/TRELLIS; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"
PT=$W/prism_p10/in/prompt_text.json; RUNS=$W/prism_a18/in/runs_s3_b06_0.6.json; TM=microsoft/TRELLIS-text-base; LIST=$G28/lists/g3_test16.txt
T=$G/tgt_$SET; Z=$G/z_$SET; O=$G/ft_$SET; S=${SET}_best; E=$G/ev/$S; mkdir -p $G/logs $G/yq
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
echo "=== G-31 체인 $SET GPU $GPU 시작 $(ts) (서버 시각, 실제 KST −45분) | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4}')"
t0=$(now); until [ -f $T/READY ] || [ $(( $(now) - t0 )) -gt $(( ${WAIT_H:-10} * 3600 )) ]; do sleep 60; done
[ -f $T/READY ] || { echo "정답 안 옴 ${WAIT_H:-10}시간 — 끝 $(ts)"; exit 1; }
echo "정답 도착|$SET|$(ls $T/voxels | wc -l)개|$(ts)"
gpufree; mgpy $PR/v4_train.py encz --tgt $T --out $Z --trellis_repo $TR 2>&1 | grep -aE "ENCZ_DONE|Error|Traceback"
mgpy $PR/v4_train.py iouz --tgt $T --out $Z --trellis_repo $TR --limit 64 2>&1 | grep -aE "IOUZ_DONE|Error|Traceback"
echo "ENCZ끝|$SET|$(ls $Z | wc -l)|$(ts)"
gpufree; echo "TRAIN시작|$SET|$(ts)"
mgpy $PR/v4_train.py train --cond tok --lora_r 64 --lora_alpha 64 --data $F/train --z $Z --train_list $G28/lists/train_uids.txt --val_list $G28/lists/val_uids.txt \
  --bs 4 --accum 2 --lr 1e-4 --lr_new 1e-4 --tok_noise 0 --p_uncond 0.1 --seed 1 --ema 0.999 --trellis_repo $TR \
  --steps 4000 --val_every 500 --save_best 1 --save 4000 --out $O > $G/logs/train_$SET.log 2>&1
grep -aE "\[lists\]|\[train\]|TRAIN_DONE|Error|Traceback" $G/logs/train_$SET.log | tail -4
[ -f $O/ft_best.pt ] || { echo "TRAIN실패|$SET|$(ts)"; exit 1; }
echo "TRAIN끝|$SET|검증 최저 step $($W/venv/bin/python -c "import json;print(json.load(open('$O/best.json'))['step'])")|$(ts)"
mkdir -p $E; gpufree
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $F/test/tokens --ss_ft $O/ft_best.pt --ss_only 1 --seed 42 --out $E/ss 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
echo "SS|$S|$(ls $E/ss/*/occ.npy 2>/dev/null | wc -l) / 104|$(ts)"
gpufree
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $F/test/tokens --ss_ft $O/ft_best.pt --gen_names $LIST --slat_text $PT --steer_runs $RUNS --text_model $TM --seed 42 --save_occ 1 --out $E/full 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
echo "FULL|$S|$(ls $E/full/s3_b06/*/*.glb 2>/dev/null | wc -l) / $(wc -l < $LIST)|$(ts)"; touch $G/full_$S.done
Y=$G/yq/yaw_$S; t0=$(now); until [ -f $Y/READY ] || [ $(( $(now) - t0 )) -gt 10800 ]; do sleep 30; done
[ -f $Y/READY ] || { echo "YAW건너뜀|$S|렌더 안 올라옴 $(ts)"; exit 0; }
gpufree; mkdir -p $G/yq/in/$S; ln -sfn $F/test/tokens $G/yq/in/$S/tokens; ln -sfn $E/full/s3_b06 $G/yq/in/$S/gen
PIN_GPU=$GPU bash $PR/scripts/stage_gpu_4090.sh yaw $G/yq $S 2>&1 | grep -aE "yawsel|YAWAPPLY|DONE|Error"; touch $G/yaw_$S.done
echo "=== G31_CHAIN_${SET}_DONE $(ts)"
