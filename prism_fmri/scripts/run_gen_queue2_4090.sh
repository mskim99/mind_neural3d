#!/bin/bash
# 12-15 A03 · A05 생성 대기열 2 (총괄 16:33: seed 42 먼저 — A05 ⓔ · ⓕ 42를 맨 앞으로, a03_sh_s43은 대기열 1 일꾼이 이미 만드는 중이라 뺌). 대기열 1 일꾼은 남은 세트를 claim에 미리 잡아 두어 쉬게 함 (4090 GPU 0 · 3 일꾼이 같은 목록을 나눠 가짐, mkdir 잠금으로 한 세트 = 한 일꾼)
#  A03 (총괄 14:03): ⓒ sh · ⓓ app = 그림판 2단계 + 재학습 LoRA(lr 1e-5, 검증 최저), 시드 43 · 44 — 인자는 run_a03gen_4090.sh와 같음
#  A05 (총괄 인계, 사용자 15:04): ⓔ app · ⓕ sh = Base(G-31b/c와 같은 명령: 텍스트판 + 문장 · 조향 + 1단계 피험자 1 LoRA) + 텍스트판 외형 어댑터(lr 1e-6, 검증 최저), 시드 42 · 43 · 44
#  세트마다 준비 조건(가중치 파일)이 생기면 집음. 출력 = <A>/gen/<세트>_s<seed>/ + GEN.done
# 사용: GPU=0 nohup bash run_gen_queue_4090.sh > log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
[ -n "$WAITFOR" ] && { echo "기다림: $WAITFOR $(date '+%m-%d %H:%M:%S')"; until eval "$WAITFOR"; do sleep 60; done; }
A3=$W/prism_a03; A5=$W/prism_a05; TOK=$W/prism_g28/feat/sub-0001/test/tokens; TR=$MG/repo/third_party/TRELLIS; I=$W/prism_a4/in/s1; FT1=$W/prism_g31/ft_off/ft_best.pt
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; mkdir -p $A3/gen $A5/gen $A5/claim2
export GEN_LOCK=$A5/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
# 목록: 이름|필요 파일|출력|추가 인자
JOBS=(
 "a05_app_s42|$A5/in/ad_app.pt|$A5/gen/app_s42|--seed 42 --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model microsoft/TRELLIS-text-base --slat_adapter $A5/in/ad_app.pt"
 "a05_sh_s42|$A5/in/ad_sh.pt|$A5/gen/sh_s42|--seed 42 --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model microsoft/TRELLIS-text-base --slat_adapter $A5/in/ad_sh.pt"
 "a05_app_s43|$A5/in/ad_app.pt|$A5/gen/app_s43|--seed 43 --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model microsoft/TRELLIS-text-base --slat_adapter $A5/in/ad_app.pt"
 "a05_sh_s43|$A5/in/ad_sh.pt|$A5/gen/sh_s43|--seed 43 --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model microsoft/TRELLIS-text-base --slat_adapter $A5/in/ad_sh.pt"
 "a03_sh_s44|$A3/in/ft_sh.pt|$A3/gen/sh_s44|--seed 44 --slat_ft $A3/in/ft_sh.pt"
 "a03_app_s43|$A3/in/ft_app.pt|$A3/gen/app_s43|--seed 43 --slat_ft $A3/in/ft_app.pt"
 "a03_app_s44|$A3/in/ft_app.pt|$A3/gen/app_s44|--seed 44 --slat_ft $A3/in/ft_app.pt"
 "a05_app_s44|$A5/in/ad_app.pt|$A5/gen/app_s44|--seed 44 --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model microsoft/TRELLIS-text-base --slat_adapter $A5/in/ad_app.pt"
 "a05_sh_s44|$A5/in/ad_sh.pt|$A5/gen/sh_s44|--seed 44 --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model microsoft/TRELLIS-text-base --slat_adapter $A5/in/ad_sh.pt"
)
echo "=== 생성 대기열 2 GPU $GPU 시작 $(ts) (서버 시각, 실제 KST −45분) | 코드 $(cd $PR && git log -1 --format=%h) | 1단계 LoRA md5 $(md5sum $FT1 | cut -c1-8)"
while :; do
  left=0; took=0
  for j in "${JOBS[@]}"; do IFS='|' read n need O X <<< "$j"
    [ -f $O/GEN.done ] && continue; left=1
    [ -f "$need" ] || continue
    mkdir $A5/claim2/$n 2>/dev/null || continue   # 다른 일꾼이 집음
    took=1
    for try in 1 2 3; do gpufree; echo "GEN시작|$n|$try|need md5 $(md5sum $need | cut -c1-8)|$(ts)"
      mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT1 --save_occ 1 $X --out $O 2>&1 | grep -aE "미세조정|어댑터|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
      [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; echo "RETRY|$n|$try|$(ts)"; sleep 60; done
    k=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|$n|$k / 104|$(ts)"; [ $k = 104 ] && touch $O/GEN.done
    break
  done
  [ $left = 0 ] && break
  [ $took = 0 ] && sleep 60
done
echo "=== GENQ_DONE GPU $GPU $(ts)"
