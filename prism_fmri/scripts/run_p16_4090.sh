#!/bin/bash
# P-16 4090 몫 (12-14 14:27 총괄, 사용자 확인 02:27 · "4090 놀리지 말라"): 피험자별 LoRA 4×4 교환 중 행 1 · 6 여섯 칸 생성만 — 새 학습 · 평가 없음(평가는 5090)
#  칸 (r, c) = 조건 토큰 · 문장 · 조향은 피험자 r, 1단계 LoRA(--ss_ft ft_best.pt)는 피험자 c. 나머지는 5090 run_p16_5090.sh(커밋 55267c1) MODE=gen과 같음:
#   끝까지 생성 104(TRELLIS-text-base · seed 42 · 가이던스 없음) + 1단계만 104(seed 42, 덩어리 수용) → $G/x<r>_<c>/{glb,ss}, inputs.txt, GEN.done
#  입력: 토큰 1 = prism_g28/feat/sub-0001/test/tokens, 6 = prism_g33/s6/test/tokens (대각 · 얼린 원본과 같은 4090 토큰)
#        문장 · 조향 1 = prism_a4/in/s1, 6 = prism_g33/in/s6 (5090 prism_s3/s1 · s6과 md5 같음 확인)
#        LoRA 1 = prism_g31/ft_off, 6 = prism_g33/s6/ft, 7 · 8 = prism_p16/in/s7 · s8 (5090 G-33 LoRA를 옮김, md5 7a5c8e0c · e1a1d439 — 4090 prism_g33/s7 · s8은 중복 학습본이라 안 씀)
#  두 GPU가 같은 칸 목록을 나눠 가짐(칸마다 mkdir 잠금). WAITFILES가 있으면 그 파일들이 생길 때까지 기다린 뒤 시작(G-31c tex · CLIP 우선)
# 사용: GPU=3 CELLS="1:7 1:8 1:6 6:7 6:8 6:1" nohup bash run_p16_4090.sh > $W/prism_p16/logs/gen_gpu3.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
G=$W/prism_p16; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; mkdir -p $G/logs $G/claim
export GEN_LOCK=$G/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
tok() { case $1 in 1) echo $W/prism_g28/feat/sub-0001/test/tokens;; 6) echo $W/prism_g33/s6/test/tokens;; esac; }
txt() { case $1 in 1) echo $W/prism_a4/in/s1;; 6) echo $W/prism_g33/in/s6;; esac; }
lora() { case $1 in 1) echo $W/prism_g31/ft_off/ft_best.pt;; 6) echo $W/prism_g33/s6/ft/ft_best.pt;; 7|8) echo $G/in/s$1/ft_best.pt;; esac; }
t0=$(now); for f in $WAITFILES; do until [ -f $f ]; do [ $(( $(now) - t0 )) -gt 14400 ] && { echo "기다림 4시간 — 멈춤"; exit 1; }; sleep 60; done; done
echo "=== P-16 4090 생성 GPU $GPU 시작 $(ts) (서버 시각, 실제 KST −45분) | 칸 $CELLS | 코드 $(cd $PR && git log -1 --format=%h)"
for cell in $CELLS; do
  r=${cell%:*}; c=${cell#*:}; X=$G/x${r}_$c; T=$(tok $r); I=$(txt $r); FT=$(lora $c)
  [ -f $X/GEN.done ] && continue; mkdir $G/claim/x${r}_$c 2> /dev/null || continue
  [ -d $T ] && [ $(ls $T | wc -l) = 104 ] && [ -f $I/prompt_text.json ] && [ -f $I/steer.json ] && [ -f $FT ] || { echo "입력 없음 $cell ($T · $I · $FT) — 멈춤"; exit 1; }
  mkdir -p $X; gpufree; echo "GEN시작|$cell|LoRA md5 $(md5sum $FT | cut -c1-8)|$(ts)"
  for try in 1 2 3; do
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $T --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model $TM --ss_ft $FT \
      --seed 42 --out $X/glb 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    [ $(ls $X/glb/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; echo "RETRY|$cell|$try|$(ts)"; sleep 60; done
  n=$(ls $X/glb/*/*.glb 2>/dev/null | wc -l); echo "GEN|$cell|$n / 104|$(ts)"; [ $n = 104 ] || { echo "생성 수 안 맞음 $cell — 멈춤"; exit 1; }
  for try in 1 2 3; do mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $T --ss_ft $FT --ss_only 1 --seed 42 --out $X/ss 2>&1 | grep -aE "GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    [ $(ls $X/ss/*/occ.npy 2>/dev/null | wc -l) = 104 ] && break; sleep 60; done
  echo "$T | $FT | $I" > $X/inputs.txt; touch $X/GEN.done
  echo "CELL끝|$cell|glb $(ls $X/glb/*/*.glb | wc -l) · ss $(ls $X/ss/*/occ.npy | wc -l)|$(ts)"
done
echo "=== P16_4090_GPU${GPU}_DONE $(ts)"
