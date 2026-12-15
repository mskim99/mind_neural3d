#!/bin/bash
# A03 생성 4090 몫 (총괄 12-15 10:59, 사용자 "시드 여러 개 생성 같은 건 4090에서"): 피험자 1 test 104 × 시드 43 · 44, 평가는 5090
#  인자 = 5090 run_a03_5090.sh MODE=gen과 같음: 1단계 = Base 피험자 1 LoRA(prism_g31/ft_off/ft_best.pt, md5 83bb67fb = 5090 prism_p16/in/s1), 가이던스 없음, --save_occ 1
#    img = ⓑ 그림판(image-large) 2단계 + fMRI 토큰, LoRA 없음 (문장 · 조향 · text_model 없음 → 2단계도 --pred 토큰)
#    sh  = ⓒ 범주 안 섞기 LoRA(--slat_ft $A/in/ft_sh.pt) · app = ⓓ 외형 LoRA(--slat_ft $A/in/ft_app.pt) — 5090이 가중치 넘기면
#  ⓐ Base 43 · 44 = G-31c glb_lora 그대로(같은 명령) → 여기서 안 만듦
#  출력 $A/gen/<set>_s<seed>/ (+ GEN.done), 다른 사람이 GPU에 있으면 기다림
# 사용: GPU=0 SETS="img" SEEDS="43 44" nohup bash run_a03gen_4090.sh > $W/prism_a03/logs/gen_img.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
A=$W/prism_a03; TOK=$W/prism_g28/feat/sub-0001/test/tokens; TR=$MG/repo/third_party/TRELLIS; FT1=$W/prism_g31/ft_off/ft_best.pt
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; mkdir -p $A/gen $A/logs
export GEN_LOCK=$A/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
echo "=== A03 생성 4090 GPU $GPU | $SETS | 시드 $SEEDS | 시작 $(ts) (서버 시각, 실제 KST −45분) | 코드 $(cd $PR && git log -1 --format=%h) | 1단계 LoRA md5 $(md5sum $FT1 | cut -c1-8)"
for s in $SEEDS; do for set in $SETS; do
  O=$A/gen/${set}_s$s; [ -f $O/GEN.done ] && { echo "SKIP|${set}_s$s"; continue; }
  case $set in
    img) X="";;
    sh) X="--slat_ft $A/in/ft_sh.pt"; [ -f $A/in/ft_sh.pt ] || { echo "LoRA 없음 sh — 멈춤"; exit 1; };;
    app) X="--slat_ft $A/in/ft_app.pt"; [ -f $A/in/ft_app.pt ] || { echo "LoRA 없음 app — 멈춤"; exit 1; };;
    *) echo "모르는 세트 $set"; exit 1;;
  esac
  for try in 1 2 3; do gpufree; echo "GEN시작|${set}_s$s|$try|$(ts)"
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT1 $X --seed $s --save_occ 1 --out $O 2>&1 | grep -aE "미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; echo "RETRY|${set}_s$s|$try|$(ts)"; sleep 60; done
  n=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|${set}_s$s|$n / 104|$(ts)"; [ $n = 104 ] && touch $O/GEN.done
done; done
echo "=== A03GEN_DONE $(ts)"
