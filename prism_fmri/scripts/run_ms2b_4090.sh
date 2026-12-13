#!/bin/bash
# MS-2 ② (12-13 총괄 인계, 사용자 확인 11:49 "5090이랑 남는 4090 3번에"): Guidance 모델(G-20k, 피험자 1) 설정 그대로, 범주 ĉ만 MS-2 ① 합친 점수 1위로
#  바뀐 27개만: 후보 4개(G-20k가 만든 것 그대로) 중 새 범주 평균 Uni3D와 cos 최대 seed → 그 seed로 가이던스(목표 = 새 범주 평균, s 0.01 · 앞 60 %)
#  + 외형(문장 · 조향 = MS-2 ①의 합친 범주 문장 prism_ms2g/in/{prompt_text,runs_ms2f}.json). 나머지 77개는 기준 GLB(prism_g20k/gen/s3_b06) 그대로
#  확인용으로 안 바뀐 물체 2개를 기준 설정으로 다시 생성해 기준 GLB와 대조. G-31b 생성이 끝난 뒤 GPU 3에서만
# 사용: GPU=3 nohup bash run_ms2b_4090.sh > $W/prism_ms2b/logs/gen.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
D=$W/prism_ms2b; K=$W/prism_g20k; A=$W/prism_ms2g; P=$W/prism_p10; TOK=$P/infer_test/sub-0001_keep/tokens; TR=$MG/repo/third_party/TRELLIS; PY=$W/venv/bin/python
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; mkdir -p $D/logs $D/recheck; ts() { date '+%m-%d %H:%M:%S'; }
GA="--ss_g3d_g $W/prism_g19/g/g.pt --ss_g3d_s 0.01 --ss_g3d_frac 0.6 --text_model microsoft/TRELLIS-text-base --save_occ 1"
mg() { (export CUDA_VISIBLE_DEVICES=$GPU GEN_LOCK=$D/gen_gpu$GPU.lock; cd $MG && source mg_guard.sh > /dev/null && HF_HUB_OFFLINE=1 $CPU python $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK "$@" 2>&1 | grep -aE "GEN_DONE|빈 형상|Error|Traceback"); }
echo "=== MS-2 ② GPU $GPU 시작 $(ts) (서버 시각, 실제 −45분) | 코드 $(cd $PR && git log -1 --format=%h)"
t0=$(date +%s); until [ $(grep -l "G31B_GEN_" $W/prism_g31/logs/g31b_gen_a.log $W/prism_g31/logs/g31b_gen_b.log 2>/dev/null | wc -l) = 2 ] || [ $(( $(date +%s) - t0 )) -gt 10800 ]; do sleep 60; done
echo "G-31b 생성 끝 확인 $(ts)"
t0=$(date +%s); while [ -n "$(CUDA_VISIBLE_DEVICES=$GPU others_on_gpu)" ]; do [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤"; exit 1; }; sleep 60; done
CUDA_VISIBLE_DEVICES=$GPU $CPU $PY $PR/ms2b_pick.py $W/from5090/tools/Uni3D $W/prism_g19/gt_emb_train.npz $A/in/changes.json $K/cand/seed $K/pick.json $D 2>&1 | grep -aE "MS2B_PICK|Error|Traceback|assert"
[ -f $D/pick.json ] || { echo "고르기 실패"; exit 1; }
for s in 42 0 1 2; do f=$D/pick_seed$s.txt; [ -f $f ] || continue
  mg --gen_names $f --slat_text $A/in/prompt_text.json --steer_runs $A/in/runs_ms2f.json --seed $s --ss_g3d $D/guide_cmean.json $GA --out $D/gen; done
echo "GEN|바뀐 것 $(ls $D/gen/ms2f/*/*.glb 2>/dev/null | wc -l) / $(cat $D/pick_seed*.txt | wc -l)|$(ts)"
# 확인: 안 바뀐 물체 2개(기준이 seed 42 · 그 밖을 고른 것 하나씩)를 기준 설정 그대로 다시 생성 → 기준 GLB · occ와 대조
R1=$(comm -23 <(sort $K/pick_seed42.txt) <(sort $A/in/changed.txt) | head -1); R2=$(comm -23 <(sort $K/pick_seed2.txt) <(sort $A/in/changed.txt) | head -1)
for x in "$R1 42" "$R2 2"; do set -- $x; echo $1 > $D/recheck/n_$1.txt
  mg --gen_names $D/recheck/n_$1.txt --slat_text $P/in/prompt_text.json --steer_runs $W/prism_a18/in/runs_s3_b06_0.6.json --seed $2 --ss_g3d $K/guide_cmean.json $GA --out $D/recheck
  $PY -c "import numpy as np,sys; a=np.load(sys.argv[1]); b=np.load(sys.argv[2]); print('RECHECK', sys.argv[3][:8], 'occ 같음' if a.shape==b.shape and (a==b).all() else f'occ 다름 {(a!=b).sum()}/{a.size}')" $D/recheck/s3_b06/$1/occ.npy $K/gen/s3_b06/$1/occ.npy $1
  cmp -s $D/recheck/s3_b06/$1/$1.glb $K/gen/s3_b06/$1/$1.glb && echo "  glb 같음" || echo "  glb 바이트 다름"; done
(cd $D/gen/ms2f && sha256sum */*.glb > glb.sha256); touch $D/GEN_DONE
echo "=== MS2B_GEN_DONE $(ts)"
