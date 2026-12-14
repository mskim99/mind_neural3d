#!/bin/bash
# G-34 (12-14 총괄 인계, 사용자 확인 10:26): 피험자 1 LoRA(G-31 공식 정답, 4090에서 받은 ft_best.pt) 위에 12-10 구성(G-20k) 형상 가이던스를 그대로 얹음 — 새 학습 없음
#  G-20k 설정 그대로: 1단계 후보 seed 42 · 0 · 1 · 2 → 예측 범주 train 평균 Uni3D와 cos 최대 seed(g20k_pick.py) → 그 seed로 가이던스 s 0.01 · 앞 60 % (g.pt = 4090 G-20k 것)
#   다른 점: 후보 1단계도 LoRA(--ss_ft)로 만듦(LoRA 위에 얹는 것이므로). 외형 단계 · 문장 · 조향은 G-31b(= prism_s3/s1, 밝기 쌍 없음)
#  평가: P-16과 같음(자기 토큰 12방위 yawsel → 8지표 → CLIP) + 차 8대 찢어짐 렌더(g9_glbsnap) + 1단계 덩어리(--save_occ)
# 사용: nohup bash run_g34_5090.sh > $W/prism_g34/logs/g34.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
C=$W/prism_g34; K=$W/prism_g20k/from4090; TR=$MG/repo/third_party/TRELLIS; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base
TOK=$W/prism_p16/in/s1/tokens; FT=$W/prism_p16/in/s1/ft_best.pt; I=$W/prism_s3/s1
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
ts() { date '+%m-%d %H:%M:%S'; }
mkdir -p $C/logs $C/cand; for f in $FT $K/g.pt $I/prompt_text.json $I/steer.json $I/components.npz $W/prism_g19/in/gt_emb_train.npz; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
echo "=== G-34 시작 $(ts) | 코드 $(cd $PR && git log -1 --format=%h)"
# ① 후보 (LoRA 1단계)
for s in 42 0 1 2; do [ $(ls $C/cand/seed$s/*/occ.npy 2>/dev/null | wc -l) = 104 ] && continue; wait_gpu_free g34cand
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT --ss_only 1 --seed $s --out $C/cand/seed$s 2>&1 | grep -aE "GEN_DONE|Error|Traceback" | cut -c1-200; done
echo "CAND|$(for s in 42 0 1 2; do echo -n "$s:$(ls $C/cand/seed$s/*/occ.npy | wc -l) "; done)|$(ts)"
# ② 고르기 (G-20k와 같은 스크립트 · 목표)
[ -f $C/pick.json ] || { freewait 6000; (cd $W && $CPU $PY $PR/g20k_pick.py $W/tools/Uni3D $W/prism_g19/in/gt_emb_train.npz $I/components.npz $C/cand/seed $W/data/shape_targets $C 2>&1 | grep -aE "G20K_PICK|Error|Traceback"); }
$PY - $C $K <<'P'
import sys, json, numpy as np, os
C, K = sys.argv[1:3]; a = json.load(open(f'{C}/guide_cmean.json')); d = []
for u, p in a.items():
    b = f'{K}/guide_emb/{u}_cmean.npy'; d.append(float(np.abs(np.load(p) - np.load(b)).max()))
print(f'GUIDE_CHECK 목표 {len(a)}개 · 4090 G-20k 목표와 최대 차 {max(d):.2e}')
P
# ③ 끝까지 생성 (고른 seed마다)
for s in 42 0 1 2; do L=$C/pick_seed$s.txt; [ -f $L ] || continue; wait_gpu_free g34gen
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --gen_names $L --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model $TM --ss_ft $FT \
    --seed $s --save_occ 1 --ss_g3d $C/guide_cmean.json --ss_g3d_g $K/g.pt --ss_g3d_s 0.01 --ss_g3d_frac 0.6 --out $C/gen 2>&1 | grep -aE "형상 flow 미세조정|G-19 가이던스|GEN_DONE|Error|Traceback" | cut -c1-200; done
n=$(ls $C/gen/*/*.glb 2>/dev/null | wc -l); echo "GEN|g34|$n / 104|$(ts)"; [ $n = 104 ] || { echo "생성 수 안 맞음 — 멈춤"; exit 1; }
# ④ 평가
E=g34_s1_lora_g3d; Y=$C/yaw; mkdir -p $Y
if [ ! -f $Y/yawsel.json ]; then ls $C/gen/*/*.glb > $Y/list.txt
  $CPU $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
  wait_gpu_free g34yaw; freewait 8000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TOK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
$CPU $PY $PR/yaw_apply.py --glb $C/gen --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
wait_gpu_free $E; freewait 8000; [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $Y/glb glb 0 > $F/logs/eval_$E.log 2>&1
echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(ts)"
freewait 6000; mgpy $PR/d1_clip.py --out $C/clip --dirs $E=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error"
# 찢어짐: 차(02958343) 8대, LoRA만(P-16 대각 1:1 GLB) · LoRA + 가이던스
grep "^02958343/" $W/data/fMRI-Shape/annotations/core_test_list.txt | cut -d/ -f2 > $C/cars.txt
freewait 6000; mgpy $PR/g9_glbsnap.py --dirs lora=$W/prism_p16/in/s1/glb_lora,lora_g3d=$C/gen --names $C/cars.txt --out $C/tear 2>&1 | grep -aE "DONE|Error|Traceback" | tail -2
mkdir -p $C/out; cp $V/out/$E/values.txt $V/out/$E/dist_perobj.csv $Y/yawsel.json $C/pick.json $C/out/; cp $C/clip/$E.json $C/out/clip.json
(cd $W && tar cf $C/g34.tar prism_g34/out prism_g34/tear prism_g34/cars.txt prism_g34/pick_seed*.txt) && (cd $V/out && tar rf $C/g34.tar $E/render_R2/*/0.png) && echo "OUT|$E|$(ts)"
echo "=== G34_DONE $(ts)"
