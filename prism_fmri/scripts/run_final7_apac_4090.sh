#!/bin/bash
# FINAL-7 AP · APAC (12-05 총괄 인계, 사용자 확인 22:23 "ap apac는 4090에서 돌려둘까 총괄 인계해서 4090으로 ㄱ"): 최종 모델로 AP · APAC 추론 → 생성(GLB)까지 4090에서
#  최종 모델 = S-3 인코더(7명 체크포인트, 4090은 경로 바꾼 사본 model_final_4090.pt) + 미세조정 형상 생성기 ft_A 4000 + Appearance 쌍 1 조향 · seed 42 (run_final7.sh와 같은 절차)
#  AP = 9번 fMRI(test 104), APAC = 11번 fMRI(apac 220) — 둘 다 1번 피험자 갈래(--subs sub-0001)로 (run_s3.sh apac()와 같음)
#  조향 세기 = f1_steer_json(모델 Statistic Regressor 예측 app[:,0], k 0.5) — 1 ~ 8번 steer.json과 같은 명령. 세트: base(조향 없음) · p1(최종)
#  4090에서는 렌더 · 방향 보정 · 8지표를 하지 않음 (5090 몫). GPU는 2 · 3번만, 다른 사람 프로세스가 있으면 띄우지 않고 기다림 (세트마다 다시 확인)
#  짧은 확인: AP 추론 범주 정확도가 S-3 기록(Pro6000, AP 0.144 · APAC 0.135)과 ±0.03 안이 아니면 생성으로 넘어가지 않고 멈춤
# 사용: nohup bash ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_final7_apac_4090.sh > ~/neuro3d_work/jhj/MinD-3D++/logs/final7_apac.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 bash ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_final7_apac.sh
SD=$(cd "$(dirname "$0")" && pwd); GPU=2 source $SD/common.sh || exit 1
G=$W/prism_final7_apac; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; TR=$MG/repo/third_party/TRELLIS
CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final_4090.pt
FT=$W/prism_a4/in/prism_g2/ft_A/ft_4000.pt; FT_SHA=ae70465ae3368d31b34f3fe8801270b5897f0a649c447b885b31e16578b41a78
DR=$W/data/fMRI-Shape; LANES=${LANES:-"2 3"}; ORDER="APAC_base AP_base APAC_p1 AP_p1"; RID=$(date +%m%d%H%M%S)
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
nglb() { find $1 -name '*.glb' 2>/dev/null | wc -l; }
fsub() { [ $1 = AP ] && echo sub-0009 || echo sub-0011; }
flist() { [ $1 = AP ] && echo $DR/annotations/core_test_list.txt || echo $DR/annotations/apac_sub0011_list.txt; }
fnum() { [ $1 = AP ] && echo 104 || echo 220; }
fref() { [ $1 = AP ] && echo 0.144 || echo 0.135; }
gpu_ok() { [ -z "$(CUDA_VISIBLE_DEVICES=$1 others_on_gpu)" ] && [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 20000 ]; }   # 다른 사람 없음 + 우리 것도 안 올라가 있음
pick_gpu() { while :; do for g in $LANES; do gpu_ok $g && { echo $g; return; }; done
  echo "GPU $LANES 모두 다른 사람 작업 또는 사용 중 — 띄우지 않고 기다림 ($1, $(date '+%m-%d %H:%M'))" >&2; sleep 300; done; }
mkdir -p $G/infer $G/json $G/gen $G/claim/$RID $G/logs
for f in $CK $FT $(flist AP) $(flist APAC) $PR/f1_steer_json.py $PR/a4_steer_json.py; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ "$(sha256sum < $FT | cut -d' ' -f1)" = $FT_SHA ] || { echo "ft_4000.pt sha256 다름 — 멈춤"; exit 1; }
[ $(wc -l < $(flist AP)) -eq 104 ] && [ $(wc -l < $(flist APAC)) -eq 220 ] || { echo "목록 줄 수 다름 — 멈춤"; exit 1; }
echo "=== FINAL-7 AP · APAC 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | ft_A sha ${FT_SHA:0:8} 확인 | GPU 후보 $LANES"

# GPU 메모리 기록 (우리 프로세스만, 15초마다) → 최대값은 status · 결과 md에서
MAIN=$$; ( while :; do [ -d /proc/$MAIN ] || break; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=', ' read -r u p m; do
    grep -q "$JHJ_ROOT" /proc/$p/cmdline 2>/dev/null && echo "$(date +%H:%M:%S) $(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v u=$u '$2==u{print $1}') $p $m"; done >> $G/logs/gpumem.log
  [ -f $G/ALL_DONE ] && break; sleep 15; done ) &

# ① 추론 (AP 먼저 = 짧은 확인) → 문장 → 조향 세기 → 조향 세트 json
for X in AP APAC; do S=$(fsub $X); N=$(fnum $X); d=$G/infer/${S}_as01_keep
  if [ ! -f $d/components.npz ] || [ $(ls $d/tokens 2>/dev/null | wc -l) -lt $N ]; then
    g=$(pick_gpu infer_$X); echo "INFER|$X|start|GPU $g|$(date +%H:%M:%S)"
    (cd $W/MinD-3D && CUDA_VISIBLE_DEVICES=$g $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --out $G/infer --subs sub-0001 --fmri_sub $S --list $(flist $X) --perceptive keep) > $G/logs/infer_$X.log 2>&1   # MinD-3D 안에서 띄움: infer_prism이 '.'에서 src를 찾음 (5090은 run/src 링크)
  fi
  acc=$(grep -oaE "범주 정확도 [0-9.]+" $G/logs/infer_$X.log | tail -1 | awk '{print $3}')
  echo "INFER|$X|$(ls $d/tokens 2>/dev/null | wc -l)/$N|범주 정확도 ${acc:-없음} (S-3 기록 $(fref $X))|$(date +%H:%M:%S)"
  [ -n "$acc" ] && awk -v a=$acc -v r=$(fref $X) 'BEGIN{d=a-r; if(d<0)d=-d; exit !(d<=0.03)}' || { echo "범주 정확도가 기록과 어긋남 또는 추론 실패 — 생성으로 안 넘어가고 멈춤 (logs/infer_$X.log)"; grep -aE "Error|Traceback" $G/logs/infer_$X.log | tail -3; exit 1; }
  [ -f $G/ref/${X}_components.npz ] && $PY -c "
import numpy as np; a=np.load('$d/components.npz'); b=np.load('$G/ref/${X}_components.npz')
ia={str(k):i for i,k in enumerate(a['name'])}; ib=[ia[str(k)] for k in b['name']]
print('REF|$X|S-3(Pro6000) 예측 범주 일치', f\"{(a['cls_pred'][ib]==b['cls_pred']).mean():.3f}\", '| Detail 값 최대 차', f\"{np.abs(a['app'][ib,0]-b['app'][:,0]).max():.4f}\")"
  $PY $PR/text_prompts.py --comp $d/components.npz --out $G/json/prompt_$X.json | cut -c1-120
  $PY $PR/f1_steer_json.py --comp $d/components.npz --base $G/json/prompt_$X.json --out $G/json/steer_$X.json
  for c in base p1; do $PY $PR/a4_steer_json.py --steer $G/json/steer_$X.json --base $G/json/prompt_$X.json --cond $c --tag ${X}_$c --out $G/json/${X}_$c.json; done
done

# ② 생성 4세트 — GPU 2 · 3번 줄 두 개. 빈 GPU가 생기면 남은 세트를 하나 가져감 (가져가기 전에 GPU 다시 확인)
left() { local x; for x in $ORDER; do [ $(nglb $G/gen/$x) -lt $(fnum ${x%_*}) ] && [ ! -d $G/claim/$RID/$x ] && return 0; done; return 1; }   # 아무도 안 가져간 남은 세트가 있나
lane() { local g=$1 t X S N d
  while :; do
    until gpu_ok $g; do left || break 2; sleep 300; done   # 이 GPU가 안 비는 동안 다른 줄이 다 끝내면 그냥 끝남
    t=""; for x in $ORDER; do X=${x%_*}; [ $(nglb $G/gen/$x) -ge $(fnum $X) ] && continue; mkdir $G/claim/$RID/$x 2>/dev/null && { t=$x; break; }; done
    [ -z "$t" ] && break
    X=${t%_*}; S=$(fsub $X); N=$(fnum $X); d=$G/infer/${S}_as01_keep
    echo "GEN|$t|start|GPU $g|$(date +%H:%M:%S)"
    (export CUDA_VISIBLE_DEVICES=$g GEN_LOCK=$W/gpu_heavy_g$g.lock
     mgpy $PR/trellis_tools.py gen --trellis_repo $TR --text_model $TM --pred $d/tokens --slat_text $G/json/prompt_$X.json --steer_runs $G/json/$t.json --ss_ft $FT --out $G/gen) > $G/logs/gen_$t.log 2>&1
    grep -aE "GEN_DONE|형상 flow|조향 세트|Error|Traceback" $G/logs/gen_$t.log | cut -c1-200
    echo "GLB|$t|$(nglb $G/gen/$t)/$N|GPU $g|$(date +%H:%M:%S)"
  done; echo "LANE_DONE|GPU $g|$(date +%H:%M:%S)"; }
for g in $LANES; do lane $g & sleep 60; done; wait $(jobs -p | tail -n +2)
for t in $ORDER; do X=${t%_*}; echo "SET|$t|$(nglb $G/gen/$t)/$(fnum $X)|빈 파일 $(find $G/gen/$t -name '*.glb' -size -2k 2>/dev/null | wc -l)"; done
touch $G/ALL_DONE; echo "=== FINAL7_APAC_DONE $(date '+%m-%d %H:%M:%S') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
