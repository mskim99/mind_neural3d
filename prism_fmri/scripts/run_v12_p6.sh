#!/bin/bash
# V-12 피험자 6번 (11-29, Pro6000 GPU 1): 세부의 양 선형 읽기 예측값을 표준화해 조향 세기를 1번 수준으로 맞추면 조향 효과가 살아나나
#  ① 기존 Ours (조향 없음) = V-10 6번 Pro6000 것 재사용 (GLB prism_yaw/br_fullausvp_s6, 진단 prism_v10/s06/diag/base_s06)
#  읽기: v12_read.py (커널 릿지, λ = train 5겹 CV) → ② steer_lin_s06.json (표준화 전) · ③ steer_z_s06.json (train out-of-fold μ · σ로 표준화)
#  ② · ③ 생성 (형상 · seed · 기준 문장 · 쌍1 문장 = V-10과 같음) → ①의 yawsel로 회전 → 진단 렌더 → 반응 · 질감 표 (① · V-10 head 줄과 같이)
#  EVAL=1(기본): 끝에 ② · ③ 8지표 (형상은 ①과 같아야 함 — 확인용). EVAL=0이면 건너뜀
# 필요 용량 (V-10 6번 실측 기준 추정): 세트마다 GLB 약 130 MB + 회전 GLB 약 130 MB + 진단 렌더 약 200 MB (+ 8지표 렌더 약 390 MB) → 두 세트 약 0.9 GB (8지표까지 약 1.7 GB)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_v12_p6.sh > /home/oem/jhj/MinD-3D++/logs/v12_s06.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; SN=s06; SUB=sub-0006
CK=$W/prism_full/ausvp/model_final.pt; H=$W/prism_v12; O=$H/s06; D10=$W/prism_v10/s06; mkdir -p $O/react
B=$W/prism_branch/subs/fullausvp/${SUB}_keep; TOK=$B/tokens; P0=$B/prompt_text.json; SEL=$W/prism_yaw/br_fullausvp_s6/yawsel.json
FE2=$W/fair_eval_ref; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
TM=microsoft/TRELLIS-text-base
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
diag() { (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $1 --out $2) 2>&1 | grep -E "DONE|Error"; }
freewait() { until [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
for f in $CK $W/prism_v9/v9_feat.npz $W/prism_v9/v5_feat.npz $FE2/run_eval.sh $SEL $P0; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
[ $(cnt $W/prism_yaw/br_fullausvp_s6/glb) -ge 104 ] && [ $(ls $D10/diag/base_$SN 2>/dev/null | wc -l) -ge 104 ] && [ $(ls $D10/diag/ah_$SN 2>/dev/null | wc -l) -ge 104 ] || { echo "V-10 6번 기존 Ours GLB · 진단 렌더 없음"; exit 1; }
echo "=== V-12 s06 시작 $(date +%H:%M:%S) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
# 읽기 (GPU 메모리 작음)
wait_gpu_free v12_read
[ -f $H/steer_z_$SN.json ] || (cd $W/run && $PY $PR/v12_read.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --v9 $W/prism_v9/v9_feat.npz --v5 $W/prism_v9/v5_feat.npz \
    --sub $SUB --base_prompt $P0 --out $H) | grep -vE "^\s*$"
[ -f $H/steer_z_$SN.json ] || { echo "읽기 실패 $SN"; exit 1; }
echo "STAGE|읽기 끝|$(date +%H:%M:%S)"
# ② · ③ 생성 → 회전 → 진단 렌더 (③ 먼저)
for kv in z_$SN=$H/steer_z_$SN.json lin_$SN=$H/steer_lin_$SN.json; do
  n=${kv%%=*}; j=${kv#*=}; mkdir -p $O/$n
  wait_gpu_free v12_$n; freewait 19000
  echo "=== $n 생성 시작 $(date +%H:%M:%S)"
  [ $(cnt $O/$n/glb) -ge 104 ] || trel gen --pred $TOK --slat_text $P0 --slat_steer $j --text_model $TM --out $O/$n/glb | grep -E "GEN_DONE|Error|조향|없음"
  $PY $PR/yaw_apply.py --glb $O/$n/glb --sel $SEL --out $O/$n/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ $(ls $O/diag/$n 2>/dev/null | wc -l) -ge 104 ] || diag $O/$n/yawg $O/diag/$n
  echo "STEER|$n|GLB $(cnt $O/$n/glb)|$(date +%H:%M:%S)"
done
# 반응 · 질감 표: ① 기존 Ours · V-10 head 조향은 V-10 진단 렌더를 그대로 연결해 같이 잼 (링크만, 복사 없음)
ln -sfn $D10/diag/base_$SN $O/diag/base_$SN; ln -sfn $D10/diag/ah_$SN $O/diag/ah_$SN
$PY -I $PR/v8_react_feat.py --diag $O/diag --sets base_$SN,ah_$SN,lin_$SN,z_$SN --out $O/react | grep REACT
$PY -I $PR/v10_render_tex.py --diag $O/diag --sets base_$SN,ah_$SN,lin_$SN,z_$SN --out $O/react | grep TEX
cd $W && tar cf $H/v12_s06_pack.tar prism_v12/read_$SN.json prism_v12/read_$SN.npz prism_v12/steer_lin_$SN.json prism_v12/steer_z_$SN.json prism_v12/s06/react
tar cf $H/v12_s06_diag.tar -C $W prism_v12/s06/diag/lin_$SN prism_v12/s06/diag/z_$SN
echo "DIAG_READY|$SN|$(date +%H:%M:%S) | $(ls -la $H/v12_s06_pack.tar $H/v12_s06_diag.tar | awk '{print $5" "$9}' | tr '\n' ' ')"
# 8지표 (확인용)
if [ "${EVAL:-1}" = 1 ]; then
  for n in z_$SN lin_$SN; do
    E=yaw_v12_$n; wait_gpu_free eval_$n; freewait 8000
    [ -f $FE2/out/$E/values.txt ] || bash $FE2/run_eval.sh $E $O/$n/yawg glb 1 > $W/logs/eval_$E.log 2>&1
    echo "CV|$n | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  done
  cd $W && tar rf $H/v12_s06_pack.tar $(ls fair_eval_ref/out/yaw_v12_*_$SN/values.txt 2>/dev/null)
fi
echo "=== V12_S06_DONE $(date +%H:%M:%S) | $(ls -la $H/v12_s06_pack.tar $H/v12_s06_diag.tar | awk '{print $5" "$9}' | tr '\n' ' ') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
