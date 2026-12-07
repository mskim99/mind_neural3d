#!/bin/bash
# P-6 ② (12-07 총괄 인계, 사용자 확인 13:25 · 13:36): Perceptive FiLM 끈 1번 test 104개 → 생성 (학습 없음). 대조 = T-1 세트(같은 4090, FiLM 켬)
#  추론: infer_prism.py --subs sub-0001 --perceptive keep (FiLM 켬 = 대조용) · + --film_off 1 → 토큰 대조(p6b_tok_cmp.py)
#  생성: T-1과 같은 설정 — 문장 · 조향 json · ft_4000 · seed 42 (prism_t1/in), 조건 토큰만 FiLM 끈 것으로. GPU 0(다른 사람 있으면 3, 둘 다 안 되면 기다림)
# 사용: nohup bash ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_p6b_4090.sh > ~/neuro3d_work/jhj/MinD-3D++/logs/p6b.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); GPU=0 source $SD/common.sh || exit 1
O=$W/prism_p6; I=$O/infer; IN=$W/prism_t1/in; FT=$W/prism_a4/in/prism_g2/ft_A/ft_4000.pt; DR=$W/data/fMRI-Shape
CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final_4090.pt; mkdir -p $I $O/gen $O/logs
[ "$(sha256sum < $FT | cut -d' ' -f1)" = ae70465ae3368d31b34f3fe8801270b5897f0a649c447b885b31e16578b41a78 ] || { echo "ft sha 다름 — 멈춤"; exit 1; }
gpu_ok() { [ -z "$(CUDA_VISIBLE_DEVICES=$1 others_on_gpu)" ] && [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 20000 ]; }
while :; do g=""; for x in 0 3; do gpu_ok $x && { g=$x; break; }; done; [ -n "$g" ] && break
  echo "GPU 0 3 모두 다른 사람 작업 또는 사용 중 — 띄우지 않고 기다림 ($(date '+%m-%d %H:%M'))"; sleep 300; done
echo "=== P-6 ② 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU $g"
for f in 0 1; do (cd $W/MinD-3D && CUDA_VISIBLE_DEVICES=$g $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --out $I --subs sub-0001 --perceptive keep --film_off $f) 2>&1 | grep -aE "film_off|범주 정확도|Error|Traceback"; done
B=$I/sub-0001_keep/tokens; F=$I/sub-0001_keep_filmoff/tokens
[ $(ls $F | wc -l) -eq 104 ] || { echo "FiLM 끈 토큰 104개 아님 — 멈춤"; exit 1; }
$W/venv/bin/python $PR/p6b_tok_cmp.py $B $IN/tokens $F
MAIN=$$; ( while [ -d /proc/$MAIN ]; do nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=', ' read -r u p m; do
    grep -q "p6_filmoff" /proc/$p/cmdline 2>/dev/null && echo "$(date +%H:%M:%S) $p $m"; done >> $O/logs/gpumem.log; sleep 15; done ) &
SETS="p6_filmoff_s1|$F|$IN/prompt_text.json|$IN/s1_p1.json|$FT" GPU=$g OUT=$O/gen bash $SD/run_gen_only.sh
N=$(find $O/gen -name '*.glb' | wc -l); E=$(find $O/gen -name '*.glb' -size -2k | wc -l)
echo "SET|p6_filmoff_s1|$N/104|빈 파일 $E|최대 GPU 메모리 $(awk '{if($3>m)m=$3}END{print m+0}' $O/logs/gpumem.log) MiB"
(cd $O && { find gen -type f | sort | xargs sha256sum; find infer/sub-0001_keep_filmoff -type f | sort | xargs sha256sum; }) > $O/manifest_p6b.sha256
echo "=== P6B_DONE $(date '+%m-%d %H:%M:%S') | 목록 $(wc -l < $O/manifest_p6b.sha256)개"
