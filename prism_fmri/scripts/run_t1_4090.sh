#!/bin/bash
# T-1 (12-07 총괄 인계, 사용자 확인 02:32 "t-1도 4090 ㄱ"): 5090에서 만든 1번 최종 세트(A-4 s1_p1)를 4090에서 같은 입력으로 다시 생성 → 5090에서 8지표 대조
#  입력은 5090 것 그대로(sha256 대조): 토큰 prism_a4/in/prism_branch/subs/s3/sub-0001_keep/tokens 104 · prompt_text.json · 실제 쓴 조향 json prism_a4/json/s1_p1.json
#  형상 생성기 ft_4000.pt(sha256 ae70465a…) · seed 42 · TRELLIS-text-base (run_gen_only.sh = trellis_tools gen, A-4 run_a4.sh 51행과 같은 인자 + 4090 --trellis_repo)
#  GPU 0 · 3번(12-07 13:19 사용자) 중 다른 사람 프로세스가 없고 20 GB 넘게 빈 것 하나. 학습 · 추론 · 렌더 · 8지표 없음
# 사용: nohup bash ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_t1_4090.sh > ~/neuro3d_work/jhj/MinD-3D++/logs/t1.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 bash ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_t1.sh
SD=$(cd "$(dirname "$0")" && pwd); GPU=3 source $SD/common.sh || exit 1
T=$W/prism_t1; IN=$T/in; FT=$W/prism_a4/in/prism_g2/ft_A/ft_4000.pt; FT_SHA=ae70465ae3368d31b34f3fe8801270b5897f0a649c447b885b31e16578b41a78
TOK_SHA=9466e03031e30e9d83dc13470d2f35218a136420615c7d4cd5790b821d931052; LANES=${LANES:-"0 3"}   # 사용자 12-07 13:19: 4090은 당분간 GPU 0 · 3번 (그 전 2 · 3번)
mkdir -p $T/gen $T/logs
[ "$(sha256sum < $FT | cut -d' ' -f1)" = $FT_SHA ] || { echo "ft_4000.pt sha256 다름 — 멈춤"; exit 1; }
[ "$(cd $IN/tokens && ls | sort | xargs sha256sum | sha256sum | cut -d' ' -f1)" = $TOK_SHA ] || { echo "토큰 sha256 다름 — 멈춤"; exit 1; }
[ "$(sha256sum < $IN/prompt_text.json | cut -d' ' -f1)" = 2679a1b51a1892e169c86ea1bd5cb3c6d2277a94194dbf0a35642c8709611207 ] && [ "$(sha256sum < $IN/s1_p1.json | cut -d' ' -f1)" = 65e6e27b4d032f83a85fa31494f164660a3f9721139a79e8c3e397bebfa2e3c9 ] || { echo "json sha256 다름 — 멈춤"; exit 1; }
echo "=== T-1 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 입력 sha256 확인 | GPU 후보 $LANES"
gpu_ok() { [ -z "$(CUDA_VISIBLE_DEVICES=$1 others_on_gpu)" ] && [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 20000 ]; }
while :; do g=""; for x in $LANES; do gpu_ok $x && { g=$x; break; }; done; [ -n "$g" ] && break
  echo "GPU $LANES 모두 다른 사람 작업 또는 사용 중 — 띄우지 않고 기다림 ($(date '+%m-%d %H:%M'))"; sleep 300; done
MAIN=$$; ( while [ -d /proc/$MAIN ]; do nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=', ' read -r u p m; do
    grep -q "$JHJ_ROOT" /proc/$p/cmdline 2>/dev/null && echo "$(date +%H:%M:%S) $p $m"; done >> $T/logs/gpumem.log; sleep 15; done ) &
SETS="s1_p1|$IN/tokens|$IN/prompt_text.json|$IN/s1_p1.json|$FT" GPU=$g OUT=$T/gen bash $SD/run_gen_only.sh
N=$(find $T/gen -name '*.glb' | wc -l); E=$(find $T/gen -name '*.glb' -size -2k | wc -l)
echo "SET|s1_p1|$N/104|빈 파일 $E|최대 GPU 메모리 $(awk '{if($3>m)m=$3}END{print m+0}' $T/logs/gpumem.log) MiB"
(cd $T && { find gen -type f | sort | xargs sha256sum; find in -type f | sort | xargs sha256sum; }) > $T/manifest_t1.sha256
echo "=== T1_DONE $(date '+%m-%d %H:%M:%S') | 목록 $(wc -l < $T/manifest_t1.sha256)개 | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
