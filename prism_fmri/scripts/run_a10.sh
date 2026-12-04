#!/bin/bash
# A-10 ⓪ + ① (12-04, 5090 GPU 0, 총괄 인계 · 사용자 확인 16:36): 외형 종류 M개가 fMRI에서 읽히나 (생성 없음)
#  ⓪ S-3 체크포인트 sha256 · 크기 기록 → ① a10_read.py: 7명 Detail Regressor 입력 추출 + 라벨 세트 4개(로컬 a10_labels.py → $A/a10_labels.npz로 올림) 분류 머리 7 × 4
#  끝나면 결과 + 피험자별 S-3 예측 문장(prism_branch/subs/s3, 기준선 ㉯용)을 $A/a10.tar로 묶음
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a10.sh > /home/oem/jhj/MinD-3D++/logs/a10.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a10; PY=$W/venv/bin/python; mkdir -p $A
CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final.pt
for f in $CK $A/a10_labels.npz; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
echo "=== A-10 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
SHA0=b5cb92aaeaa9a4aeb9129c9f77e3543dcaec6392adedee77ce094159e16803c9   # Pro6000 원본 (small.tar withdraw/manifest/ckpt_sha256.txt, 총괄 12-04)
SHA=$(sha256sum $CK | cut -c1-64); echo "CKPT|$(stat -c %s $CK)|$SHA|원본 $SHA0" | tee $A/ckpt_sha256.txt
[ "$SHA" = "$SHA0" ] || { echo "S-3 체크포인트 sha256이 원본과 다름 — 멈춤"; exit 1; }
# OS 재설치(12-04) 뒤 점검: env · 데이터 · 문장 · GPU
$PY -c "import torch; assert torch.cuda.is_available(); print('ENV|torch', torch.__version__, torch.cuda.get_device_name(0))" || { echo "env 안 됨 — 멈춤"; exit 1; }
NTR=$(grep -c . $DR/annotations/core_train_list.txt); NTE=$(grep -c . $DR/annotations/core_test_list.txt)
for s in sub-0001 sub-0002 sub-0003 sub-0005 sub-0006 sub-0007 sub-0008; do
  n=$(find $DR/$s/npy_data -name "*.npy" 2>/dev/null | wc -l); p=$W/prism_branch/subs/s3/${s}_keep/prompt_text.json
  echo "DATA|$s|npy $n (목록 train $NTR + test $NTE)|문장 $([ -f $p ] && echo 있음 || echo 없음)"; [ $n -ge $NTE ] && [ -f $p ] || { echo "$s 데이터 · 문장 없음 — 멈춤"; exit 1; }
done
cd $W/run
wait_gpu_free a10_read
$PY $PR/a10_read.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --labels $A/a10_labels.npz --out $A 2>&1 | grep -aE "A10_|Error|Traceback|assert"
mkdir -p $A/prompt_s3; for s in sub-0001 sub-0002 sub-0003 sub-0005 sub-0006 sub-0007 sub-0008; do cp $W/prism_branch/subs/s3/${s}_keep/prompt_text.json $A/prompt_s3/$s.json 2>/dev/null || echo "문장 없음 $s"; done
(cd $W && tar cf $A/a10.tar prism_a10/pred_*.npz prism_a10/a10_read_log.json prism_a10/ckpt_sha256.txt prism_a10/prompt_s3)
echo "=== A10_ALL_DONE $(date +%H:%M:%S) | $(ls -la $A/a10.tar | awk '{print $5}') B"
