#!/bin/bash
# Pro6000 철수 (12-03): 우리 폴더 목록 만들기 — 읽기 전용(쓰는 곳은 $W/withdraw 하나). 결과 $W/withdraw/inv.tar 하나로 받음
# 사용: bash withdraw_inv.sh
source /home/oem/jhj/MinD-3D++/jhj_guard.sh || exit 1
W=/home/oem/jhj/MinD-3D++; MG=/home/oem/jhj/meshgen_tools; O=$W/withdraw; mkdir -p $O/tools; F=$O/inv.txt
PRUNE=( \( -path '*/venv' -o -path '*/cache' -o -path '*/.cache' -o -path '*/tools/blender*' -o -path '*/.git' -o -path "$O" \) -prune -o )
{
echo "## date $(date '+%F %T')"
echo "## /home/oem/jhj 맨 위"; ls -la /home/oem/jhj
echo "## ps (명령줄에 /home/oem/jhj)"; ps -eo pid,user,lstart,args | grep /home/oem/jhj | grep -v grep | cut -c1-260
echo "## GPU"; nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
echo "## df"; df -h $W
echo "## du 1단계"; du -sh $W/* $MG/* 2>/dev/null
echo "## du 3단계 (10 MB 이상, venv · cache · blender · .git 뺌)"
du -h -d 3 -t 10M --exclude=venv --exclude=cache --exclude=.cache --exclude='blender*' --exclude=.git $W $MG 2>/dev/null | sort -k2
echo "## 폴더별 파일 수 (2단계)"
find $W $MG -mindepth 1 -maxdepth 2 -type d -not -path '*/venv*' -not -path '*/cache*' -not -path '*/.git*' -not -path '*/tools/blender*' | sort | while read d; do echo "$(find "$d" -type f 2>/dev/null | wc -l)	$d"; done
echo "## 가중치 · 체크포인트 (1 MB 이상)"
find $W $MG "${PRUNE[@]}" -type f \( -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.safetensors' -o -name '*.bin' -o -name '*.npz' \) -size +1M -printf '%s\t%TY-%Tm-%Td %TH:%TM\t%p\n' | sort -k3
echo "## tar"
find $W $MG "${PRUNE[@]}" -type f -name '*.tar*' -printf '%s\t%TY-%Tm-%Td %TH:%TM\t%p\n' | sort -k3
echo "## 평가 값 파일 (values.txt · *_an.json · clip json · steer.json · prompt_text.json)"
find $W "${PRUNE[@]}" -type f \( -name values.txt -o -name steer.json -o -name prompt_text.json -o -path '*/clip/*.json' \) -printf '%s\t%p\n' | sort -k2
echo "## GLB 수 (폴더별)"
find $W "${PRUNE[@]}" -type f -name '*.glb' -printf '%h\n' | sed -E 's#/[^/]+$##' | sort | uniq -c
echo "## git"
find $W $MG -maxdepth 5 -name .git -not -path '*/venv/*' -not -path '*/cache/*' | while read g; do r=$(dirname "$g"); echo "### $r"; git -C "$r" log -1 --format='%h %ad %s' --date=short; git -C "$r" branch --show-current; git -C "$r" status --short | head -80; done
echo "## logs"; ls -la $W/logs 2>/dev/null | tail -n +2; du -sh $W/logs 2>/dev/null
} > $F 2>&1
# 환경 기록
for v in $W/venv $MG/venv; do n=$(basename $(dirname $v)); $v/bin/python -c "import importlib.metadata as m, sys; print(sys.version); print('\n'.join(sorted(f'{d.metadata[\"Name\"]}=={d.version}' for d in m.distributions())))" > $O/freeze_$n.txt 2>&1; done
# 도구 원본 (로컬 서버도구/pro6000/과 대조용)
cp -p $W/jhj_guard.sh $MG/mg_guard.sh $O/tools/ 2>/dev/null; ls $W/*.sh $W/*.py $MG/*.sh 2>/dev/null >> $F
for f in $W/*.sh $W/*.py; do [ -f "$f" ] && cp -p "$f" $O/tools/; done
cd $W && tar -cf $O/inv.tar withdraw/inv.txt withdraw/freeze_*.txt withdraw/tools
echo "INV_DONE $(date +%H:%M:%S) | inv.txt $(wc -l < $F)줄 | $(du -h $O/inv.tar | cut -f1)"
