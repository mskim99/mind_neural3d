#!/bin/bash
# G-11 (12-07 총괄 인계, 사용자 확인 18:19): 조건 토큰 정답을 프레임 0 한 장 → 6뷰로 바꾸면 얼린 TRELLIS 형상 상한이 오르나 (학습 없음). GPU 3
#  ① 1번 test 104개 6뷰(영상 프레임 38 · 58 · 77 · 96 · 115 · 134 = vframes 2 ~ 7) DINO 토큰 — dino 모드(지금 정답과 같은 전처리)
#  ② ㉠ 프레임 0 정답 토큰(data/shape_targets/dino) · ㉡ 6뷰 쌓은 토큰 [6, 1374, 1024] → gen (형상 단계만 다중 이미지 stochastic, 외형 = 기준 설정: 텍스트판 + 쌍 1 조향, seed 42) + 1단계 점유 저장
#  ③ 다섯 물체 먼저 → GPU 렌더 → 104개
# 사용: nohup bash run_g11_4090.sh > $W/logs/g11.log 2>&1 &   (G 폴더 prism_g11/vf = 104개 vframes 링크, 미리 만듦)
SD=$(cd "$(dirname "$0")" && pwd); GPU=3 source $SD/common.sh || exit 1
G=$W/prism_g11; IN=$W/prism_t1/in; PT=$IN/prompt_text.json; ST=$IN/steer.json; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; D0=$W/data/shape_targets/dino
mkdir -p $G/logs $G/tok1 $G/tok6; mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU 3에 다른 사람 — 멈춤"; exit 1; }
[ $(ls $G/vf | wc -l) -eq 104 ] || { echo "vf 104개 아님 — 멈춤"; exit 1; }
echo "=== G-11 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU 3 | 디스크 $(df -h $W | tail -1 | awk '{print $4}')"
for k in 2 3 4 5 6 7; do mgpy $PR/trellis_tools.py dino --trellis_repo $TR --frames $G/vf --view $k --out $G/dv/v$k 2>&1 | grep -aE "DINO_DONE|cond shape|Error"; echo "DINO|v$k|$(ls $G/dv/v$k/*.npy | wc -l)"; done
mgpy -c "
import os, numpy as np
G='$G'; U=sorted(os.listdir(G+'/vf'))
for u in U:
    np.save(f'{G}/tok6/{u}.npy', np.stack([np.load(f'{G}/dv/v{k}/{u}.npy') for k in range(2, 8)]))
    if not os.path.exists(f'{G}/tok1/{u}.npy'): os.symlink('$D0/'+u+'.npy', f'{G}/tok1/{u}.npy')
print('STACK', len(U), np.load(f'{G}/tok6/{U[0]}.npy').shape, np.load(f'{G}/tok1/{U[0]}.npy').shape)"
cut -f1 $G/fig5.txt > $G/fig5_uid.txt
for c in 1 6; do mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $G/tok$c --gen_names $G/fig5_uid.txt --slat_text $PT --slat_steer $ST --text_model $TM --seed 42 --save_occ 1 --out $G/g$c 2>&1 | grep -aE "GEN_DONE|Error"; done
mgpy $PR/g9_glbsnap.py --dirs f0=$G/g1,v6=$G/g6 --names $G/fig5_uid.txt --out $G/snap 2>&1 | tail -1
echo "=== G11_FIG_DONE $(date '+%m-%d %H:%M:%S')"
for c in 1 6; do mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $G/tok$c --slat_text $PT --slat_steer $ST --text_model $TM --seed 42 --save_occ 1 --out $G/g$c 2>&1 | grep -aE "GEN_DONE|Error"; echo "GEN|tok$c|$(ls $G/g$c/*/*.glb | wc -l)"; done
echo "=== G11_DONE $(date '+%m-%d %H:%M:%S')"
