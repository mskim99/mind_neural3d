#!/bin/bash
# Q-1 (12-07 총괄 인계, 사용자 요청 20:50): 지금 기준 모델(P-9 인코더 + 얼린 TRELLIS + Appearance 쌍 1 조향 · seed 42)로 rifle · bench · car · loudspeaker · airplane test 40개 × 7명 생성 + TRELLIS 자체 렌더 2장 + CLIP 13범주
#  피험자마다: ① P-9 test 추론(1번은 G-10b 것) ② 문장 "a {Semantic 예측 범주}" · 조향 쌍 1 α = 0.5 × clip(app[0], ±2) (T-1 s1_p1.json과 같은 식, app[0] = 그 z) ③ gen --snap 0,45 ④ CLIP(d1_clip.py, CPU)
#  여러 GPU에서 같이 돌릴 때 피험자 단위로 나눔: claim/s0k 폴더를 먼저 만든 쪽이 그 피험자를 맡음
# 사용: nohup bash run_q1_4090.sh <GPU> "1 2 3 5 6 7 8" > $W/logs/q1_g<GPU>.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); GPU=$1 source $SD/common.sh || exit 1
Q=$W/prism_q1; CK=$W/prism_p9/run/model_final.pt; DR=$W/data/fMRI-Shape; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base
export GEN_LOCK=$Q/gen_gpu$1.lock   # GPU마다 다른 잠금 (같은 잠금이면 다른 GPU 생성과 한 번에 하나씩만 돎)
mkdir -p $Q/logs $Q/claim $Q/in $Q/gen $Q/clip; mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU $1에 다른 사람 — 멈춤"; exit 1; }
echo "=== Q-1 시작 GPU $1 피험자 [$2] $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4}')"
for k in $2; do s=s0$k; mkdir $Q/claim/$s 2>/dev/null || { echo "SKIP|$s (다른 GPU가 맡음)"; continue; }
  I=$Q/infer_test/sub-000${k}_keep
  if [ $k = 1 ]; then mkdir -p $Q/infer_test; [ -e $I ] || ln -s $W/prism_g10b/infer_test/sub-0001_keep $I
  else [ -f $I/components.npz ] || (cd $W/MinD-3D && $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-000$k --split test --perceptive keep --out $Q/infer_test) > $Q/logs/infer_$s.log 2>&1; fi
  $W/venv/bin/python - $I $DR/annotations/core_test_list.txt $Q/in/$s <<'PY'
import sys, os, json, numpy as np
I, L, O = sys.argv[1:]; os.makedirs(O, exist_ok=True)
NM = {'02691156': 'an airplane', '02828884': 'a bench', '02933112': 'a cabinet', '02958343': 'a car', '03001627': 'a chair', '03211117': 'a monitor', '03636649': 'a lamp',
      '03691459': 'a loudspeaker', '04090263': 'a rifle', '04256520': 'a sofa', '04379243': 'a table', '04401088': 'a telephone', '04530566': 'a boat'}   # prism_t1/in/prompt_text.json과 같은 낱말
KEEP = ['04090263', '02828884', '02958343', '03691459', '02691156']   # rifle · bench · car · loudspeaker · airplane
d = np.load(f'{I}/components.npz', allow_pickle=True); cl = [str(c) for c in d['classes']]
U = [l.strip() for l in open(L) if l.strip() and l.split('/')[0] in KEEP]; tgt = {u.split('/')[1]: u.split('/')[0] for u in U}
pt, st, cat = {}, {}, {}
for n, cp, c, ap in zip(d['name'], d['cls_pred'], d['cls'], d['app']):
    u = str(n).split('/')[-1]
    if u not in tgt: continue
    an = NM[cl[int(cp)]]; z = float(ap[0]); pt[u] = an
    st[u] = {'plus': f'{an} with fine surface details and patterns', 'minus': f'{an} with a smooth plain surface', 'alpha': round(0.5 * float(np.clip(z, -2, 2)), 4), 'z': round(z, 4)}
    cat[u] = {'gt': tgt[u], 'sem': cl[int(cp)], 'sem_ok': cl[int(cp)] == tgt[u]}
os.makedirs(f'{O}/tokens', exist_ok=True)
for u in pt:
    if not os.path.exists(f'{O}/tokens/{u}.npy'): os.symlink(f'{I}/tokens/{u}.npy', f'{O}/tokens/{u}.npy')
json.dump(pt, open(f'{O}/prompt_text.json', 'w'), indent=0); json.dump(st, open(f'{O}/steer.json', 'w'), indent=0); json.dump(cat, open(f'{O}/sem_cat.json', 'w'), indent=0)
print('PREP', len(pt), '개 · Semantic 범주 맞음', sum(v['sem_ok'] for v in cat.values()))
PY
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $Q/in/$s/tokens --slat_text $Q/in/$s/prompt_text.json --slat_steer $Q/in/$s/steer.json --text_model $TM --seed 42 --snap 0,45 --out $Q/gen/$s > $Q/logs/gen_$s.log 2>&1
  grep -aE "GEN_DONE|Error|Traceback" $Q/logs/gen_$s.log | tail -2
  mgpy $PR/d1_clip.py --dirs $s=$Q/gen/$s --out $Q/clip > $Q/logs/clip_$s.log 2>&1; grep -aE "CLIP_DONE|Error" $Q/logs/clip_$s.log | tail -1
  echo "Q1_SUBJ_DONE|$s|GLB $(ls $Q/gen/$s/*/*.glb 2>/dev/null | wc -l)|렌더 $(ls $Q/gen/$s/*/1.png 2>/dev/null | wc -l)|$(date '+%H:%M:%S')"
done
echo "=== Q1_DONE GPU $1 $(date '+%m-%d %H:%M:%S')"
