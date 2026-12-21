#!/bin/bash
# A24: 선행 논문 지표 재측정 (5090 GPU 0, 우리 CPU 몫)
W=/home/oem/jhj/MinD-3D++; A=$W/prism_a24; PY=$W/venv/bin/python; C=$A/code/prism_fmri
M=""
for s in 1 2 3 5 6 7 8; do
  [ $s = 1 ] && b=a12_Rnb || b=A15_nb_s$s
  case $s in 1|6|8) f=A14S3_a14_s$s;; 2|3|5) f=A19_x_full_s$s;; 7) f=A19_full_s7;; esac
  case $s in 2|3|5) n=A19_x_noA_s$s;; *) n=A19_noA_s$s;; esac
  M="$M,$s:base:$b,$s:all:$f,$s:noA:$n"
done
M=${M#,}
export PYTHONPATH=$A/pylib TORCH_HOME=$A/torch XDG_CACHE_HOME=$A/cache HOME_CACHE=$A/cache
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7 $PY $C/scripts/a24/a24_metrics.py --sets "$M" --out $A/out
