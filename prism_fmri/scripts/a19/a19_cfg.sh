# A19 공통 설정 (a19_prep.sh · run_a19.sh가 source)
A=$W/prism_a19; PY=$W/venv/bin/python; CK=$W/ckpt4090/p10/model_final_5090.pt
FILM=$W/prism_a14/s1/rd_true_l1/film_best.pt; SA=8; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; SNAP="90,30,-30,-90,-150,-210"
SUBS="1 2 3 5 6 7 8"
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
declare -A TOK=([1]=$W/prism_p16/in/s1/test_tokens [6]=$W/prism_p16/in/s6/test_tokens [8]=$W/prism_g33/s8/test/tokens [7]=$W/prism_g33/s7/test/tokens
  [2]=$A/in/s2/test/tokens [3]=$A/in/s3/test/tokens [5]=$A/in/s5/test/tokens)
declare -A FT=([1]=$W/prism_p16/in/s1/ft_best.pt [6]=$W/prism_p16/in/s6/ft_best.pt [8]=$W/prism_g33/s8/ft/ft_best.pt [7]=$W/prism_g33/s7/ft/ft_best.pt
  [2]=$A/in/s2/ft/ft_best.pt [3]=$A/in/s3/ft/ft_best.pt [5]=$A/in/s5/ft/ft_best.pt)
declare -A YS=([1]=$W/prism_a03/yaw/base_s42/yawsel.json [6]=$W/from4090/base_yawsel_s6.json [8]=$W/prism_g33/s8/yaw_lora/yawsel.json [7]=$W/prism_g33/s7/yaw_lora/yawsel.json
  [2]=$W/from4090/base_yawsel_s2.json [3]=$W/from4090/base_yawsel_s3.json [5]=$W/from4090/base_yawsel_s5.json)
# Base 1단계 점유: 1 · 6 · 8 = A14 S3에서 쓴 것(전체 세트와 같음), 2 · 3 · 5 = 4090 Base(prism_g33/s<k>/ss_lora), 7 = 5090 Base
declare -A OCC0=([1]=$W/prism_a14/s3/occ/base_s1_42 [6]=$W/prism_a14/s3/occ/base_s6_42 [8]=$W/prism_a14/s3/occ/base_s8_42 [7]=$W/prism_g33/s7/ss_lora
  [2]=$A/in/s2/ss_lora [3]=$A/in/s3/ss_lora [5]=$A/in/s5/ss_lora)
