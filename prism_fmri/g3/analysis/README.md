# G-3 · G-4 · G-5 로컬 분석 스크립트 (Pro6000 세션, 12-02)

대상 16개 = `../g3_test16_cat.tsv` (피험자 1 test: 차 8 · 의자 · 소파 · 캐비닛 · 램프 2개씩). 경로는 로컬 Windows(`.보고 자료/…/_src/`) 기준 — 서버에서 쓰려면 맨 위 경로 변수만 바꾼다.

| 파일 | 하는 일 |
|---|---|
| `g3_an.py` | G-3: GT 구조 · A · 얼린 1단계 점유 비교, 채움 비율 |
| `g3_an2.py` | G-3: 닫힘(closing) · 덩어리 수 |
| `g4_an.py` · `g5_an.py` | 조건별 구조 수치 + 정성 그림 (행 = 자극 · GT · 얼린 · … ) |
| `g4b_an.py` | 104개 8지표 + "다른 물체" 비율 (Semantic 범주 맞음 중 생성 CLIP 범주 ≠ 정답, telephone 뺀 값 · 포함 값) |
| `plot_g3_qual.py` | G-3 정성 그림 |

구조 수치 정의 (`g4_an.py` · `g5_an.py`):
- 점유: `np.unpackbits(np.load('<조건>/ss/occ/<uid>.npy'))[:64**3].reshape(64,64,64)` (1단계 디코더 출력 > 문턱, 기본 0)
- 덩어리 수: `scipy.ndimage.label(occ, structure=np.ones((3,3,3)))[1]` (26-연결)
- IoU: GT 구조(`prism_g3/ss_gt/occ`)와 `|g & o| / |g | o|`
- 찢어진 차는 수치가 아니라 뷰 0 렌더를 눈으로 셈 (창 · 옆면 · 지붕이 뚫려 안이 보이거나 표면이 조각남)
