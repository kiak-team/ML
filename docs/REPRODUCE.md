# 전체 재현 절차

[README.md](../README.md) 7절에서 옮겨온 문서다. README에는 설치(7.1)와 원본 데이터 없이 약 2분이면 끝나는 빠른 확인(7.2)만 남겼고,
원본 pkl·TrafficSliver zip이 필요한 전체 재현 절차는 분량 때문에 이 문서로 분리했다.

모든 명령은 저장소 최상위 폴더(`ML/`)에서 실행한다. Windows·macOS·Linux 모두 같다.
실행 옵션(`-I -W ignore -X utf8`)의 의미는 README 7.1절에 있다.

---

## 1. 원본 데이터 준비 (피처를 처음부터 만들 때)

pkl과 TrafficSliver zip은 용량 때문에 저장소에 없습니다. 임의의 폴더(아래 `<pkl 폴더>`)에 두고 경로만 넘깁니다.

```
<pkl 폴더>/
├── mon_standard.pkl
└── unmon_standard10.pkl
```

```bash
python -I code/check_data.py <pkl 폴더>                                    # 데이터 품질 점검 (결과 예: logs/check_data.log)
python -I -X utf8 code/features.py        <pkl 폴더> features              # 기본 55개
python -I -X utf8 code/features_extra.py  <pkl 폴더> features              # 추가 150개
python -I -X utf8 code/features_extra2.py <pkl 폴더> features              # 추가 171개
python -I -X utf8 code/features_ow.py     <pkl 폴더> features 14           # open-world용 (앞 14셀 버림) → features/ow_skip14_*.csv
python -I -X utf8 code/sequences.py       <pkl 폴더> --length 5000 --time  # DF 입력 → sequences/seq_L5000_skip0.npz
```

## 2. closed-world 전체 재현

```bash
# ① 모델별 기본 설정 CV, ② random search, ③ 결과 표
python -I -W ignore -X utf8 code/cw_tuning.py base -m lr knn svm rf et lgbm hgb
python -I -W ignore -X utf8 code/cw_tuning.py tune -m lgbm -n 6
python -I -W ignore -X utf8 code/cw_tuning.py tune -m knn -n 10
python -I -W ignore -X utf8 code/cw_tuning.py summary

# ④ DF 1D-CNN (Colab GPU 권장). 5-fold OOF 저장
python -I -W ignore -X utf8 code/cw_df.py --epochs 60 --tag base
python -I -W ignore -X utf8 code/cw_df.py --epochs 60 --input dir+iat --tag iat

# ⑤ 앙상블 비교 (OOF 확률만 쓰므로 재학습 없음), 오류 분석, 그래프
python -I -W ignore -X utf8 code/cw_tuning.py ensemble --members lgbm_tuned et_base rf_base df_base df_iat knn_tuned lr_base
python -I -W ignore -X utf8 code/cw_error.py --members lgbm_tuned et_base rf_base df_base df_iat knn_tuned lr_base
python -I -W ignore -X utf8 code/cw_plots.py
```

- 결과는 `results/closedworld_results.csv`, `results/cw_best_params.json`, `results/cw_ensemble.json`에 쌓입니다.
- OOF 예측(`results/cw_oof/*.npz`)은 모델당 수 MB라 저장소에 넣지 않았습니다. ①~④를 돌리면 다시 생깁니다.
- DF는 로컬 CPU에서 epoch당 약 8분이라 Colab 사용을 권장합니다. 순서는 `code/cw_df.py` 첫 부분에 있습니다.

#### test (1회, 이미 실행함)

```bash
# DF 멤버를 전체 train으로 다시 학습 (Colab)
python -I -W ignore -X utf8 code/cw_df.py --final --epochs 60 --tag base
python -I -W ignore -X utf8 code/cw_df.py --final --epochs 60 --input dir+iat --tag iat
# 최종 stack + 비교용 단일 모델
python -I -W ignore -X utf8 code/cw_tuning.py test \
  --final stack:lgbm_tuned+et_base+rf_base+df_base+df_iat+knn_tuned+lr_base \
  --compare lgbm_tuned et_base rf_base df_base df_iat knn_tuned lr_base
```

`results/cw_test_LOCK`이 있으면 test가 다시 돌지 않습니다(test를 두 번 보지 않기 위한 장치). 재현 목적으로 다시 돌릴 때만 `--force`를 붙입니다.
test 예측은 `results/cw_test/`에, 출력은 `logs/cw_test.log`에 있습니다.

## 3. open-world 전체 재현

분할 파일(`splits/`)과 피처 CSV는 저장소에 있으므로 E1\~E5, E7\~E10은 바로 돌릴 수 있습니다. 분할 재생성·누수 확인·E6에는 TrafficSliver zip이 필요합니다(`<폴더>`).

```bash
# 분할 파일 재생성 (다시 돌려도 같은 파일), 앞 14셀 누수 확인 (zip을 풀지 않음, 약 20초)
python -I -W ignore -X utf8 code/ow_splits.py   "<폴더>/mon.zip" "<폴더>/unmon.zip" > logs/ow_splits.log
python -I -X utf8 code/ow_leak_check.py         "<폴더>/mon.zip" "<폴더>/unmon.zip" > logs/ow_leak_check.log

# 시나리오 실험 (RF, 376개 피처)
python -I -W ignore -X utf8 code/ow_run.py e1      > logs/ow_e1.log     # 베이스라인 (visit / subpage)
python -I -W ignore -X utf8 code/ow_run.py e2      > logs/ow_e2.log     # 불균형 처리 비교
python -I -W ignore -X utf8 code/ow_run.py e3      > logs/ow_e3.log     # 임계값 sweep (규칙 A·B)
python -I -W ignore -X utf8 code/ow_run.py e4      > logs/ow_e4.log     # 앞 14셀 버림 vs 그대로
python -I -W ignore -X utf8 code/ow_run.py e5      > logs/ow_e5.log     # binary

# E6: TrafficSliver open-world (zip → npz → 피처 → RF)
python -I -X utf8 code/ow_sliver.py build "<폴더>/mon.zip" "<폴더>/unmon.zip"
python -I -W ignore -X utf8 code/ow_sliver.py feats > logs/ow_e6_feats.log
python -I -W ignore -X utf8 code/ow_sliver.py run   > logs/ow_e6.log

# 모델·피처·튜닝 (후보 134개)
python -I -W ignore -X utf8 code/ow_models.py e7   > logs/ow_e7.log     # 모델 비교 (HGB l2=1 포함)
python -I -W ignore -X utf8 code/ow_models.py e8   > logs/ow_e8.log     # 피처 그룹 (RF, LR)
python -I -W ignore -X utf8 code/ow_models.py e9   > logs/ow_e9.log     # 피처 선택 (η², 상관 필터)
python -I -W ignore -X utf8 code/ow_models.py e10  > logs/ow_e10.log    # RF 격자 탐색
python -I -W ignore -X utf8 code/ow_models.py e10b > logs/ow_e10b.log   # 불균형 재확인 + subpage 모드 (0.640)

# test 1회 (이미 실행함). --dry는 CV fold 0을 test 대신 써서 파이프라인만 확인합니다
python -I -W ignore -X utf8 code/ow_test.py --dry > logs/ow_test_dry.log
python -I -W ignore -X utf8 code/ow_test.py --plot                       # 저장된 test 결과로 그림만 (test 재계산 없음)
```

`ow_test.py`는 `results/openworld_results.csv`에 `TEST-` 행이 이미 있으면 실행을 거부합니다. 각 실험의 설정과 실행 시간은 [reports/openworld.md](../reports/openworld.md)에 있습니다.

## 4. 가산점: TrafficSliver

TrafficSliver zip은 저장소 밖(예: `~/Downloads`)에 둡니다. 피처 CSV는 각 약 220MB라 저장소에 넣지 않았습니다. RAM 32GB를 권장합니다.

```bash
python -I -X utf8 code/load_data.py <폴더>/mon.zip   <폴더>/sliver_mon.npz            # zip → npz (각 3~4분)
python -I -X utf8 code/load_data.py <폴더>/unmon.zip <폴더>/sliver_unmon.npz
python -I -W ignore -X utf8 code/features_sliver.py <폴더>/sliver_mon.npz   features/sliver_mon_v2.csv
python -I -W ignore -X utf8 code/features_sliver.py <폴더>/sliver_unmon.npz features/sliver_unmon_v2.csv
python -I -W ignore -X utf8 code/final_test_sliver.py v2      > logs/final_test_sliver_v2.log   # closed-world 최종 test
python -I -W ignore -X utf8 code/openworld_sliver.py v2       > logs/openworld_sliver_v2.log    # open-world
```

---

## 5. 그래프 다시 그리기

| 명령 | 그림 |
|---|---|
| `code/plots.py data stages importance` | 데이터 분포, 피처셋·중요도 그래프 (`data_*.png`, `stages_*.png`, `importance_groups.png`) |
| `code/cw_plots.py` | closed-world 모델·앙상블·fold·다양성·test (`cw_*.png`) |
| `code/cw_error.py` | closed-world 오류 분석 (`cw_errors.png`) |
| `code/ow_run.py e2plot` | open-world 불균형 처리 비교 (`ow_e2_*.png`). E3~E5 그림은 각 실험을 돌릴 때 함께 그려집니다 |
| `code/ow_models.py e7plot` / `e8plot` / `e9plot` / `e10plot` | open-world 모델 비교·피처 그룹·피처 선택·튜닝 (`ow_e7_*.png` ~ `ow_e10_*.png`) |
| `code/ow_test.py --plot` | open-world test (`ow_test.png`) |

