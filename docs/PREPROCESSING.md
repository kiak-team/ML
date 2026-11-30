# 데이터 전처리 작업 정리

Tor 웹사이트 핑거프린팅(WF) 프로젝트의 **데이터 전처리** 작업 베이스다. 데이터 읽기, 데이터 점검, 피처 추출, 피처 유효성 간단 확인까지 포함한다.

- 데이터 구조와 통계 → [DATA.md](DATA.md)
- 피처 55개의 정의 → [FEATURES.md](FEATURES.md)
- 피처 선택 실험의 단계별 기록 → [EXPERIMENTS.md](EXPERIMENTS.md)

## 폴더 구조와 파일별 역할

```
wf_project/
├─ README.md                  프로젝트 전체 소개 (작성 예정)
├─ requirements.txt           ⑥⑦에 필요한 패키지 (numpy, pandas, scipy, scikit-learn)
├─ docs/
│  ├─ PREPROCESSING.md        ← 이 파일 (전처리 작업 정리)
│  ├─ DATA.md                 데이터 설명 (구조, 통계, 품질 점검)
│  ├─ FEATURES.md             피처 55개 설명
│  ├─ EXPERIMENTS.md          피처 선택 실험 기록 (단계별 가설·결과·결정)
│  └─ OPENWORLD.md            open-world 실험 기록 (앞 14셀 흔적, 피처 실험)
├─ code/
│  ├─ load_data.py            ① 공용 데이터 로더
│  ├─ check_data.py           ② 데이터 품질 점검
│  ├─ explore.py              ③ 기본 통계 (길이·시간·송신 비율)
│  ├─ features.py             ④ 피처 추출 + 피처 분석
│  ├─ eval_nearest_centroid.py ⑤ 피처 유효성 간단 평가
│  ├─ feature_importance.py   ⑥ 랜덤 포레스트 피처 중요도 (sklearn 필요)
│  ├─ experiment.py           ⑦ 피처·모델을 골라 직접 실험 (sklearn 필요)
│  ├─ features_extra.py       ⑧ 추가 피처 150개 추출 (3단계 실험용)
│  ├─ features_extra2.py      ⑧-2 추가 피처 2차 추출 (4단계 실험용)
│  ├─ run_stages.py           ⑨ EXPERIMENTS.md의 단계별 실험 배치
│  ├─ features_ow.py          ⑩ open-world용 피처: 앞 K셀을 버리고 다시 계산
│  ├─ openworld.py            ⑪ open-world 실험 도구 (sklearn 필요)
│  ├─ run_ow_stages.py        ⑫ OPENWORLD.md의 단계별 실험 배치
│  ├─ run_model_stages.py     EXPERIMENTS.md 6단계 배치 (피처셋 × 모델), run_ow_model_stages.py는 OPENWORLD.md 3.8
│  ├─ run_scaling_stages.py   ⑬ k-NN·SVM·LR용 전처리 점검 (EXPERIMENTS.md 6c단계)
│  ├─ feature_importance_cv.py ⑭ 피처 중요도를 train 내부에서만 다시 계산 (⑥의 누수 없는 버전)
│  ├─ plots.py                ⑮ 제안서용 그래프 → figures/
│  └─ sequences.py            ⑯ 시퀀스 모델(DF 등)용 고정 길이 입력 → sequences/
├─ figures/                   ⑮가 만든 그래프 (PNG)
├─ sequences/                 ⑯이 만든 npz (용량이 커서 git에 올리지 않음)
├─ features/
│  ├─ features_mon.csv        ④가 저장한 mon 피처 (19,000행 × site,url,inst + 55열)
│  ├─ features_unmon.csv      ④가 저장한 unmon 피처 (10,000행 × 55열)
│  ├─ features_extra_mon.csv  ⑧이 저장한 추가 피처 (19,000행 × site,url,inst + 150열)
│  ├─ features_extra_unmon.csv ⑧이 저장한 추가 피처 (10,000행 × 150열)
│  ├─ features_extra2_mon.csv ⑧-2가 저장한 추가 피처 (19,000행 × site,url,inst + 171열)
│  ├─ features_extra2_unmon.csv ⑧-2가 저장한 추가 피처 (10,000행 × 171열)
│  └─ ow_skip14_mon/unmon.csv ⑩이 저장한 open-world 피처 (376열). K = 0, 20, 30은 확인용이라 git에 올리지 않음
└─ logs/                      각 코드의 실행 출력
   ├─ check_data.log          ②의 출력
   ├─ explore.log             ③의 출력
   ├─ features_run.log        ④의 출력
   ├─ eval_nearest_centroid.log ⑤의 출력
   ├─ feature_importance.log  ⑥의 출력
   ├─ experiments.csv         ⑦의 실험 기록 (각자 로컬, git에 올리지 않음)
   ├─ features_extra2_run.log ⑧-2의 출력
   ├─ stage1~4.log            ⑨의 단계별 결과
   ├─ features_ow_run.log     ⑩의 출력
   └─ openworld_*.log, ow_*.log ⑪⑫의 결과 (OPENWORLD.md 5절)
```

### ① `code/load_data.py`: 공용 데이터 로더 (**팀 전원이 이 파일로 데이터를 읽는다**)
교수님이 제공한 `load_pickle_code.ipynb`와 **같은 규칙**으로 pkl을 읽는다.
- 라벨 `i // 10` (사이트 95개), 방향 `c > 0`이면 송신(+1) 아니면 수신(-1), 시간 `abs(c)`, 크기는 방향 × 512
- `load_mon(경로)` → 노트북과 같은 `X1`(시간), `X2`(방향×512), `y`(라벨)
- `load_unmon(경로)` → `X1`, `X2`
- `iter_mon(경로)` → 기록을 하나씩 반환해 메모리를 덜 쓴다. URL 번호와 방문 순번(inst)도 함께 반환한다.

```python
import sys; sys.path.insert(0, 'code')
import load_data as ld
X1, X2, y = ld.load_mon('C:/Users/user/Downloads')
```

### ② `code/check_data.py`: 데이터 품질 점검
빈 기록, NaN, 시간 역행, 길이 상한, 0.01초 단위 여부 등을 확인한다. 또한 **`load_data.py`가 교수님 노트북 코드와 같은 결과를 내는지** 29,000개 기록 전부를 비교한다(현재 불일치 0개).

### ③ `code/explore.py`: 기본 통계
길이 분위수, 지속 시간, 송신 비율을 mon과 unmon 각각 출력한다. [DATA.md](DATA.md) 3절의 표가 이 결과다.

### ④ `code/features.py`: 피처 추출 + 분석
1. 기록마다 피처 55개를 추출해 CSV 2개로 저장한다. **모델 학습에 쓰는 결과물이 이 CSV다.**
2. 피처별로 사이트 구분력(η²)과 mon/unmon 구분력(AUC)을 계산한다.
3. 거의 같은 정보를 담은 피처 쌍(상관계수 0.9 초과)을 찾는다.
4. 간단한 분류기(⑤와 동일)로 정확도를 출력한다.

### ⑤ `code/eval_nearest_centroid.py`: 피처 유효성 평가
④가 저장한 CSV를 읽어 아주 단순한 분류기로 정확도를 잰다. **최종 모델이 아니라** "이 피처들로 사이트를 구분할 수 있는가"를 빠르게 확인하는 용도다.
- **분류기 (nearest centroid)**: train 데이터로 사이트별 피처 평균점을 구하고, test 기록을 가장 가까운 평균점의 사이트로 예측한다.
- **분할**: URL마다 방문 20회 중 0\~17번째는 train(17,100개), 18\~19번째는 test(1,900개). 무작위 요소가 없다. (11/15부터 `experiment.py`·`openworld.py`의 test는 URL마다 방문 2개다 ([TEST_SPLIT.md](TEST_SPLIT.md)). 이 절의 ①\~⑯은 옛 분할로 했다.)
- **전처리**: `sign(x)·log(1+|x|)`로 값의 크기를 줄인 뒤 train의 평균과 표준편차로 표준화한다.
- ④와의 차이: 피처 선택용 η²를 **train으로만** 계산한다. ④는 test까지 포함해 계산하므로 데이터 누수가 있다.

### ⑥ `code/feature_importance.py`: 피처 중요도 분석 (sklearn 필요)
⑤와 같은 분할로 랜덤 포레스트를 학습해 "모델이 실제로 어떤 피처를 쓰는가"를 본다. η²는 피처를 하나씩 따로 보지만, 이 분석은 피처끼리 정보가 겹치는 것까지 반영한다.
- **불순도 중요도**: 트리가 분기할 때 그 피처를 얼마나 효과적으로 썼는가
- **permutation 중요도**: test에서 그 피처 값을 섞었을 때 정확도가 얼마나 떨어지는가
- **상관 묶음 permutation**: 서로 대신하는 피처(상관 높음)를 묶음째 섞는다. 하나씩 섞으면 다른 피처가 대신해 중요도가 낮게 나오기 때문이다.
- **그룹 실험**: 그룹만 쓸 때 / 그룹을 뺄 때 정확도 (재학습)
- **mon vs unmon**: open-world에서 어떤 피처가 mon과 unmon을 가르는가
- test 결과를 보고 피처를 고르면 누수가 생긴다. 이 결과는 **방향을 잡는 탐색용**이고, 실제 선택은 train 내부 교차검증으로 한다.

### ⑦ `code/experiment.py`: 피처·모델을 골라 직접 실험 (sklearn 필요)
피처 조합과 모델을 바꿔 가며 정확도를 비교한다. **기본은 train 내부 5-fold 교차검증(CV)이고, test는 `--test`를 줄 때만 쓴다.** 피처를 고르는 동안에는 CV만 보고, 최종 조합이 정해지면 test를 한 번만 본다. test를 보면서 피처를 바꾸면 test에 우연히 맞는 조합을 고르게 된다.

- **피처 지정**: 이름(`first30_out`), 그룹(`@all @count @timing @order @burst @cumul @length`), 제외(`-이름`, `-@그룹`)
  - `@length`는 ⑥에서 한 묶음으로 나온 "기록 길이" 계열 17개다.
- **모델**: 수업에서 다룬 모델 `lr nb svm dt rf et knn mlp`. 하이퍼파라미터는 `-p 키=값`
- **전처리**: 트리 모델(dt, rf, et)은 그대로 쓴다. 나머지는 `sign(x)·log(1+|x|)` 후 표준화한다(기준은 학습 fold로만 계산). `--no-log`, `--no-scale`로 끌 수 있다.
- **CV fold**: `inst % 5`
- 실행할 때마다 `logs/experiments.csv`에 한 줄씩 쌓인다(`--note`로 메모 가능).

```
python -I -X utf8 code/experiment.py --list                          # 피처·그룹·모델 목록
python -I -X utf8 code/experiment.py @all -@timing -m knn -p n_neighbors=3
python -I -X utf8 code/experiment.py n_total frac_out first30_out -m svm -p C=10
python -I -X utf8 code/experiment.py @all -m rf --test               # 최종 1회 평가
```

노트북에서는 다음처럼 쓴다.

```python
import sys; sys.path.insert(0, 'code')
from experiment import run
r = run(['@order', 'n_total'], model='knn', n_neighbors=3)   # r['cv_mean'], r['features']
```

### ⑧ `code/features_extra.py`, ⑨ `code/run_stages.py`: 단계별 피처 실험
⑧은 원본 pkl에서 추가 피처 150개(앞부분 송신 수, 고정 위치 누적합, 버스트 순서, CUMUL식 보간 누적합)를 뽑아 별도 CSV로 저장한다. ④의 CSV는 그대로 둔다. ⑦은 이 CSV가 있으면 자동으로 붙여 `@early @cumulabs @bseq @cumul100 @extra` 그룹으로 쓸 수 있다. ⑨는 [EXPERIMENTS.md](EXPERIMENTS.md)의 단계별 실험을 그대로 다시 돌린다.

```
python -I -X utf8 code/features_extra.py <pkl 폴더> features         # 약 1분
python -I -X utf8 code/run_stages.py 3 | tee logs/stage3.log          # 약 1시간
```

⑧-2 `code/features_extra2.py`는 4단계용 추가 피처 171개(31~100번째 버스트 길이 70개, 처음 100셀의 방향값 100개, 기록의 버스트 수 1개)를 같은 방식으로 별도 CSV에 저장한다. ⑦에서 `@bseqlong @dir @dir50` 그룹으로 쓴다.

```
python -I -X utf8 code/features_extra2.py <pkl 폴더> features        # 약 1분
python -I -X utf8 code/run_stages.py 4 | tee logs/stage4.log          # 약 30분
```

### ⑩ `code/features_ow.py`, ⑪ `code/openworld.py`, ⑫ `code/run_ow_stages.py`: open-world
mon과 unmon은 처음 14셀이 수집 환경 차이로 다르다([OPENWORLD.md](OPENWORLD.md) 2절). ⑩은 기록의 앞 K셀을 버리고 ④⑧⑧-2의 피처를 전부 다시 계산해 `features/ow_skip<K>_*.csv`로 저장한다. ⑪은 mon + unmon으로 open-world 실험을 한다(피처 지정은 ⑦과 같다). ⑫는 단계별 실험을 다시 돌린다.

```
python -I -X utf8 code/features_ow.py <pkl 폴더> features 14            # K당 약 2분
python -I -X utf8 code/openworld.py @all @early @bseq @dir50 @qconst --skip 14 --mode multi   # 후보, RF 약 1분
python -I -X utf8 code/run_ow_stages.py 3c nosvm | tee logs/ow_stage3c_main.log
```

### ⑬ `code/run_scaling_stages.py`: k-NN·SVM·LR용 전처리 점검
후보 131개로 전처리만 바꿔 비교한다([EXPERIMENTS.md](EXPERIMENTS.md) 6c단계). 결과: k-NN·SVM에서 **그룹 가중치(gw)**가 가장 좋아서 `experiment.py`에 `--gw` 옵션으로 넣었다(LR은 손해라 쓰지 않는다). 표준화 뒤 그룹마다 1/√(그룹 크기)를 곱해, `@dir50`(36개)처럼 큰 그룹이 거리를 독차지하지 않게 한다.

```
python -I -W ignore -X utf8 code/experiment.py @all -@const @early @bseq @cumulabs @dir50 -m knn --gw   # 91.9% (gw 없이 90.4%)
```

### ⑭ `code/feature_importance_cv.py`: 피처 중요도 (train 내부)
⑥은 permutation 중요도를 test(inst 18~19)에서 쟀다. ⑭는 train 안에서 5-fold로 나눠, fold마다 나머지로 학습하고 빼 둔 fold에서 섞어 잰다. `base`(55개, ⑥과 비교)와 `cand`(후보 131개)를 돌린다. 그룹 단위 permutation도 낸다.

### ⑮ `code/plots.py`: 제안서용 그래프
`data`(길이·지속 시간·사이트별·방문 순서별), `stages`(피처셋 × 모델), `ow`(open-world ROC·PR + 임계값 표), `importance`(그룹별 중요도). 모두 `figures/*.png`로 저장한다. 아래 "그래프" 절 참고.

### ⑯ `code/sequences.py`: 시퀀스 모델용 입력
기록을 방향 시퀀스(+1 송신, −1 수신)로 바꾸고 길이 L로 맞춘다(길면 뒤를 자르고, 짧으면 0으로 채운다). DF 논문과 같은 형식이다. 아래 "시퀀스 입력" 절 참고.

```
python -I -X utf8 code/sequences.py <pkl 폴더> --stats --skip 14          # 길이 분포·잘리는 비율만 (약 1분)
python -I -X utf8 code/sequences.py <pkl 폴더> --length 5000              # → sequences/seq_L5000_skip0.npz (closed-world)
python -I -X utf8 code/sequences.py <pkl 폴더> --length 5000 --skip 14    # → open-world용
```

## 실행 방법

①~⑤는 Python 3 표준 라이브러리만 사용한다(numpy·sklearn 불필요). `<pkl 폴더>`는 pkl 3개를 둔 폴더다. 아래 명령은 **프로젝트 최상위 폴더(`wf_project/`)에서** 실행한다.

```
python -I code/check_data.py <pkl 폴더>                          # 수 분 소요
python -I code/explore.py    <pkl 폴더>
python -I -X utf8 code/features.py <pkl 폴더> features            # 약 2~3분, CSV 2개 생성
python -I -X utf8 code/eval_nearest_centroid.py features/features_mon.csv
```

⑥은 패키지가 필요하다(`pip install -r requirements.txt`). pkl 없이 `features/`의 CSV만 읽는다.

```
python -I -X utf8 code/feature_importance.py .                  # 약 10~15분
```

## 현재까지 결과 (nearest centroid, 사이트 95개, test 1,900개)

우연히 맞힐 확률은 1/95 = 1.05%다.

| 피처 조합 | 정확도 |
|---|---|
| 전체 55개 | 25.7% |
| 순서·집중도 (10개) | 25.5% |
| 버스트 (11개) | 17.5% |
| 시간 (18개) | 11.4% |
| 개수 (4개) | 10.2% |
| CUMUL (12개) | 8.2% |
| η² 상위 10개 (train 기준) | 10.7% |
| η² 상위 20개 (train 기준) | 9.7% |
| η² 하위 20개 (train 기준) | 15.3% |

- 아주 단순한 분류기로도 우연(1%)보다 훨씬 높으므로, 피처에 사이트 정보가 담겨 있다.
- η² 상위 20개가 하위 20개보다 정확도가 **낮다**. 상위 피처끼리 같은 정보("기록 길이")를 반복해서 담고 있기 때문이다. 피처 선택 시 상관관계도 함께 봐야 한다.
- 강의에서 소개된 기법(k-FP, CUMUL, DF)은 90% 이상이다. 실제 모델(랜덤 포레스트, SVM, k-NN 등)은 모델링 단계에서 이 CSV로 학습한다.

## 랜덤 포레스트 피처 중요도 (⑥, 트리 300개)

전체 55개 피처로 **73.2%** 다. nearest centroid(25.7%)보다 훨씬 높으므로, 피처가 쓸 만하고 이전 결과는 분류기가 너무 단순했던 탓이다.

**1. 기록 길이(트래픽 양)가 가장 중요하지만, 피처 17개가 같은 정보다.**
`n_total`, `n_in`, `cumul_*`, `*_order_*` 등 17개를 묶음째 섞으면 정확도가 **51.7%p** 떨어진다. 하나씩 섞으면 각각 0.5%p 안팎이다. 서로 대신하므로 대표 1~2개면 충분하다.

**2. 기록 앞부분의 방향 패턴이 그다음이다.**

| 피처 | 섞었을 때 정확도 하락 |
|---|---|
| `first30_out` (처음 30셀 중 송신 수) | 5.0%p (단일 피처 1위) |
| `first100_out` | 3.5%p |
| `cumul_at_500` (500번째 셀의 누적합) | 2.7%p |

고정된 셀 위치의 값(`cumul_at_500`)이 길이 대비 비율 위치의 값(`cumul_10pct` 등)보다 유용하다.

**3. 송신 비율과 버스트 리듬**: `frac_out`, `in_burst_mean`, `out_burst_mean`, `conc_std`가 각각 1~2%p를 기여한다.

**그룹 실험**

| 그룹 | 이 그룹만 | 이 그룹을 빼면 |
|---|---|---|
| 순서·집중도 (10개) | 69.2% | 69.0% (유일하게 빼면 손해) |
| CUMUL (12개) | 60.5% | 70.7% |
| 버스트 (11개) | 52.5% | 72.8% |
| 시간 (18개) | 47.1% | 73.3% (빼도 그대로) |
| 개수 (4개) | 38.6% | 72.6% |

- 시간 피처는 사이트 분류에서 다른 피처와 정보가 겹친다. 0.01초 해상도 때문으로 보인다.
- `in_burst_1~3`은 중요도 0이다.

**mon vs unmon**: AUC 0.968. 1위는 `first30_out`이고, `duration`, `t_25pct` 같은 시간 피처가 상위권이다. mon과 unmon의 수집 환경 차이를 배운 것일 수 있으므로 주의한다.

## 그래프 (⑮, `figures/`)

| 파일 | 내용 | 제안서에서 쓸 곳 |
|---|---|---|
| `data_length_mon_unmon.png` | mon/unmon 기록 길이 분포 | 데이터 개요 |
| `data_duration_mon_unmon.png` | mon/unmon 지속 시간 분포 (mon 중앙값 26.0초, unmon 18.9초) | 데이터 개요 |
| `data_length_by_site.png` | 사이트별 길이 중앙값과 25~75% 범위 | 데이터 개요, "길이만으로는 사이트가 갈리지 않는다" |
| `data_by_inst.png` | 방문 순서별 길이·지속 시간 (inst 19 문제) | 분할 설명 |
| `stages_featureset_model.png` | 피처셋 × 모델 5개 CV 정확도 (6단계) | 피처와 이유 |
| `importance_groups.png` | 후보 131개의 그룹별 중요도 (⑭) | 피처와 이유 |
| `ow_roc_pr.png` | open-world ROC·PR 곡선 (96클래스 vs 이진) | 평가 지표 / 예비 결과 |

- 기록 길이는 **최대 약 10,000셀에서 잘려 있다**(mon 최대 9,993, unmon 9,992). 그래서 길이 분포 오른쪽 끝에 몰려 있다. 수집 때 상한을 둔 것으로 보인다.
- 사이트마다 길이가 크게 다르지만(중앙값 144 ~ 9,980셀) 같은 사이트 안에서도 폭이 넓다. 길이 피처만으로는 부족하고, 앞부분 방향 패턴이 필요한 이유다.

## 시퀀스 입력 (⑯)

기록 길이 분포 (`logs/sequences_stats.log`)

| | 평균 | 중앙값 | 95% | 최대 |
|---|---|---|---|---|
| mon | 4,189 | 3,309 | 9,963 | 9,993 |
| unmon | 4,756 | 4,193 | 9,973 | 9,992 |

길이 L로 자르면 (mon / unmon)

| L | 잘리는 기록 | 보존되는 셀 | 평균 0 채움 비율 |
|---|---|---|---|
| 2,000 | 67.8% / 69.9% | 39.7% / 34.0% | 16.8% / 19.1% |
| 3,000 | 55.4% / 60.1% | 54.5% / 47.7% | 24.0% / 24.4% |
| **5,000** (DF 논문) | **33.2% / 43.9%** | **74.9% / 69.4%** | 37.3% / 34.0% |
| 7,000 | 22.2% / 30.8% | 87.8% / 84.9% | 47.4% / 42.3% |
| 10,000 | 0% / 0% | 100% / 100% | 58.1% / 52.4% |

- **L = 5,000을 기본으로 만들었다**(DF 논문 값). mon의 1/3이 잘리지만, 피처 실험에서 사이트 정보는 앞부분에 몰려 있었으므로(처음 50셀 방향, 앞쪽 버스트 순서) 뒷부분을 잘라도 손해가 작을 것으로 본다. 확인은 시퀀스 모델로 해야 한다.
- 10,000이면 하나도 잘리지 않는다. 대신 입력이 2배라 학습이 느리다. 모델 담당이 5,000과 10,000을 비교해 볼 수 있다.
- unmon이 더 많이 잘린다(43.9%). open-world에서 "길이가 L을 넘는다"는 사실 자체가 mon/unmon 차이가 되지 않도록 주의한다.
- open-world에는 `--skip 14`로 만든 파일을 쓴다(앞 14셀 흔적 제거, [OPENWORLD.md](OPENWORLD.md) 2절). closed-world는 skip 0이면 된다.
- 만들어 둔 파일: `sequences/seq_L5000_skip0.npz`, `seq_L5000_skip14.npz` (각 약 6MB, git 제외 — 각자 위 명령으로 만든다). 들어 있는 배열은 `sequences.py` 맨 위 설명 참고.
- 가산점 과제(TrafficSliver)는 트래픽을 여러 경로로 나누는 방어라서, 그 데이터를 받으면 같은 방식으로 다시 만들면 된다.

## 마지막 방문(inst 19)은 수집 상태가 다르다

RF(트리 100개)를 학습할 때마다 방문 2개(2,000 → 1,900개)를 test로 빼면, **어느 2개를 빼도 87\~90%인데 18\~19만 73%** 다.

| | inst 0~17 | inst 18 | inst 19 |
|---|---|---|---|
| 길이 중앙값 | 약 3,300~3,500 | 3,184 | **2,340** |
| 지속 시간 중앙값 | 약 22~26초 | 29.9초 | **40.7초** |
| 초당 셀 수 중앙값 | 약 124~131 | 117 | **76** |
| RF 정확도 (inst 0~17로 학습) | - | 82.2% | **63.7%** |

- inst 19는 더 느리고 짧다. 네트워크가 느렸거나 페이지 로딩이 덜 끝난 기록이 많은 것으로 보인다. 수집 코드가 없어 원인을 확정할 수는 없다.
- `first30_out`, `cumul_at_500` 같은 앞부분 피처는 inst 19에서도 값이 같다. 기록이 덜 끝나도 앞부분은 영향을 받지 않기 때문이다. 길이 계열 피처는 영향을 크게 받는다.
- 따라서 **현재 test(inst 18~19)는 일반적인 방문보다 어려운 세트**다. ⑤⑥의 test 정확도는 낮게 나온 값이고, ⑦의 CV(약 88%)와 직접 비교하면 안 된다.
- **결정 (11/15)**: 방문마다 골고루 뽑도록 바꿨다. 실험과 근거는 ([TEST_SPLIT.md](TEST_SPLIT.md)). 후보 131개에서 옛 분할은 CV − test가 −8.6%p, 새 분할은 +1.0%p다.

**주의**: 분할 1개, 시드 1개 결과다. test 1,900개 기준 ±1%p는 오차 범위이므로 비슷한 순위끼리의 차이는 의미가 없다.

## 변경 기록

- **2026-10-12**: 최초 작성. 피처 추출과 평가.
- **2026-10-13**: 교수님 노트북과 규칙 통일.
  - 공용 로더 `load_data.py` 추가.
  - 첫 셀 `0.0`의 방향을 **송신 → 수신**으로 변경. 이전 코드는 `+0.0`을 송신으로 처리해 노트북과 달랐다.
  - 그 결과 모든 기록에서 `n_out`이 1 감소, `n_in`이 1 증가했다. 방향을 쓰는 피처는 조금씩 바뀌었고 시간만 쓰는 피처는 그대로다. 정확도 변화는 ±0.3%p 이내다.
  - 피처 CSV와 로그를 모두 다시 생성했다.
- **2026-10-15**: 랜덤 포레스트 피처 중요도 분석(⑥) 추가. `requirements.txt` 추가.
- **2026-10-15**: 직접 실험용 `experiment.py`(⑦) 추가. 마지막 방문(inst 19)의 수집 상태가 다르다는 것을 확인했다.
- **2026-10-15**: 단계별 피처 실험(⑧⑨, [EXPERIMENTS.md](EXPERIMENTS.md)) 추가. 2단계 결과로 상수 피처 3개 제거를 채택했다.
- **2026-10-15**: 4단계 실험(⑧-2) 추가. 처음 50셀의 방향값(@dir50)을 채택해 후보 피처셋을 131개로 바꿨다. 31~100번째 버스트 길이(@bseqlong)는 기각했다.
- **2026-10-16**: closed-world 후보 피처셋을 131개(`@all -@const @early @bseq @cumulabs @dir50`)로 변경([EXPERIMENTS.md](EXPERIMENTS.md) 6단계). 4단계의 131개와 개수만 같고 구성이 다르다.
- **2026-10-16**: open-world 실험 추가(⑩⑪⑫, [OPENWORLD.md](OPENWORLD.md)). mon과 unmon은 처음 14셀이 수집 환경 차이로 달라서, open-world 피처는 앞 14셀을 버리고 다시 계산한다. open-world 후보 피처셋 134개.
- **2026-10-16**: 튜닝 전 남은 전처리 작업. ⑬ k-NN·SVM·LR 전처리 점검(그룹 가중치 `--gw` 추가), ⑭ train 내부 중요도, ⑮ 그래프 7개, ⑯ 시퀀스 입력(L = 5,000). open-world ROC·PR 곡선과 임계값 표([OPENWORLD.md](OPENWORLD.md) 3.9).
- **2026-11-15**: test 분할을 URL마다 방문 2개로 변경(`load_data.mon_is_test`) ([TEST_SPLIT.md](TEST_SPLIT.md)).

## 다음에 할 일 (전처리 담당)

- [x] 그래프: mon/unmon 길이 분포, 지속 시간 분포, 사이트별 길이 분포, 방문 순서별, 피처 실험, open-world ROC·PR → ⑮, `figures/`
- [x] 시퀀스 모델(DF 등)용 입력: L = 5,000, 잘리는 비율 확인 → ⑯, "시퀀스 입력" 절
- [x] k-NN·SVM·LR용 전처리 점검 → ⑬, k-NN·SVM에 그룹 가중치 `--gw` 제안 (LR은 유지)
- [x] ⑥ 중요도를 train 내부에서 다시 계산 → ⑭
- [x] open-world용 데이터: unmon 라벨 −1, 무작위 분할(test 1,000개), 앞 14셀 흔적 제거, 피처 실험 ([OPENWORLD.md](OPENWORLD.md))
- [x] 피처 정리: 상수 피처(`in_burst_1~3`) 제거 채택. 길이 계열 축소와 시간 그룹 제거는 모델에 따라 손해라 기각 ([EXPERIMENTS.md](EXPERIMENTS.md) 2단계)
- [x] 앞부분 피처 추가 → `features_extra.py`. 후보 피처셋은 기존 52개 + @early + @bseq (86개), CV RF 95.5% ([EXPERIMENTS.md](EXPERIMENTS.md) 3단계)
- [x] train 내부 교차검증으로 피처 선택 (test는 마지막 1회만) → `experiment.py`, `run_stages.py`
- [x] 앞부분 패턴 확장 → `features_extra2.py`. @dir50 채택, @bseqlong 기각 ([EXPERIMENTS.md](EXPERIMENTS.md) 4단계). 이후 4b단계에서 준상수 13개를 빼 118개, 6단계에서 `@cumulabs`를 더해 **현재 후보 131개**
- [ ] 후보 피처셋으로 모델 튜닝 ([EXPERIMENTS.md](EXPERIMENTS.md) 7단계, 모델 선정 담당)
- [x] test 분할 유지 여부 결정 (inst 19 문제) → URL마다 방문 2개로 변경 ([TEST_SPLIT.md](TEST_SPLIT.md))
