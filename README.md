# Kiak! — Tor 웹사이트 핑거프린팅(Website Fingerprinting)

Tor 사용자의 암호화된 트래픽에서 셀의 방향과 시각만 보고 어떤 웹사이트를 방문했는지 맞히는 공격 모델을 만들고 평가했습니다.
closed-world, open-world, 그리고 가산점 과제인 TrafficSliver 방어 깨기까지 세 과제를 수행했습니다.

## 한눈에 보는 최종 결과

모든 test 점수는 모델·피처·하이퍼파라미터·결합 방법을 CV로 먼저 확정한 뒤 test를 한 번만 본 값입니다.

| 과제 | 최종 모델 | CV (train 5-fold) | test (1회) |
|---|---|---|---|
| closed-world (95개 사이트 분류) | 7개 모델 stacking (LightGBM·ExtraTrees·RandomForest·DF·DF-iat·k-NN·LR) | 98.09% ± 0.59 | **정확도 98.79%** [98.19, 99.19] |
| open-world (감시 대상 95개 + 그 외) | RandomForest, 96클래스, 임계값 판정 | TPR 89.4% @ FPR 1% | **TPR 90.6% @ FPR 0.8%**, TPR 82.1% @ FPR 0.1% |
| 가산점: TrafficSliver split | RandomForest, 시간 피처 202개 | 16.1% | **정확도 17.0%** (방어 없는 join 기준 90.6%, 무작위 1.05%) |

[ ]는 Wilson 95% 신뢰구간입니다. TPR은 감시 대상 방문 중 사이트까지 맞힌 비율입니다.

### 핵심 발견

- **앞 14셀의 수집 흔적을 찾아 제거했습니다.** 이 패턴 하나로 감시 대상 여부가 99.99% 맞았습니다. 사이트 정보가 아니므로 open-world 피처는 모두 앞 14셀을 버리고 계산했습니다(2.2절).
- **마지막 방문(inst 19)이 짧고 느려서 test 분할을 바꿨습니다.** 마지막 방문을 test로 두면 test가 CV보다 8.6%p 낮았습니다. URL마다 방문 2개를 고르게 뽑자 CV와 test의 차이가 0.7~1.5%p로 줄었습니다(2.2절, 6.1절).
- **앙상블은 모델 개수보다 다양성이 중요했습니다.** 비슷한 트리 모델 12개(97.50%)보다 성격이 다른 7개(98.09%)가 높았습니다(4.1절).
- **open-world 모델은 사이트보다 페이지 단위 지문을 배웁니다.** 같은 URL의 다른 방문은 잘 맞히지만, 처음 보는 하위 페이지에서는 TPR이 약 25%p 떨어집니다(6.2절).
- **TrafficSliver split에서는 시간 피처만 유효했습니다.** 방향·순서 피처는 정보를 잃었고(7.5%), 시간 피처를 새로 설계해 17.0%까지 올렸습니다(4.3절).

### 목차

1. [문제 정의 및 프로젝트 개요](#1-문제-정의-및-프로젝트-개요)
2. [데이터](#2-데이터)
3. [피처](#3-피처)
4. [모델 및 하이퍼파라미터 선택 근거](#4-모델-및-하이퍼파라미터-선택-근거)
5. [실험 설정과 실험 환경](#5-실험-설정과-실험-환경)
6. [실험 결과 및 해석](#6-실험-결과-및-해석)
7. [코드 실행 방법](#7-코드-실행-방법)
8. [폴더 구조](#8-폴더-구조)
9. [상세 문서](#9-상세-문서)

---

## 1. 문제 정의 및 프로젝트 개요

### 위협 모델

Tor는 트래픽을 암호화하고 여러 중계 노드를 거치게 합니다. 그래서 사용자와 연결된 구간(예: 같은 Wi-Fi, ISP)을 보는 공격자는 어느 사이트에 접속하는지 알 수 없습니다.
하지만 공격자는 여전히 셀(512바이트 고정 크기)의 방향(송신/수신)과 시각은 볼 수 있습니다.
사이트마다 페이지 구성(이미지 수, 스크립트 크기, 로딩 순서)이 달라서 이 패턴이 사이트별 "지문"이 됩니다.
이 지문으로 방문 사이트를 맞히는 것이 웹사이트 핑거프린팅(WF)입니다.

### 세 가지 과제

| 과제 | 질문 | 입력 → 출력 | 주 지표 |
|---|---|---|---|
| closed-world | 사용자가 감시 대상 95개 사이트 중 하나에 접속했다고 가정할 때, 어느 사이트인가? | 트래픽 1개 → 사이트 0~94 | 정확도 |
| open-world | 감시 대상이 아닌 수많은 사이트가 섞여 있을 때, 감시 대상을 골라내고 어느 사이트인지까지 맞힐 수 있는가? | 트래픽 1개 → 사이트 0~94 또는 "감시 대상 아님(−1)" | TPR, FPR, precision, ROC·PR 곡선 |
| 가산점: TrafficSliver | 트래픽을 5개 경로로 쪼개는 방어(TrafficSliver)를 적용하면, 경로 하나만 보는 공격자가 여전히 사이트를 맞힐 수 있는가? | split 1개 → 사이트 0~94 | 정확도 (+ open-world) |

### 전체 흐름

```mermaid
flowchart LR
    A["원본 pkl<br/>mon 19,000 / unmon 10,000"] --> B["load_data.py<br/>방향·시각 변환"]
    B --> C["피처 추출<br/>features*.py → features/*.csv"]
    B --> D["시퀀스<br/>sequences.py (길이 5,000)"]
    C --> E["closed-world<br/>cw_tuning.py<br/>트리·k-NN·LR·SVM·MLP"]
    D --> F["DF 1D-CNN<br/>cw_df.py (Colab GPU)"]
    E --> G["OOF 확률 → 7개 모델 stacking"]
    F --> G
    C -->|"앞 14셀 버린 피처"| H["open-world<br/>ow_models.py → ow_test.py"]
    I["TrafficSliver zip"] --> J["features_sliver.py"] --> K["final_test_sliver.py"]
```

---

## 2. 데이터

### 2.1 구성

| 파일 | 크기 | 내용 |
|---|---|---|
| `mon_standard.pkl` | 717MB | 감시 대상 95개 사이트 × 사이트당 URL(하위 페이지) 10개 × URL당 방문 20회 = 19,000개 |
| `unmon_standard10.pkl` | 428MB | 감시 대상 아님, 서로 다른 사이트 10,000개 (라벨 없음) |
| TrafficSliver `mon.zip`, `unmon.zip` (가산점) | — | 방문 19,000 + 19,000회, 방문마다 split 5개 + join 1개 파일 |

- 기록 하나는 셀 시퀀스입니다. 값의 절댓값은 첫 셀 기준 시각(초)이고, 부호는 방향(+ 송신, − 수신)입니다.
- 사이트마다 정확히 200개라 closed-world에는 클래스 불균형이 없습니다.
- 기록 길이 중앙값은 mon 3,309셀, unmon 4,193셀이고, 최대 약 10,000셀에서 잘려 있습니다.

<p align="center"><img src="figures/data_length_mon_unmon.png" width="720"></p>

### 2.2 데이터에서 발견한 두 가지 문제와 처리

#### ① 앞 14셀의 수집 흔적 (open-world 누수)

감시 대상 기록의 99.98%는 처음 14셀의 방향 패턴이 같았고, 감시 대상 아님 기록에서는 10,000개 중 1개뿐이었습니다.
"8번째 셀(인덱스 7, `dir_008`)이 송신이면 감시 대상"이라는 규칙 하나로 이진 판별 정확도가 99.99%가 됩니다.
사이트 내용이 아니라 수집 과정의 흔적(수업 공지로 확인)이므로, **open-world에서는 모든 기록의 앞 14셀을 버리고 피처를 다시 계산했습니다.**
버린 뒤에는 이 규칙이 통하지 않습니다(정확도 0.58). closed-world는 mon끼리 비교라 영향이 없습니다(RF·134개 피처 CV 정확도가 버리기 전 95.56%, 버린 뒤 95.67%).
TrafficSliver의 join 파일에도 같은 흔적이 있었고, split 중에도 join의 시작 구간을 그대로 받은 일부(mon 3.4%, unmon 4.5%)에 흔적이 남아 있었습니다.
open-world 재검증(E6)에서는 join과 split 모두 앞 14셀을 버렸습니다(6.3절).

#### ② 마지막 방문(inst 19)의 이상

각 URL의 20번째 방문은 기록이 짧고(길이 중앙값 2,340 vs 약 3,400) 느립니다(지속 시간 40.7초 vs 약 25초).
처음에는 마지막 두 방문을 test로 썼는데, 이 때문에 test가 CV보다 8.6%p 낮게 나왔습니다.
**URL마다 방문 2개를 고르게 뽑는 분할로 바꿨고**(`load_data.mon_is_test`), inst 19 정확도는 따로 보고합니다.

<p align="center"><img src="figures/data_by_inst.png" width="720"></p>

### 2.3 데이터 분할

| | train | test (끝까지 보지 않음) | CV fold |
|---|---|---|---|
| mon | 17,100 | 1,900 (URL마다 방문 2개) | `inst % 5` (방문 번호 기준 5-fold) |
| unmon (open-world) | 9,000 | 1,000 (시드 0 무작위, 학습에 쓰지 않은 사이트) | 섞은 순서 `i % 5` |
| TrafficSliver | 방문 17,100 (split 78,331개) | 방문 1,900 (10%) | 방문 단위 GroupKFold(5) |

분할은 `splits/*.csv`에 파일로 고정돼 있어 누가 돌려도 같은 행이 train/test에 들어갑니다.
같은 방문에서 나온 split 5개와 join은 항상 같은 쪽에 들어갑니다.

---

## 3. 피처

기록 하나를 고정 길이 수치 벡터로 바꿉니다. 기본 55개에서 시작해 피처를 그룹 단위로 더하고 빼며 CV로 검증했습니다([docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)).
추출한 피처는 기본 55개(`features.py`), 추가 150개(`features_extra.py`), 추가 171개(`features_extra2.py`)로 모두 376개입니다.

| 그룹 | 개수 | 내용 | 참고 |
|---|---|---|---|
| `@count` | 4 | 전체·송신·수신 셀 수, 송신 비율 | |
| `@timing` | 18 | 지속 시간, 셀 간격 통계, 시각 분위 | |
| `@order` | 10 | 송신 셀의 위치 통계, 앞/뒤 30셀 송신 수 | k-FP |
| `@burst` | 11 | 같은 방향 연속 구간(버스트) 길이 통계 | |
| `@cumul` | 12 | 누적합 곡선의 분위값 | CUMUL |
| `@early` | 6 | 처음 20/50/…/1000셀 중 송신 수 | |
| `@bseq` | 24 | 앞쪽 버스트 길이 순서 | |
| `@cumulabs` | 13 | 고정 위치(100, 200, …셀)에서의 누적합 | |
| `@dir50` | 36 | 15~50번째 셀 방향 | |
| `@qconst` | 13 | `first10_out`, `bseq_4~6`, `dir_006~014` (원본 데이터의 mon에서는 준상수) | open-world만 |

- closed-world 후보 131개 = `@all -@const @early @bseq @cumulabs @dir50` (기본 55개에서 항상 0인 3개 제외)
- open-world 후보 134개 = `@all @early @bseq @dir50 @qconst` (앞 14셀을 버리고 계산)
  - 앞 14셀을 버린 피처에서는 같은 이름이 14셀 뒤를 가리킵니다. `@qconst`는 15\~28번째 셀 구간, `@dir50`은 원본 기준 29\~64번째 셀 방향입니다.
- TrafficSliver 202개 = `@timing` + split용 시간 피처(시간 구간별 송신·수신 분포 등)

### 피처 선택 근거

기본 52개에서 RF 87.9%였고, 기록 앞부분의 방향 패턴(`@early`, `@bseq`)을 더하자 **95.5%로 가장 크게 올랐습니다(+7.6%p).**
이후 누적합 위치와 50셀 방향을 더한 131개에서 5개 모델 모두 가장 높거나 같은 수준이 됐습니다.
100셀까지 늘린 181개는 트리 모델에서 차이가 없고 k-NN·LR에서는 떨어져서 채택하지 않았습니다.

<p align="center"><img src="figures/stages_featureset_model.png" width="720"></p>

그룹을 하나씩 섞었을 때(permutation) 정확도가 가장 많이 떨어지는 것은 앞쪽 버스트 순서와 처음 50셀 방향입니다.
**사이트 정보가 페이지 로딩 초반부에 몰려 있다는 뜻**이고, DF에서 시퀀스를 10,000으로 늘려도 오르지 않은 결과(4.1절)와도 맞습니다.

<p align="center"><img src="figures/importance_groups.png" width="640"></p>

---

## 4. 모델 및 하이퍼파라미터 선택 근거

모든 선택은 train 내부 5-fold CV로만 했습니다. 차이가 fold 간 표준편차보다 작으면 "같은 수준"으로 보고 더 단순한 쪽을 골랐습니다.

### 4.1 closed-world: 다양한 모델 7개를 stacking

#### 단일 모델 비교 (131개 피처, 모델별 random search 4~20회)

| 모델 | 팀 기본 설정 | 튜닝 후 | 최종 하이퍼파라미터 |
|---|---|---|---|
| LightGBM | 95.56% | **96.56%** | lr 0.03, 400 트리, num_leaves 63, colsample 0.5, subsample 0.9 |
| DF 1D-CNN (방향 + 시간 간격) | 94.81% (방향만) | **96.20%** | conv 4블록(32/64/128/256, kernel 8), Adamax lr 0.002, batch 128, 60 epoch |
| HistGB | 95.84% | 95.81% | 기본 설정 유지 (lr 0.05, 400회) |
| ExtraTrees | 95.28% | 95.28% | 기본 설정 유지 (300 트리, max_features 0.1) |
| RandomForest | 95.25% | 95.25% | 기본 설정 유지 (300 트리, max_features 0.1) |
| SVM (RBF) | 94.63% | 94.32% | 기본 설정 유지 (C=10, 그룹 가중치) |
| k-NN | 90.69% | **94.05%** | k=3, 맨해튼 거리, 거리 가중 (+3.36%p) |
| MLP | — | 93.31% | 은닉 512 한 층, alpha 0.001 |
| 로지스틱 회귀 | 89.06% | 89.06% | 기본 설정 유지 (C=1) |

<p align="center"><img src="figures/cw_models.png" width="680"></p>

- **트리 계열(RF·ET·HGB)은 기본 설정이 이미 최적 근처였습니다.** 튜닝 효과가 큰 것은 k-NN(거리·k)과 LightGBM이었습니다.
- 부스팅은 학습률에 민감했습니다. HGB를 lr 0.1로 돌리면 95클래스에서 발산했습니다(정확도 18~20%).
- **딥러닝은 시간을 넣는 방법이 중요했습니다.** DF 논문 그대로(방향만) 94.81%였고, 셀 간 시간 간격을 log로 두 번째 채널에 넣자 96.20%(+1.39%p)가 됐습니다. 시각을 방향에 곱하는 Tik-Tok 방식은 93.28%로 오히려 떨어졌습니다.
- k-NN·SVM·LR에는 signed log + 표준화를 하고, k-NN·SVM에는 그룹 크기에 따른 가중치(`1/√그룹크기`)를 줘서 큰 피처 그룹이 거리를 독차지하지 않게 했습니다.

#### 앙상블 선택

모든 모델의 OOF(out-of-fold) 확률을 저장해 두고 섞는 방법 4가지(단순 평균, 기하 평균, 가중 평균, stacking)를 비교했습니다.
가중치와 메타 모델은 fold마다 나머지 4 fold의 OOF로만 학습한 중첩 CV 점수입니다.

| 멤버 조합 | stacking CV |
|---|---|
| 최종: LightGBM, ET, RF, DF, DF-iat, k-NN, LR | **98.09%** ± 0.59 |
| 같은 조합에서 DF-iat 제외 (6개) | 97.78% |
| LightGBM 없이 (HGB, ET, RF, DF, k-NN, LR, MLP) | 97.69% |
| 트리 모델 위주 상위 12개 | 97.50% |

<p align="center"><img src="figures/cw_ensemble.png" width="640"></p>

- **개수보다 다양성이 중요했습니다.** 비슷한 트리 모델 12개(97.50%)보다 성격이 다른 7개(98.09%)가 높습니다. 비슷한 모델은 같은 기록을 틀리기 때문입니다.
- 단독 정확도가 낮은 LR(89%)도 "다른 6개가 모두 틀렸는데 혼자 맞힌 기록"이 17개라 앙상블에 남겼습니다. 가장 대체 불가능한 멤버는 DF-iat(38개)였습니다.
- 네 결합 방법의 차이(97.81~98.09%)는 fold 표준편차보다 작아 같은 수준이며, test 전에 stacking(메타 모델 = 로지스틱 회귀, C=1)으로 고정했습니다.

<p align="center"><img src="figures/cw_diversity.png" width="520"></p>

### 4.2 open-world: RandomForest, 96클래스, 불균형 처리 없이 임계값으로 판정

감시 대상 95개 사이트 + "감시 대상 아님" 1개 = 96클래스로 학습합니다.
감시 대상 점수(95개 사이트 확률 중 최댓값)가 임계값 `t` 이상이면 그 사이트로, 아니면 −1로 판정합니다.
`t`는 train OOF의 unmon 점수에서 목표 FPR(0.1% / 1% / 5%)을 만족하도록 미리 정합니다.

- **클래스 수는 101이 아니라 96입니다.** 조교 공지의 "101 클래스(100 + 1)"는 이 데이터와 맞지 않습니다. 감시 대상 사이트가 95개(`site` 고유값 95, 사이트당 200개)라 95 + 1 = 96클래스이고, 코드는 클래스 수를 하드코딩하지 않고 데이터에서 셉니다.
- **판정 규칙은 과제에 적힌 규칙과 다릅니다.** 과제의 규칙(전체 확률 최댓값 < t → −1, 규칙 A)은 t를 올릴수록 −1 판정만 늘어서, FPR을 argmax 지점(약 1%) 위로 올릴 수 없습니다. 그래서 FPR 5% 같은 판정점을 만들 수 없어 위의 규칙(규칙 B)을 썼습니다.
  - t ≥ 0.5에서는 두 규칙이 같습니다.
  - FPR 0.5\~1% 구간에서는 규칙 A가 1.2\~2.5%p 높고, FPR 0.1% 이하에서는 거의 같습니다. 두 규칙의 곡선은 [reports/openworld.md](reports/openworld.md) E3에 있습니다.
  - 6.2절의 argmax 행은 규칙 A의 끝점(임계값 없이 96클래스 중 최댓값)입니다.

#### 모델 비교 (134개 피처, 팀 기본 설정, CV, 사이트까지 맞힘)

| 모델 | ROC-AUC | TPR @FPR≤0.1% | TPR @FPR≤1% | 사이트 식별률¹ | 학습 s/fold |
|---|---|---|---|---|---|
| HistGB (l2=1) | **0.9966** | **0.799** | **0.902** | 0.972 | 67 |
| RandomForest | 0.9926 | 0.787 | 0.893 | **0.989** | **4** |
| ExtraTrees | 0.9918 | 0.742 | 0.867 | 0.989 | 2 |
| SVM (RBF) + Platt 확률 | 0.9926 | 0.705 | 0.866 | 0.992 | 127 |
| SVM (RBF) decision_function | 0.9701 | 0.215 | 0.703 | 0.986 | 17 |
| 로지스틱 회귀 | 0.9653 | 0.266 | 0.524 | 0.988 | 6 |

¹ 감시 대상 기록 중 감시 대상으로 잡힌 것(사이트를 맞혔든 틀렸든)에서 사이트까지 맞힌 비율 = TP / (TP + 다른 사이트로 판정). FPR 1% 판정점 기준입니다. unmon 오탐은 분모에 들어가지 않습니다.

- HistGB는 LightGBM 대신 썼습니다(open-world 실험 환경에 LightGBM이 설치되어 있지 않음). 기본값(`l2_regularization=0`)은 96클래스에서 발산해(ROC-AUC 0.656) `l2_regularization=1`만 바꿨습니다.
- k-NN(k=5)은 점수가 0, 0.2, …, 1.0 여섯 값뿐이라 FPR ≤ 1%를 만족하는 임계값이 "아무것도 판정하지 않음"밖에 없어 표에서 뺐습니다(ROC-AUC 0.9656).

이 표의 TPR은 모델 비교용으로 OOF 전체에 임계값 하나를 정해 잰 값입니다.
맨 위 표와 6.2절의 CV 값(RF 0.894)은 test와 같은 방식, 즉 fold마다 나머지 4 fold로 임계값을 정해 잰 값이라 0.1%p 다릅니다.

<p align="center"><img src="figures/ow_e7_models.png" width="760"></p>

- **RF를 선택했습니다.** HistGB와의 TPR 차이(fold 평균 +0.65%p)가 fold 표준편차(1.2~1.8%p)보다 작아 같은 수준이고, RF는 사이트를 잘못 맞히는 비율이 1.1%로 HistGB(2.8%)의 약 2.6분의 1이고 17배 빠릅니다.
- **multi(96클래스)가 binary(감시 대상 여부만)보다 낫습니다.** 같은 RF에서 TPR@FPR1%가 binary 0.771, multi 0.893입니다. 사이트별로 순수한 잎을 만들어야 해서 감시 대상 덩어리의 경계가 날카로워지기 때문입니다.
- SVM이 낮은 것은 점수 문제였습니다. 96클래스 decision_function은 일대일 분류기 4,560개의 투표 수라 상위 점수가 포화됩니다. Platt 확률로 바꾸면 0.703 → 0.866으로 오릅니다.
- **불균형 처리는 하지 않았습니다.** `class_weight='balanced'`나 unmon 언더샘플링은 같은 FPR에서 TPR이 4~14%p 낮았습니다. 불균형은 학습이 아니라 판정 임계값으로 다루는 편이 낫습니다.
- **하이퍼파라미터는 기본 설정을 유지했습니다**(n_estimators 200, max_depth None, min_samples_split 2). 54개 조합 격자 탐색의 개선이 +0.1%p로 유의 기준(1.2%p)에 못 미쳤습니다. 깊이를 10으로 제한하면 −25~−31%p, class_weight balanced는 −7.7%p였습니다.

<p align="center"><img src="figures/ow_e10_tuning.png" width="760"></p>

### 4.3 가산점 TrafficSliver: RandomForest + 시간 피처

- 기준선은 본 과제의 376개 피처에서 확인용 컬럼 `n_bursts_total`(버스트 개수 확인용, 실험에는 쓰지 않음)을 뺀 375개입니다.
- split 하나는 원래 트래픽의 일부 셀만 담아서 **방향·순서 피처가 거의 정보를 잃습니다**(375개 피처로 7.5%).
- 피처 중요도 분석에서 split에 남은 신호는 시간 피처뿐이었습니다. 그래서 시간 축을 구간으로 나눈 송신·수신 분포 등 시간 피처를 새로 만들어 202개로 세트를 확정했습니다(**7.5% → 16.1%**).
- RF가 2위 ET보다 1.41%p 높아(fold 표준편차의 5배) RF를 선택했습니다. 커널 SVM은 78,331행 × 95클래스에서 학습이 끝나지 않아 제외했습니다.

---

## 5. 실험 설정과 실험 환경

### 5.1 데이터 크기

| | 학습(train) | 평가(test) | 피처 수 | 클래스 수 |
|---|---|---|---|---|
| closed-world | 17,100 기록 | 1,900 | 131 (DF: 길이 5,000 시퀀스) | 95 |
| open-world | mon 17,100 + unmon 9,000 = 26,100 | mon 1,900 + unmon 1,000 = 2,900 | 134 | 96 |
| TrafficSliver (split) | 78,331 split | 8,707 split | 202 | 95 |

원본 전체 셀 수는 mon 7,959만 개, unmon 4,756만 개입니다.

### 5.2 평가 프로토콜

- CV: train 안에서 방문 번호 기준 5-fold입니다. 모든 모델·피처·하이퍼파라미터·앙상블 선택은 CV로만 했습니다.
- test는 과제마다 한 번만 봤습니다. 최종 구성을 문서에 먼저 적고(커밋으로 남김) 실행했고, 다시 실행되지 않도록 코드에 잠금을 걸었습니다(`results/cw_test_LOCK`, 결과 CSV의 `TEST-` 행).
- 스케일링 등 학습이 필요한 전처리는 sklearn Pipeline으로 fold 안에서만 fit합니다.
- open-world 임계값은 train OOF로 정하고 test에 그대로 적용합니다.
- test 정확도와 TPR에는 Wilson 95% 신뢰구간을 함께 보고합니다.

### 5.3 실험 환경 (사용 자원)

| 용도 | 환경 | 비고 |
|---|---|---|
| 전처리·피처 추출, closed-world 트리 모델, 재현 확인 | Windows 11, Intel Core i5-1235U (10코어 12스레드), RAM 16GB, GPU 없음 | sklearn `n_jobs=-1`로 전체 코어 사용 |
| open-world 실험 (E1~E10, test) | macOS, Apple M3 (8코어: 성능 4 + 효율 4), RAM 16GB, CPU만 사용 | 모델 비교 전체 약 25분, 격자 탐색 약 45분 |
| TrafficSliver 피처·RF | Windows PC, RAM 32GB, CPU | RF 200 트리가 약 9.1GB 사용 (95클래스 × 깊은 트리) |
| DF 1D-CNN | Google Colab, NVIDIA T4 GPU | epoch당 약 5초 (로컬 CPU는 epoch당 약 8분) |

| 소프트웨어 | 버전 (재현 확인 환경) |
|---|---|
| Python | 3.14 |
| numpy / pandas / scipy | 2.5 / 3.0 / 1.18 |
| scikit-learn | 1.9 |
| lightgbm | 4.7 |
| matplotlib | 3.11 |
| PyTorch | 2.x (Colab, DF만) |

본 과제(pkl)는 RAM 16GB에서 모두 돌아갑니다. TrafficSliver는 RF 학습에 10GB 가까이 쓰므로 32GB를 권장합니다.

### 5.4 대략적인 실행 시간

| 작업 | 시간 |
|---|---|
| 기본 피처 추출 (`features.py`) | 약 2~3분 |
| closed-world RF 5-fold CV (`experiment.py`) | 약 30초 |
| open-world RF 5-fold CV (`openworld.py`) | 약 1분 |
| open-world test 1회 (`ow_test.py`, M3) | 약 2분 |
| TrafficSliver zip → npz / 피처 추출 | 각 3~4분 / 각 약 6분 |
| TrafficSliver 최종 test (`final_test_sliver.py`, 시드 3개, 32GB PC) | 약 5분 |

---

## 6. 실험 결과 및 해석

### 6.1 closed-world

| 모델 | CV | test | test 중 inst 19 (95개) | test macro F1 |
|---|---|---|---|---|
| stack 7개 (최종) | 98.09% | **98.79%** [98.19, 99.19] (오류 23/1,900) | **93.68%** | 0.9879 |
| DF-iat (방향 + 시간 간격) | 96.20% | 97.58% | 89.47% | 0.9758 |
| LightGBM | 96.56% | 97.32% | 85.26% | 0.9732 |
| ExtraTrees | 95.28% | 96.47% | 86.32% | 0.9645 |
| RandomForest | 95.25% | 96.32% | 82.11% | 0.9633 |
| DF (방향만) | 94.81% | 95.95% | 89.47% | 0.9594 |
| k-NN | 94.05% | 95.42% | 81.05% | 0.9541 |
| 로지스틱 회귀 | 89.06% | 90.53% | 75.79% | 0.9050 |

<p align="center"><img src="figures/cw_test.png" width="680"></p>

#### 해석

- **CV 추정이 test에서 유지됩니다.** 최종 stack은 CV 98.09%, test 98.79%입니다. CV 98.09%는 test 구간 [98.19, 99.19]의 하한보다 0.1%p 낮아, test가 CV보다 약간 높게 나왔습니다(이유는 바로 아래 항목). test를 보며 고른 것이 없으므로 이 값이 실제 성능 추정입니다.
- 8개 모델 모두 test가 CV보다 0.7~1.5%p 높습니다. test용 모델은 train 전체로 학습해 사이트당 학습 기록이 CV보다 25% 많고, CV에는 inst 19가 몰린 fold 4가 섞여 있어 CV가 약간 보수적입니다.
- **앙상블 효과가 test에서도 큽니다.** 단일 최고(DF-iat)보다 +1.2%p, 어려운 inst 19에서는 +4.2%p입니다.
- **남은 오류는 느리거나 덜 로딩된 방문에 몰려 있습니다.** inst 19는 여전히 가장 어렵고(93.68%), 로딩 시간 상위 20% 구간 정확도가 95.8%로 가장 낮습니다. 가장 어려운 사이트도 93%라 특정 사이트 문제는 아닙니다.
- 단일 모델 중에서는 시간 정보를 쓰는 DF 두 모델이 inst 19에서 가장 강했습니다(89.5%). 느린 방문에서는 순서·시간 패턴이 요약 피처보다 덜 흔들리는 것으로 보입니다.

<p align="center"><img src="figures/cw_errors.png" width="720"></p>

### 6.2 open-world

#### test 1회 결과 (RF, 96클래스, 134개 피처, 임계값은 train OOF로 미리 정함)

| 판정 기준 | 임계값 t | TPR (사이트까지 맞힘) | 실제 FPR (오탐 / 1,000) | precision |
|---|---|---|---|---|
| FPR ≤ 0.1% | 0.385 | **82.1%** [80.3, 83.8] | 0.10% (1) | 99.7% |
| FPR ≤ 1% | 0.230 | **90.6%** [89.2, 91.9] | 0.80% (8) | 98.8% |
| FPR ≤ 5% | 0.140 | **94.0%** [92.8, 95.0] | 4.20% (42) | 96.0% |
| argmax (임계값 없음) | — | 91.5% [90.1, 92.7] | 0.60% (6) | 97.9% |

탐지 ROC-AUC 0.9935, PR-AUC 0.9966입니다.

- [ ]는 Wilson 95% 신뢰구간입니다. test 표본에서 오는 불확실성만 반영하고, 모델 학습의 무작위성은 포함하지 않습니다.
- **test unmon이 1,000개라 FPR 0.1% 판정점은 오탐 1개로 결정됩니다.** 실제 FPR의 신뢰구간이 [0.02%, 0.56%]로 넓으므로 이 판정점의 FPR은 대략적인 값으로 읽어야 합니다.

<p align="center"><img src="figures/ow_test.png" width="900"></p>

그림의 오른쪽 세 패널은 같은 test에서 함께 잰 보조·민감도 결과입니다(FPR ≤ 1% 판정점).

| 구성 | test TPR [95% CI] | CV TPR |
|---|---|---|
| multi · 후보 134개 (주 결과) | 90.6% [89.2, 91.9] | 89.4% |
| multi · 121개 (`@qconst` 제외, 민감도) | 89.1% [87.6, 90.4] | 87.4% |
| binary · 후보 134개 (감시 대상 여부만, 보조) | 78.4% [76.5, 80.2] | 76.8% |
| binary · 121개 | 74.9% [72.9, 76.8] | 73.6% |

binary는 사이트를 맞히지 않아도 되는 더 쉬운 기준인데도 multi보다 낮습니다.
`@qconst`(15~28번째 셀 구간)는 사이트 정보가 많아(η² 0.40) 주 결과에 유지했습니다. mon/unmon 수집 차이가 일부 섞였을 가능성은 배제할 수 없지만, 이 구간을 빼도 multi는 1.6%p만 낮아 주 결과의 대부분은 이 구간 없이도 나옵니다(팀 공통 결론, [docs/OPENWORLD.md](docs/OPENWORLD.md) 2.3).

#### 해석

- **CV 추정(89.4%)이 test(90.6%)에서 유지되고, 임계값도 처음 보는 unmon 사이트에 그대로 통합니다.** train OOF로 정한 임계값의 test FPR이 0.10% / 0.80% / 4.20%로 모두 목표 이하입니다.
- **현실 비율에서는 precision이 크게 낮아집니다.** 실험 데이터는 감시 대상이 더 많지만(1.9 : 1) 실제로는 그 반대입니다. mon : unmon = 1 : 100으로 환산하면 precision은 FPR 0.1%에서 0.89, 1%에서 0.53입니다. 실전에서는 FPR 0.1% 같은 엄격한 기준이 필요합니다.
- **누수를 그대로 두면 점수가 부풀려집니다.** 앞 14셀을 버리지 않으면 이진 판별 ROC-AUC가 1.0000이 되고, FPR 0.1%의 TPR이 16~22%p 높게 나옵니다.
- **처음 보는 하위 페이지로의 일반화는 약합니다.** 위 결과는 같은 URL의 다른 방문을 맞히는 설정입니다. URL 단위로 나눠 처음 보는 하위 페이지를 맞히게 하면 CV TPR@FPR1%가 0.640으로 약 25%p 떨어집니다. 모델이 사이트보다 페이지 단위 지문을 배운다는 뜻입니다.
- **셀 하나하나의 방향을 쓰는 피처**(`@dir50`과 `@qconst`, 앞 14셀을 버린 피처에서 원본 15~64번째 셀 구간)를 모두 빼도(85개) CV TPR은 0.889에서 0.873으로 1.6%p만 낮습니다(7.2절의 `openworld.py` 기준). 공지가 지목한 것이 "특정 번째 패킷의 방향"이므로 이 둘을 뺐고, 버스트 순서 피처(`@bseq`, j번째 버스트의 길이)는 패킷 하나의 방향이 아니라 구간 집계라서 남겼습니다. 결과가 특정 위치의 셀 방향에 기대지 않습니다.

### 6.3 가산점: TrafficSliver

| 조건 | 피처 | 정확도 |
|---|---|---|
| 방어 없음 (join → join) | CV는 기존 375개, test는 559개 | 89.3% (CV) / **90.6%** (test) |
| 방어 있음 (split → split) | 기존 375개 | 7.5% |
| 방어 있음 | `@timing` 18개 | 10.4% |
| 방어 있음 | 시간 피처 202개 (최종) | 16.1% (CV) / **17.0%** (test) |
| 무작위 추측 | — | 1.05% |

방어 없음의 test 90.6%는 join 쪽도 최선을 쓰게 한 값이라 피처가 559개(기존 375개 + 새로 만든 시간 피처)입니다.
같은 202개로 양쪽을 고정하면 join은 76.8%이고, 이것이 **방어 자체의 효과**(76.8% → 17.0%)입니다.
위 표의 90.6% → 17.0%는 양쪽이 각자 최선을 쓴 **실제 격차**입니다([EXTRA_CREDIT.md](docs/EXTRA_CREDIT.md) 4.10).

<p align="center"><img src="figures/ow_e6_sliver.png" width="820"></p>

그림은 위 표와 다른 실험입니다. open-world 재검증(E6)의 TPR(사이트까지 맞힘)–FPR 곡선이고, 검증 fold 0 하나에서 피처 202개를 세 조건에 똑같이 썼습니다.
그래서 표의 수치(closed-world 정확도, join은 기존 375개 피처)와 숫자가 다릅니다.

#### 해석

- **정확도가 90.6%(join) → 17.0%(split)로 떨어집니다.** 방어 없을 때의 약 19%만 남으므로 TrafficSliver는 강력한 방어입니다.
- 그래도 무작위(1.05%)의 16배입니다. split 하나에 남은 시간 정보가 유일한 단서였고, **시간 피처를 설계해 처음 기준(7.5%)의 2배 이상으로 올렸습니다.**
- **open-world에서는 탐지보다 식별이 훨씬 크게 막힙니다.** FPR 1%의 TPR이 탐지는 64.7% → 32.0%, 사이트 식별은 62.6% → 3.6%로 떨어집니다(`openworld_sliver.py`, join만 앞 14셀을 버린 값).
  - split 일부(약 4%)에도 앞 14셀 흔적이 남아 있어서, E6에서는 join과 split 모두 앞 14셀을 버리고 다시 쟀습니다. FPR 1%의 사이트 식별 TPR이 62.5% → 3.8%로 결론이 같습니다(위 그림 왼쪽, [reports/openworld.md](reports/openworld.md) E6).
- split 길이별로 보면 10셀 미만은 거의 못 맞히고(1.8%), 25\~50셀(24.9%)과 1,600셀 이상(23.1%)이 가장 잘 맞으며, 200\~400셀이 가장 어렵습니다(12.7%) (`logs/final_test_sliver_v2.log`).

### 6.4 한계

- open-world 실험 데이터의 mon/unmon 비율(1.9 : 1)이 현실과 반대라 precision은 환산값을 함께 봐야 합니다.
- 감시 대상 95개 사이트와 일반 웹 사이트는 사이트 성질 자체가 달라서, 사이트 식별 정보가 없는 요약 피처 22개만으로도 ROC-AUC 0.90이 나옵니다. 0.99대 AUC 중 일부는 이 차이의 몫입니다.
- test의 감시 대상 기록은 train과 같은 URL의 다른 방문입니다. 처음 보는 하위 페이지에서는 성능이 크게 낮습니다(6.2절).
- 수집 코드가 없어 inst 19 이상과 길이 10,000 잘림의 원인은 확정할 수 없습니다.

---

## 7. 코드 실행 방법

모든 명령은 저장소 최상위 폴더(`ML/`)에서 실행합니다. Windows·macOS·Linux 모두 같습니다.

### 7.1 설치

```bash
git clone https://github.com/kiak-team/ML.git
cd ML
python -m venv .venv
# Windows: .venv\Scripts\activate   /   macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt
```

DF 1D-CNN까지 돌리려면 PyTorch가 추가로 필요합니다(`pip install torch`, GPU 권장, Colab 사용).

> 실행 옵션 `-I -W ignore -X utf8`: `-I`는 현재 폴더의 다른 파일이 import되지 않게 하고, `-X utf8`은 Windows에서 한글 출력이 깨지지 않게 합니다.
> `-W ignore`는 sklearn 병렬 처리 경고가 로그를 수십 MB로 불리는 것을 막습니다. 로그로 보낼 때는 stdout만 보냅니다(`> log`, `2>&1` 쓰지 않음).

### 7.2 빠른 확인 (원본 데이터 없이, 약 2분)

추출된 피처 CSV(`features/`)와 분할 파일(`splits/`)이 저장소에 포함돼 있어서 pkl 없이 바로 돌릴 수 있습니다.

```bash
# 단위 테스트 (open-world 지표·임계값 계산, 24개)
python -I -m unittest discover -s tests

# closed-world: RF, 후보 131개, train 5-fold CV  → 0.9519 ± 0.0146
python -I -W ignore -X utf8 code/experiment.py @all -@const @early @bseq @cumulabs @dir50 -m rf

# open-world: RF, 96클래스, 후보 134개(앞 14셀 버림), CV  → ROC-AUC 0.9926, FPR≤1% TPR_site 0.8895
python -I -W ignore -X utf8 code/openworld.py @all @early @bseq @dir50 @qconst --skip 14 --mode multi
```

두 명령은 팀이 피처를 고를 때 쓴 빠른 CV 도구라서, 본문 표와 설정이 조금 달라 숫자도 약간 다릅니다.

| 명령 | 이 명령의 설정 | 본문 표의 설정 | 값 |
|---|---|---|---|
| `experiment.py -m rf` | RF 200 트리, max_features `sqrt`, 시드 0 | 4.1절: RF 300 트리, max_features 0.1 | 95.19% vs 95.25% |
| `openworld.py --mode multi` | RF 시드 0, OOF 전체에 임계값 하나 | 맨 위 표·6.2절: RF 시드 42, fold별 임계값 | 0.8895 vs 0.894 |

본문 표의 값을 그대로 재현하려면 7.4절의 `cw_tuning.py base -m rf`(RF 95.25%)와 7.5절의 `ow_models.py e7`을 씁니다. 후자는 `results/openworld_results.csv`의 `E7-multi-rf-fpr1` 행에 TPR 0.8938을 남깁니다.

`experiment.py`의 다른 모델은 `-m et | svm | knn | lr`, k-NN·SVM 그룹 가중치는 `--gw`, 피처 그룹 목록은 `--list`로 봅니다.

### 7.3 원본 데이터 준비 (피처를 처음부터 만들 때)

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

### 7.4 closed-world 전체 재현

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

### 7.5 open-world 전체 재현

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

`ow_test.py`는 `results/openworld_results.csv`에 `TEST-` 행이 이미 있으면 실행을 거부합니다. 각 실험의 설정과 실행 시간은 [reports/openworld.md](reports/openworld.md)에 있습니다.

### 7.6 가산점: TrafficSliver

TrafficSliver zip은 저장소 밖(예: `~/Downloads`)에 둡니다. 피처 CSV는 각 약 220MB라 저장소에 넣지 않았습니다. RAM 32GB를 권장합니다.

```bash
python -I -X utf8 code/load_data.py <폴더>/mon.zip   <폴더>/sliver_mon.npz            # zip → npz (각 3~4분)
python -I -X utf8 code/load_data.py <폴더>/unmon.zip <폴더>/sliver_unmon.npz
python -I -W ignore -X utf8 code/features_sliver.py <폴더>/sliver_mon.npz   features/sliver_mon_v2.csv
python -I -W ignore -X utf8 code/features_sliver.py <폴더>/sliver_unmon.npz features/sliver_unmon_v2.csv
python -I -W ignore -X utf8 code/final_test_sliver.py v2      > logs/final_test_sliver_v2.log   # closed-world 최종 test
python -I -W ignore -X utf8 code/openworld_sliver.py v2       > logs/openworld_sliver_v2.log    # open-world
```

### 7.7 그래프 다시 그리기

| 명령 | 그림 |
|---|---|
| `code/plots.py data stages importance` | 데이터 분포, 피처셋·중요도 그래프 (`data_*.png`, `stages_*.png`, `importance_groups.png`) |
| `code/cw_plots.py` | closed-world 모델·앙상블·fold·다양성·test (`cw_*.png`) |
| `code/cw_error.py` | closed-world 오류 분석 (`cw_errors.png`) |
| `code/ow_run.py e2plot` | open-world 불균형 처리 비교 (`ow_e2_*.png`). E3~E5 그림은 각 실험을 돌릴 때 함께 그려집니다 |
| `code/ow_models.py e7plot` / `e8plot` / `e9plot` / `e10plot` | open-world 모델 비교·피처 그룹·피처 선택·튜닝 (`ow_e7_*.png` ~ `ow_e10_*.png`) |
| `code/ow_test.py --plot` | open-world test (`ow_test.png`) |

---

## 8. 폴더 구조

```
ML/
├── code/          실행 코드 (아래 표)
├── features/      추출된 피처 CSV (closed-world·open-world용은 저장소에 포함)
├── splits/        train/test/fold 분할 파일 (행 단위 고정)
├── results/       실험 결과 CSV, 최적 하이퍼파라미터, test 예측
│   └── confusion/ open-world 혼동행렬 (실험별 하위 폴더 E1~E10, TEST, DRY)
├── figures/       그래프
├── logs/          모든 실험의 실행 로그 (숫자의 원본)
├── reports/       open-world 실험 리포트
├── docs/          데이터·피처·실험·closed-world·가산점 상세 문서
├── tests/         단위 테스트
└── requirements.txt
```

`code/` 안의 파일은 서로 import하므로 한 폴더에 둡니다. 역할별로 나누면 아래와 같습니다. **굵게** 표시한 것이 최종 결과를 내는 코드이고, 나머지는 그 결정에 이르기까지의 점검·비교 실험입니다(근거 로그는 `logs/`에 같은 이름으로 있습니다).

**공통 (데이터·피처·실험 도구)**

| 파일 | 역할 |
|---|---|
| **`load_data.py`** | 공용 데이터 로더. pkl·zip 읽기, 방향·시각 변환, test 분할 규칙(`mon_is_test`) |
| **`features.py`**, **`features_extra.py`**, **`features_extra2.py`** | 피처 추출: 기본 55개, 추가 150개, 추가 171개 |
| **`features_ow.py`** | open-world용 피처 (앞 K셀을 버리고 다시 계산) |
| **`experiment.py`** | 피처 그룹 선택 + 모델 CV 실험 도구, 공통 전처리(`build`) |
| **`sequences.py`** | DF 입력용 고정 길이 방향·시각 시퀀스 |
| `plots.py` | 데이터 분포·피처 단계·중요도 그래프 |
| `look_at_data.ipynb` | pkl 데이터 구조를 처음 보는 사람용 노트북 |
| `check_data.py`, `explore.py` | 데이터 품질 점검, 기본 통계 |
| `check_features.py`, `feature_importance.py`, `feature_importance_cv.py` | 피처 점검·중요도 (train 안에서만 다시 계산한 버전 포함) |
| `run_stages.py`, `run_model_stages.py`, `run_scaling_stages.py` | 피처 단계별·모델별·전처리별 비교 배치 |
| `check_test_split.py` | test 분할 방식 비교 (inst 19 문제) |
| `eval_nearest_centroid.py` | nearest-centroid 재평가 (η² 피처 선택 누수 수정) |

**closed-world**

| 파일 | 역할 |
|---|---|
| **`cw_tuning.py`** | 모델 튜닝·비교·stacking 앙상블·test 1회 |
| **`cw_df.py`** | DF 1D-CNN (PyTorch) |
| `cw_error.py`, `cw_plots.py` | 오류 분석, 그래프 |
| `closed_world_experiments.ipynb`, `rerun_cw_experiments.py` | 초기 실험 노트북과 그 수정 재실험 |

**open-world**

| 파일 | 역할 |
|---|---|
| **`ow_run.py`**, **`ow_models.py`** | 실험 E1~E10 |
| **`ow_metrics.py`** | 지표(TPR, FPR, precision, 임계값) — `tests/`에 단위 테스트 |
| **`ow_splits.py`** | `splits/*.csv` 생성 |
| **`ow_test.py`** | test 1회 |
| `openworld.py` | open-world CV 도구 |
| `run_ow_stages.py`, `run_ow_model_stages.py` | 피처 단계·모델 비교 배치 |
| `ow_leak_check.py`, `check_openworld_gap.py` | 앞 14셀 누수 검증, 점수 출처 분해 |
| `feature_importance_ow.py` | 피처 그룹 permutation 중요도 |

**가산점: TrafficSliver**

| 파일 | 역할 |
|---|---|
| **`features_sliver.py`**, `features_sliver2.py`, `features_sliver3.py` | npz → 피처 CSV (기본 + 시간 피처 1·2·3차) |
| **`features_time.py`**, `features_time2.py`, `features_time3.py` | 시간 피처 정의 |
| **`final_test_sliver.py`** | closed-world test 1회 |
| **`openworld_sliver.py`**, `ow_sliver.py` | open-world 본 실험, E6 |
| `sequences_sliver.py` | split 하나를 NN 입력 시퀀스로 |
| `screen_sliver.py`, `sliver_stage2.py`, `verify_sliver_sets*.py` (1~4) | 피처 세트 후보 비교·group 5-fold 검증 |
| `feature_importance_sliver.py`, `short_splits.py`, `models_sliver.py`, `class_curve_sliver.py` | 피처 중요도, 짧은 split 처리, 모델 비교, 사이트 수별 정확도 |
| `features_sliver_join_skip.py`, `join_leak_check.py` | join 쪽 수집 차이 확인 |

---

## 9. 상세 문서

| 문서 | 내용 |
|---|---|
| [docs/SCORES.md](docs/SCORES.md) | 점수 정리: CV와 test의 의미, 최종 점수 표 |
| [docs/DATA.md](docs/DATA.md) | 데이터 구조, 기본 통계, 품질 점검 |
| [docs/PREPROCESSING.md](docs/PREPROCESSING.md) | 전처리 작업 정리: 데이터 읽기, 점검, 피처 추출 |
| [docs/FEATURES.md](docs/FEATURES.md) | 기본 피처 55개 설명 |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | 피처 선택 실험 기록 (단계별 가설·결과·결정) |
| [docs/FEATURE_IMPORTANCE.md](docs/FEATURE_IMPORTANCE.md) | 피처 그룹 permutation 중요도: open-world(134개, `@qconst` 제외 121개), closed-world(131개, 옛 분할), 두 시나리오 비교 |
| [docs/TEST_SPLIT.md](docs/TEST_SPLIT.md) | test 분할을 바꾼 이유 (inst 19) |
| [docs/CLOSEDWORLD.md](docs/CLOSEDWORLD.md) | closed-world 모델·튜닝·DF·앙상블·오류 분석·test |
| [reports/openworld.md](reports/openworld.md) | open-world 누수 처리, 실험 E1~E10, test |
| [docs/OPENWORLD.md](docs/OPENWORLD.md) | open-world 피처 단계(앞 14셀 발견 과정) |
| [docs/EXTRA_CREDIT.md](docs/EXTRA_CREDIT.md) | 가산점 TrafficSliver 전처리·피처·결과 |
| [docs/EXTRA_JOIN.md](docs/EXTRA_JOIN.md) | 가산점 zip의 `_join.cell` 파일을 어떻게 쓸지 (데이터 구성 정리) |
| [docs/WORK_SUMMARY.md](docs/WORK_SUMMARY.md) | 전처리 담당 작업 전체 정리 |
