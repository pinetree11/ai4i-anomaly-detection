# AI4I 2020 Predictive Maintenance Anomaly Detection

AI4I 2020 Predictive Maintenance Dataset을 사용해 다양한 이상탐지 기법을 비교하는 팀 프로젝트입니다.

## Project Goal

- AI4I 데이터셋의 센서/공정 feature를 분석합니다.
- 고전 이상탐지, 딥러닝 기반 이상탐지, 최신 딥러닝 기반 이상탐지를 비교합니다.
- 모델별 anomaly score를 같은 평가 지표로 비교합니다.

## Recommended Model Set

| Level | Model | Role |
| --- | --- | --- |
| Classical | Isolation Forest | 기본 비지도 baseline |
| Deep Learning | MLP AutoEncoder | row 단위 tabular reconstruction baseline |
| Recent Deep Learning | TranAD or DRL | Transformer/window 기반 또는 최신 tabular AD |

## Repository Structure

```text
data/
  raw/                 # 원본 데이터 위치, Git에는 CSV를 올리지 않음
  processed/           # 전처리된 데이터 저장 위치

notebooks/
  00_eda.ipynb
  01_preprocessing.ipynb
  classical/
  deep_learning/
  time_series/

src/
  data/                # 데이터 로딩
  features/            # feature engineering
  metrics/             # 평가 지표
  models/              # 모델별 공통 코드

results/
  figures/
  metrics/

docs/                  # 팀 운영 문서, Colab 링크 정리
```

## Dataset

원본 파일은 아래 위치에 둡니다.

```text
data/raw/ai4i2020.csv
```

로컬에 이미 받은 파일이 있다면 다음 파일을 복사해서 사용합니다.

```text
C:\Users\user\Downloads\ai4i2020.csv
```

GitHub에는 일반적으로 원본 CSV를 올리지 않고, `data/raw/.gitkeep`만 유지합니다.

## Feature Engineering

공통 feature는 `src/features/build_features.py`에서 관리합니다.

- `temp_gap = Process temperature - Air temperature`
- `power_W = Torque * Rotational speed * 2*pi / 60`
- `wear_torque = Tool wear * Torque`
- `Type` one-hot encoding

## Evaluation

불균형 데이터이므로 ROC-AUC보다 아래 지표를 우선합니다.

- PR-AUC
- Recall@top-k
- F1-score
- Failure type별 recall: TWF, HDF, PWF, OSF, RNF

## Team Workflow

1. 공통 전처리 코드는 `src/`에 작성합니다.
2. 모델 실험은 `notebooks/` 아래에 기법별로 작성합니다.
3. 결과 지표는 `results/metrics/`에 저장합니다.
4. 그래프는 `results/figures/`에 저장합니다.
5. Colab 링크와 담당자는 `docs/colab_links.md`에 정리합니다.

## GitHub Setup

처음 GitHub에 올리는 방법은 `docs/github_setup.md`를 참고합니다.
