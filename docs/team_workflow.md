# Team Workflow

## 작업 방식

1. 각 팀원은 담당 notebook에서 실험합니다.
2. 공통 로직은 `src/`에 모읍니다.
3. 같은 feature set과 같은 metric으로 모델을 비교합니다.
4. 결과 그래프와 표는 `results/`에 저장합니다.

## Commit Message 예시

```text
docs: add project overview
data: add preprocessing pipeline
model: implement isolation forest baseline
model: add autoencoder experiment
eval: add PR-AUC and recall@k metrics
```

## Branch 이름 예시

```text
feature/preprocessing
feature/isolation-forest
feature/autoencoder
feature/tranad
docs/final-report
```

