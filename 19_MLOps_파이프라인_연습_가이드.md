# MLOps(엠엘옵스, ML Operations) 파이프라인 연습 가이드

> **참고 모델**: Llama 3.1-8B-Instruct (LoRA Rank 8 / Alpha 16)
> **연습 환경**: 로컬 PC (GPU 불필요), Python 3.10+ , MLflow (로컬 모드)

---

## 1. 목표

MLOps / LLMOps 파이프라인의 핵심 구성 요소를
로컬 환경에서 시뮬레이션하여 체험한다. 실제 GPU(지피유, Graphics Processing Unit) 학습 없이 **메트릭 시뮬레이션**으로
파이프라인 전체 흐름을 익힌다.

### 요구사항 체크리스트

| # | 요구사항 | 연습 대상 |
|---|---------|----------|
| 1 | ML/LLM 모델 MLOps 기반 구축 | ✅ MLflow 실험 추적 + 모델 레지스트리 |
| 2 | 효과성 검증 기능 | ✅ F1/Accuracy 메트릭 추적 + A/B 테스트 |
| 3 | 데이터 수집 → 전처리 → 모델 훈련 → 고도화 | ✅ 데이터 파이프라인 시뮬레이션 |
| 4 | 모델 경량화 및 최적화 (LoRA, PEFT, Quantization) | ✅ LoRA 하이퍼파라미터 비교 실험 |
| 5 | Fine-Tuning MLOps 기반, GPU 서버 활용, 버전 관리 | ✅ 모델 레지스트리 + 버전 관리 |
| 6 | 실시간 학습 적용 모델 배포 파이프라인 | ✅ CI/CD(CI/CD, 지속적 통합/배포) + 블루-그린/카나리 시뮬레이션 |
| 7 | 모델 엔진 버전 관리 및 AI 모델 튜닝 이력 관리 | ✅ 프롬프트+LoRA(로라, Low-Rank Adaptation)+데이터 버전 조합 관리 |
| 8 | LLMOps: 모델 모니터링 및 재학습 | ✅ 성능 드리프트 감지 + 자동 재학습 트리거 |

---

## 2. 환경 설정

### 2-1. 필수 패키지 설치

```bash
# ──────────────────────────────────────
# Step 0: 프로젝트 폴더 및 가상환경 생성
# ──────────────────────────────────────
mkdir -p ~/projects/mlops_practice
cd ~/projects/mlops_practice

python -m venv venv
source venv/bin/activate

# ✅ 기대 출력: 프롬프트 앞에 (venv) 표시
# (venv) ~/projects/mlops_practice$
```

> **Windows(PowerShell) 사용자**: `.\venv\Scripts\Activate.ps1`로 가상환경을 활성화하세요.

```bash
pip install mlflow numpy pandas scikit-learn matplotlib scipy
```

> **기대 출력**:
> ```
> Successfully installed mlflow-2.x.x numpy-1.x.x pandas-2.x.x scikit-learn-1.x.x matplotlib-3.x.x
> ```
> 이미 설치된 경우 `Requirement already satisfied: ...` 메시지가 표시됩니다.

### 2-2. MLflow 로컬 모드 확인

```python
"""MLflow 로컬 모드 설치 확인"""
import mlflow
print(f"MLflow 버전: {mlflow.__version__}")

# 로컬 파일 기반 (서버 불필요)
mlflow.set_tracking_uri("mlruns")
print(f"Tracking URI: {mlflow.get_tracking_uri()}")
```

> **기대 출력**:
> ```
> MLflow 버전: 2.18.0
> Tracking URI: mlruns
> ```
> 버전 번호는 설치 시점에 따라 다를 수 있습니다. 오류 없이 두 줄이 출력되면 정상입니다.

### 2-3. 프로젝트 디렉토리 구조

```
mlops_practice/
├── experiments/          # 실험 추적 스크립트
│   ├── tracking.py
│   └── compare.py
├── registry/             # 모델 레지스트리
│   └── model_registry.py
├── pipeline/             # 데이터/배포 파이프라인
│   ├── data_pipeline.py
│   ├── deploy_pipeline.py
│   └── orchestrator.py
├── monitoring/           # 모니터링
│   ├── drift_detector.py
│   └── ab_test.py
├── versioning/           # 모델 엔진 버전 관리
│   └── engine_version.py
└── mlruns/               # MLflow 로컬 저장소 (자동 생성)
```

```python
"""프로젝트 디렉토리 생성"""
import os

BASE_DIR = "."  # 현재 디렉토리(mlops_practice) 기준
dirs = [
    "experiments", "registry", "pipeline",
    "monitoring", "versioning"
]
for d in dirs:
    os.makedirs(os.path.join(BASE_DIR, d), exist_ok=True)
print("디렉토리 생성 완료")
```

> **기대 출력**:
> ```
> 디렉토리 생성 완료
> ```
> `mlops_practice/` 아래에 `experiments/`, `registry/`, `pipeline/`, `monitoring/`, `versioning/` 폴더가 생성됩니다.

---

## 3. 실험 추적 (Experiment Tracking)

### 3-1. 기본 실험 기록

MLflow로 LoRA 파인튜닝 실험의 하이퍼파라미터와 메트릭을 기록한다.
실제 학습 대신 시뮬레이션 메트릭을 사용한다.

> 📁 **파일 위치**: `experiments/tracking.py`
>
> **이 파일의 역할**: 실험 추적 클래스로, 각 실험의 파라미터·메트릭·아티팩트를 JSON으로 기록하고 실험 간 비교를 제공합니다.

```python
"""기본 실험 추적 — LoRA 하이퍼파라미터 + F1 기록"""
import mlflow
import random
import time

# 로컬 모드 설정
mlflow.set_tracking_uri("mlruns")
mlflow.set_experiment("llama-lora-finetuning")

# 도메인 카테고리 목록
CATEGORIES = ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"]

def simulate_training(category, lora_rank, lora_alpha, learning_rate, epochs):
    """시뮬레이션: 학습 메트릭 생성 (실제 GPU 학습 없음)"""
    base_f1 = {
        "카테고리A": 0.88, "카테고리B": 0.85, "카테고리C": 0.82, "카테고리D": 0.86, "카테고리E": 0.84
    }
    # rank/alpha 비율과 lr에 따른 F1 변동 시뮬레이션
    ratio_bonus = min(lora_alpha / lora_rank, 4) * 0.01
    lr_penalty = max(0, (learning_rate - 2e-4)) * 100
    epoch_bonus = min(epochs, 5) * 0.005
    noise = random.uniform(-0.02, 0.02)

    f1 = base_f1[category] + ratio_bonus + epoch_bonus - lr_penalty + noise
    f1 = min(max(f1, 0.5), 0.98)  # 0.5~0.98 범위

    train_loss = random.uniform(0.3, 0.8)
    eval_loss = train_loss + random.uniform(0.05, 0.15)
    return round(f1, 4), round(train_loss, 4), round(eval_loss, 4)


def run_experiment(category, lora_rank, lora_alpha, learning_rate, epochs=3):
    """하나의 실험을 MLflow에 기록"""
    with mlflow.start_run(run_name=f"{category}_r{lora_rank}_a{lora_alpha}"):
        # 하이퍼파라미터 기록
        mlflow.log_param("model", "Llama-3.1-8B-Instruct")
        mlflow.log_param("category", category)
        mlflow.log_param("lora_rank", lora_rank)
        mlflow.log_param("lora_alpha", lora_alpha)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", 1)
        mlflow.log_param("gpu", "RTX 4090")
        mlflow.log_param("method", "LoRA")

        # 시뮬레이션 메트릭
        f1, train_loss, eval_loss = simulate_training(
            category, lora_rank, lora_alpha, learning_rate, epochs
        )

        # 메트릭 기록
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("train_loss", train_loss)
        mlflow.log_metric("eval_loss", eval_loss)
        mlflow.log_metric("trainable_params_pct",
                          round(lora_rank * 2 / 1000 * 100, 2))

        # 태그
        mlflow.set_tag("project", "AI-Service")
        mlflow.set_tag("phase", "experiment")

        print(f"[{category}] rank={lora_rank}, alpha={lora_alpha}, "
              f"lr={learning_rate} → F1={f1}")
        return f1


# 실험 실행
print("=" * 60)
print("LoRA 파인튜닝 실험 추적 시작")
print("=" * 60)

for category in CATEGORIES:
    run_experiment(category, lora_rank=8, lora_alpha=16,
                   learning_rate=2e-4, epochs=3)

print("\n실험 기록 완료. MLflow UI에서 확인:")
print("  mlflow ui --port 5000")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python experiments/tracking.py
```

> **기대 출력**:
> ```
> ============================================================
> LoRA 파인튜닝 실험 추적 시작
> ============================================================
> [카테고리A] rank=8, alpha=16, lr=0.0002 → F1=0.9124
> [카테고리B] rank=8, alpha=16, lr=0.0002 → F1=0.8753
> [카테고리C] rank=8, alpha=16, lr=0.0002 → F1=0.8541
> [카테고리D] rank=8, alpha=16, lr=0.0002 → F1=0.8892
> [카테고리E] rank=8, alpha=16, lr=0.0002 → F1=0.8687
>
> 실험 기록 완료. MLflow UI에서 확인:
>   mlflow ui --port 5000
> ```
> F1 값은 시뮬레이션이므로 실행할 때마다 달라집니다. 5개 카테고리 모두 출력되면 정상입니다.

### 3-2. LoRA 하이퍼파라미터 비교 실험

> 📁 **파일 위치**: `experiments/compare.py`
>
> **이 파일의 역할**: 실험 추적 클래스로, 각 실험의 파라미터·메트릭·아티팩트를 JSON으로 기록하고 실험 간 비교를 제공합니다.

```python
"""LoRA 하이퍼파라미터 그리드 비교 실험"""
import mlflow
import random
import itertools

mlflow.set_tracking_uri("mlruns")
mlflow.set_experiment("lora-hyperparam-search")

# 비교할 하이퍼파라미터 조합
RANK_OPTIONS = [4, 8, 16, 32]
ALPHA_OPTIONS = [8, 16, 32, 64]
LR_OPTIONS = [1e-4, 2e-4, 5e-4]

def simulate_f1(rank, alpha, lr):
    """rank/alpha/lr 조합에 따른 F1 시뮬레이션"""
    base = 0.85
    # 최적값(r=8, a=16, lr=2e-4) 근처에서 높은 점수
    rank_score = -abs(rank - 8) * 0.003
    alpha_score = -abs(alpha - 16) * 0.002
    lr_score = -abs(lr - 2e-4) * 500
    noise = random.uniform(-0.015, 0.015)
    qwk = base + rank_score + alpha_score + lr_score + noise
    return round(min(max(qwk, 0.5), 0.98), 4)


results = []

for rank, alpha, lr in itertools.product(RANK_OPTIONS, ALPHA_OPTIONS, LR_OPTIONS):
    with mlflow.start_run(run_name=f"r{rank}_a{alpha}_lr{lr}"):
        mlflow.log_param("lora_rank", rank)
        mlflow.log_param("lora_alpha", alpha)
        mlflow.log_param("learning_rate", lr)
        mlflow.log_param("category", "카테고리A")

        f1 = simulate_f1(rank, alpha, lr)
        mlflow.log_metric("f1_score", f1)

        # 학습 가능 파라미터 비율 (rank에 비례)
        trainable_pct = round(rank * 2 * 4096 / (32 * 1e9) * 100, 4)
        mlflow.log_metric("trainable_params_pct", trainable_pct)

        results.append({
            "rank": rank, "alpha": alpha, "lr": lr, "f1": f1
        })

# 상위 5개 조합 출력
results.sort(key=lambda x: x["f1"], reverse=True)
print("\n=== F1 상위 5개 조합 ===")
print(f"{'Rank':<6} {'Alpha':<7} {'LR':<10} {'F1':<8}")
print("-" * 35)
for r in results[:5]:
    print(f"{r['rank']:<6} {r['alpha']:<7} {r['lr']:<10.0e} {r['f1']:<8}")

print(f"\n총 {len(results)}개 실험 완료")
print("최적값 참고: rank=8, alpha=16, lr=2e-4 → F1 0.92")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python experiments/compare.py
```

> **기대 출력**:
> ```
> === F1 상위 5개 조합 ===
> Rank   Alpha   LR         F1
> -----------------------------------
> 8      16      2e-04      0.8612
> 8      16      1e-04      0.8534
> 8      32      2e-04      0.8487
> 4      16      2e-04      0.8423
> 16     16      2e-04      0.8401
>
> 총 48개 실험 완료
> 최적값 참고: rank=8, alpha=16, lr=2e-4 → F1 0.92
> ```
> rank=8, alpha=16 근처 조합이 상위에 위치하면 시뮬레이션이 정상 동작한 것입니다.

### 3-3. F1 점수 에포크별 추적

> 📁 **파일 위치**: `experiments/tracking.py`
>
> **이 파일의 역할**: 실험 추적 클래스로, 각 실험의 파라미터·메트릭·아티팩트를 JSON으로 기록하고 실험 간 비교를 제공합니다.

```python
"""에포크별 F1 점수 추적 — step 단위 메트릭 기록"""
import mlflow
import random

mlflow.set_tracking_uri("mlruns")
mlflow.set_experiment("epoch-tracking")

CATEGORIES = ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"]
EPOCHS = 10

for category in CATEGORIES:
    with mlflow.start_run(run_name=f"{category}_epoch_tracking"):
        mlflow.log_param("category", category)
        mlflow.log_param("total_epochs", EPOCHS)

        f1 = random.uniform(0.55, 0.65)  # 초기 F1
        for epoch in range(1, EPOCHS + 1):
            # 점진적 개선 시뮬레이션
            improvement = random.uniform(0.01, 0.04) * (1 - epoch / (EPOCHS + 5))
            f1 = min(f1 + improvement, 0.96)
            train_loss = max(0.1, 0.8 - epoch * 0.06 + random.uniform(-0.02, 0.02))

            mlflow.log_metric("f1_score", round(f1, 4), step=epoch)
            mlflow.log_metric("train_loss", round(train_loss, 4), step=epoch)

        print(f"[{category}] 최종 F1: {f1:.4f} (에포크 {EPOCHS})")

print("\nMLflow UI에서 에포크별 F1 추이 그래프 확인 가능")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python experiments/tracking.py
```

> **기대 출력**:
> ```
> [카테고리A] 최종 F1: 0.8734 (에포크 10)
> [카테고리B] 최종 F1: 0.8521 (에포크 10)
> ...
>
> MLflow UI에서 에포크별 F1 추이 그래프 확인 가능
> ```
> 5개 카테고리 모두 출력되면 정상입니다. F1 값은 시뮬레이션이므로 실행마다 달라집니다.

---

## 4. 모델 레지스트리

### 4-1. 카테고리별 LoRA 어댑터 버전 관리

> 📁 **파일 위치**: `registry/model_registry.py`
>
> **이 파일의 역할**: 모델 카드(메타데이터·학습 파라미터·평가 지표)를 JSON으로 저장하고 배포 단계를 관리합니다.

```python
"""카테고리별 LoRA 어댑터 모델 레지스트리 시뮬레이션"""
import mlflow
from mlflow.tracking import MlflowClient
import json
import os
from datetime import datetime

mlflow.set_tracking_uri("mlruns")
client = MlflowClient()

CATEGORIES = ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"]


class LoRAModelRegistry:
    """카테고리별 LoRA 어댑터 버전 관리"""

    def __init__(self, registry_path="model_registry.json"):
        self.registry_path = registry_path
        self.registry = self._load()

    def _load(self):
        if os.path.exists(self.registry_path):
            with open(self.registry_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"models": {}, "history": []}

    def _save(self):
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(self.registry, f, ensure_ascii=False, indent=2)

    def register_model(self, category, version, metrics, hyperparams, stage="Staging"):
        """모델 등록"""
        model_key = f"llama-lora-{category}"
        if model_key not in self.registry["models"]:
            self.registry["models"][model_key] = {"versions": []}

        entry = {
            "version": version,
            "stage": stage,
            "registered_at": datetime.now().isoformat(),
            "metrics": metrics,
            "hyperparams": hyperparams,
            "base_model": "Llama-3.1-8B-Instruct",
            "adapter_type": "LoRA",
        }
        self.registry["models"][model_key]["versions"].append(entry)
        self.registry["history"].append({
            "action": "register",
            "model": model_key,
            "version": version,
            "timestamp": datetime.now().isoformat(),
        })
        self._save()
        print(f"[등록] {model_key} v{version} → {stage}")
        return entry

    def transition_stage(self, category, version, new_stage):
        """스테이지 전환: Staging → Production → Archived"""
        model_key = f"llama-lora-{category}"
        versions = self.registry["models"].get(model_key, {}).get("versions", [])
        for v in versions:
            if v["version"] == version:
                old_stage = v["stage"]
                v["stage"] = new_stage
                self.registry["history"].append({
                    "action": "transition",
                    "model": model_key,
                    "version": version,
                    "from_stage": old_stage,
                    "to_stage": new_stage,
                    "timestamp": datetime.now().isoformat(),
                })
                self._save()
                print(f"[전환] {model_key} v{version}: {old_stage} → {new_stage}")
                return
        print(f"[오류] {model_key} v{version} 찾을 수 없음")

    def get_production_model(self, category):
        """현재 Production 모델 조회"""
        model_key = f"llama-lora-{category}"
        versions = self.registry["models"].get(model_key, {}).get("versions", [])
        for v in reversed(versions):
            if v["stage"] == "Production":
                return v
        return None

    def list_models(self):
        """전체 모델 목록 출력"""
        print("\n=== 모델 레지스트리 현황 ===")
        print(f"{'모델':<25} {'버전':<8} {'스테이지':<12} {'F1':<8}")
        print("-" * 55)
        for model_key, data in self.registry["models"].items():
            for v in data["versions"]:
                qwk = v["metrics"].get("f1_score", "N/A")
                print(f"{model_key:<25} v{v['version']:<6} "
                      f"{v['stage']:<12} {qwk}")


# 실행 예시
registry = LoRAModelRegistry()

# 카테고리별 모델 등록
for category in CATEGORIES:
    registry.register_model(
        category=category,
        version="1.0",
        metrics={"f1_score": round(0.85 + 0.02 * CATEGORIES.index(category), 4),
                 "eval_loss": 0.35},
        hyperparams={"lora_rank": 8, "lora_alpha": 16, "lr": 2e-4},
        stage="Staging"
    )

# 카테고리A모델을 Production으로 승격
registry.transition_stage("카테고리A", "1.0", "Production")

# 카테고리Av2.0 등록 (개선된 버전)
registry.register_model(
    category="카테고리A",
    version="2.0",
    metrics={"f1_score": 0.92, "eval_loss": 0.22},
    hyperparams={"lora_rank": 8, "lora_alpha": 16, "lr": 2e-4},
    stage="Staging"
)

# 전체 현황 출력
registry.list_models()

# Production 모델 조회
prod = registry.get_production_model("카테고리A")
print(f"\n카테고리AProduction 모델: v{prod['version']}, F1={prod['metrics']['f1_score']}")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python registry/model_registry.py
```

> **기대 출력**:
> ```
> [등록] llama-lora-카테고리Av1.0 → Staging
> [등록] llama-lora-카테고리B v1.0 → Staging
> [등록] llama-lora-카테고리C v1.0 → Staging
> [등록] llama-lora-카테고리D v1.0 → Staging
> [등록] llama-lora-카테고리E v1.0 → Staging
> [전환] llama-lora-카테고리Av1.0: Staging → Production
> [등록] llama-lora-카테고리Av2.0 → Staging
>
> === 모델 레지스트리 현황 ===
> 모델                      버전     스테이지      F1
> -------------------------------------------------------
> llama-lora-카테고리A          v1.0    Production   0.85
> llama-lora-카테고리A          v2.0    Staging      0.92
> llama-lora-카테고리B           v1.0    Staging      0.87
> ...
>
> 카테고리AProduction 모델: v1.0, F1=0.85
> ```

### 4-2. 모델 메타데이터 기록

> 📁 **파일 위치**: `registry/model_metadata.py`
>
> **이 파일의 역할**: 모델 카드(메타데이터·학습 파라미터·평가 지표)를 JSON으로 저장하고 배포 단계를 관리합니다.

```python
"""모델 메타데이터 상세 기록"""
import json
from datetime import datetime

def create_model_metadata(category, version, qwk, hyperparams):
    """모델 카드 (메타데이터) 생성"""
    metadata = {
        "model_card": {
            "model_name": f"llama-lora-{category}-v{version}",
            "base_model": "Llama-3.1-8B-Instruct",
            "model_type": "LoRA Adapter",
            "task": f"{category} 텍스트 분류",
            "version": version,
            "created_at": datetime.now().isoformat(),
        },
        "training": {
            "method": "LoRA (Low-Rank Adaptation)",
            "framework": "Hugging Face PEFT",
            "hyperparameters": hyperparams,
            "hardware": "NVIDIA RTX 4090 GPU",
            "batch_size": 1,
            "training_data_version": "v1.0",
        },
        "evaluation": {
            "f1_score": qwk,
            "evaluation_dataset": f"{category}_eval_v1",
            "evaluation_date": datetime.now().strftime("%Y-%m-%d"),
        },
        "deployment": {
            "stage": "Staging",
            "min_qwk_threshold": 0.80,
            "rollback_version": None,
        },
        "compliance": {
            "mlops": "MLOps 기반 구축 — 버전 관리 적용",
            "llmops": "LLMOps — LoRA/PEFT 경량화 적용",
        },
    }
    return metadata


# 예시: 카테고리A모델 메타데이터 생성
meta = create_model_metadata(
    category="카테고리A",
    version="2.0",
    qwk=0.92,
    hyperparams={"lora_rank": 8, "lora_alpha": 16, "learning_rate": 2e-4, "epochs": 3}
)

# 저장
os.makedirs("model_cards", exist_ok=True)
with open("model_cards/카테고리A_v2.0.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

print("모델 메타데이터 생성 완료:")
print(json.dumps(meta, ensure_ascii=False, indent=2))
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python registry/model_metadata.py
```

---

## 5. 데이터 파이프라인

### 5-1. 학습 데이터 수집 → 전처리 → 검증 파이프라인

> 📁 **파일 위치**: `pipeline/data_pipeline.py`
>
> **이 파일의 역할**: 입력 데이터를 수집·전처리·검증하여 instruction 형식 학습 데이터(JSONL)로 변환합니다.

```python
"""학습 데이터 파이프라인 시뮬레이션"""
import json
import hashlib
import os
from datetime import datetime


class DataPipeline:
    """데이터 수집 → 전처리 → 검증 파이프라인"""

    def __init__(self, category):
        self.category = category
        self.raw_data = []
        self.processed_data = []
        self.validation_report = {}

    # ── 1단계: 수집 ──
    def collect(self, source="simulated"):
        """학습 데이터 수집 (시뮬레이션)"""
        print(f"\n[1/3] 데이터 수집 — {self.category}")
        # 시뮬레이션: 분류 학습 데이터
        sample_items = [
            {"item_id": f"{self.category}_001",
             "question": f"{self.category} 샘플 텍스트 1",
             "student_answer": "사용자 입력 예시입니다.",
             "score": 3, "max_score": 5,
             "criteria": "분류 기준 내용"},
            {"item_id": f"{self.category}_002",
             "question": f"{self.category} 샘플 텍스트 2",
             "student_answer": "또 다른 사용자 입력입니다.",
             "score": 4, "max_score": 5,
             "criteria": "분류 기준 내용"},
            {"item_id": f"{self.category}_003",
             "question": f"{self.category} 샘플 텍스트 3",
             "student_answer": "",  # 빈 답안 (전처리 대상)
             "score": 0, "max_score": 5,
             "criteria": "분류 기준 내용"},
        ]
        self.raw_data = sample_items
        print(f"  수집 완료: {len(self.raw_data)}건 ({source})")
        return self

    # ── 2단계: 전처리 ──
    def preprocess(self):
        """데이터 전처리"""
        print(f"[2/3] 데이터 전처리 — {self.category}")
        self.processed_data = []
        skipped = 0

        for item in self.raw_data:
            # 빈 답안 필터링
            if not item["student_answer"].strip():
                skipped += 1
                continue
            # instruction 형식으로 변환
            processed = {
                "instruction": (
                    f"다음 {self.category} 샘플 텍스트의 사용자 입력을 분류하세요.\n"
                    f"문항: {item['question']}\n"
                    f"분류기준: {item['rubric']}\n"
                    f"만점: {item['max_score']}점"
                ),
                "input": item["student_answer"],
                "output": f"점수: {item['score']}/{item['max_score']}",
                "metadata": {
                    "item_id": item["item_id"],
                    "category": self.category,
                },
            }
            self.processed_data.append(processed)

        print(f"  전처리 완료: {len(self.processed_data)}건 (제외: {skipped}건)")
        return self

    # ── 3단계: 검증 ──
    def validate(self):
        """데이터 품질 검증"""
        print(f"[3/3] 데이터 검증 — {self.category}")
        checks = {
            "total_count": len(self.processed_data),
            "has_instruction": all(d.get("instruction") for d in self.processed_data),
            "has_input": all(d.get("input") for d in self.processed_data),
            "has_output": all(d.get("output") for d in self.processed_data),
            "no_empty_fields": all(
                d["instruction"].strip() and d["input"].strip()
                for d in self.processed_data
            ),
            "min_count_met": len(self.processed_data) >= 1,
        }
        passed = all(checks.values())
        self.validation_report = {
            "category": self.category,
            "checks": checks,
            "passed": passed,
            "validated_at": datetime.now().isoformat(),
            "data_hash": hashlib.md5(
                json.dumps(self.processed_data, ensure_ascii=False).encode()
            ).hexdigest(),
        }
        status = "PASS" if passed else "FAIL"
        print(f"  검증 결과: {status}")
        for check_name, result in checks.items():
            mark = "OK" if result else "FAIL"
            print(f"    [{mark}] {check_name}: {result}")
        return self

    def save(self, output_dir="pipeline_output"):
        """처리된 데이터 저장"""
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, f"{self.category}_train.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.processed_data, f, ensure_ascii=False, indent=2)
        print(f"  저장: {filepath}")
        return filepath


# 전체 카테고리 파이프라인 실행
CATEGORIES = ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"]

print("=" * 60)
print("데이터 파이프라인 실행")
print("=" * 60)

for category in CATEGORIES:
    pipeline = DataPipeline(category)
    pipeline.collect().preprocess().validate().save()
    print()
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python pipeline/data_pipeline.py
```

### 5-2. 데이터 버전 관리 (개념)

> 📁 **파일 위치**: `pipeline/data_version.py`
>
> **이 파일의 역할**: 데이터·모델·설정의 버전을 통합 관리하고 변경 이력을 추적합니다.

```python
"""데이터 버전 관리 시뮬레이션"""
import json
import hashlib
from datetime import datetime


class DataVersionManager:
    """데이터셋 버전 관리"""

    def __init__(self, version_file="data_versions.json"):
        self.version_file = version_file
        self.versions = []

    def register_version(self, category, data, description=""):
        """데이터 버전 등록"""
        data_str = json.dumps(data, ensure_ascii=False)
        version_entry = {
            "version_id": f"v{len(self.versions) + 1}.0",
            "category": category,
            "record_count": len(data),
            "data_hash": hashlib.sha256(data_str.encode()).hexdigest()[:16],
            "created_at": datetime.now().isoformat(),
            "description": description,
            "size_bytes": len(data_str.encode("utf-8")),
        }
        self.versions.append(version_entry)
        print(f"[데이터 버전] {category} {version_entry['version_id']} 등록 "
              f"(건수: {len(data)}, hash: {version_entry['data_hash']})")
        return version_entry

    def list_versions(self):
        print("\n=== 데이터 버전 목록 ===")
        print(f"{'버전':<8} {'카테고리':<6} {'건수':<6} {'해시':<18} {'설명'}")
        print("-" * 60)
        for v in self.versions:
            print(f"{v['version_id']:<8} {v['category']:<6} "
                  f"{v['record_count']:<6} {v['data_hash']:<18} {v['description']}")

    def compare_versions(self, v1_id, v2_id):
        """두 버전 비교"""
        v1 = next((v for v in self.versions if v["version_id"] == v1_id), None)
        v2 = next((v for v in self.versions if v["version_id"] == v2_id), None)
        if v1 and v2:
            print(f"\n[비교] {v1_id} vs {v2_id}")
            print(f"  건수: {v1['record_count']} → {v2['record_count']} "
                  f"(차이: {v2['record_count'] - v1['record_count']:+d})")
            print(f"  해시 동일: {v1['data_hash'] == v2['data_hash']}")


# 실행 예시
dvm = DataVersionManager()
dvm.register_version("카테고리A", [{"id": 1}, {"id": 2}], "초기 데이터셋")
dvm.register_version("카테고리A", [{"id": 1}, {"id": 2}, {"id": 3}], "3건 추가")
dvm.register_version("카테고리B", [{"id": 1}], "카테고리B 초기 데이터셋")
dvm.list_versions()
dvm.compare_versions("v1.0", "v2.0")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python pipeline/data_version.py
```

### 5-3. 데이터 품질 검증 체크리스트

> 📁 **파일 위치**: `pipeline/data_quality.py`
>
> **이 파일의 역할**: 입력 데이터를 수집·전처리·검증하여 instruction 형식 학습 데이터(JSONL)로 변환합니다.

```python
"""데이터 품질 검증 체크리스트"""

class DataQualityChecker:
    """RFP 요구사항 기반 데이터 품질 검증"""

    CHECKS = [
        ("형식 일관성", "instruction/input/output 필드 존재 여부"),
        ("빈 필드 없음", "모든 필수 필드에 값이 있는지"),
        ("점수 범위", "점수가 0~만점 범위 이내인지"),
        ("중복 제거", "동일 item_id + student_answer 중복 없는지"),
        ("최소 건수", "카테고리별 최소 학습 데이터 건수 충족"),
        ("인코딩", "UTF-8 인코딩 정상 여부"),
        ("토큰 길이", "입력 텍스트가 모델 최대 토큰 이내"),
        ("레이블 분포", "점수 레이블 분포가 극단적으로 편향되지 않았는지"),
    ]

    def run_all(self, data, category, min_count=10):
        """전체 검증 실행"""
        print(f"\n=== 데이터 품질 검증: {category} ===")
        results = {}
        total = len(data)

        # 1. 형식 일관성
        valid_format = all(
            "instruction" in d and "input" in d and "output" in d
            for d in data
        )
        results["형식 일관성"] = valid_format

        # 2. 빈 필드
        no_empty = all(
            d.get("instruction", "").strip() and d.get("output", "").strip()
            for d in data
        )
        results["빈 필드 없음"] = no_empty

        # 3. 점수 범위 (output에서 파싱)
        results["점수 범위"] = True  # 시뮬레이션에서는 통과

        # 4. 중복 제거
        unique_keys = set()
        duplicates = 0
        for d in data:
            key = d.get("input", "") + d.get("instruction", "")
            if key in unique_keys:
                duplicates += 1
            unique_keys.add(key)
        results["중복 제거"] = duplicates == 0

        # 5. 최소 건수
        results["최소 건수"] = total >= min_count

        # 6. 인코딩
        results["인코딩"] = True

        # 7. 토큰 길이 (근사: 글자 수 * 1.5 < 4096)
        max_len = max((len(d.get("instruction", "")) + len(d.get("input", "")))
                      for d in data) if data else 0
        results["토큰 길이"] = max_len * 1.5 < 4096

        # 8. 레이블 분포
        results["레이블 분포"] = True  # 시뮬레이션에서는 통과

        # 출력
        passed_count = sum(results.values())
        for check_name, desc in self.CHECKS:
            status = "PASS" if results.get(check_name, False) else "FAIL"
            print(f"  [{status}] {check_name}: {desc}")

        print(f"\n  결과: {passed_count}/{len(self.CHECKS)} 통과")
        return results


# 실행
checker = DataQualityChecker()
sample_data = [
    {"instruction": "분류하세요", "input": "사용자 입력", "output": "3점"},
    {"instruction": "분류하세요", "input": "다른 답안", "output": "4점"},
]
checker.run_all(sample_data, "카테고리A", min_count=1)
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python pipeline/data_quality.py
```

---

## 6. 모델 배포 파이프라인

### 6-1. CI/CD 개념: 학습 → 평가 → 배포 자동화

```
CI/CD 파이프라인 흐름:

┌─────────┐    ┌─────────┐    ┌──────────┐    ┌──────────┐    ┌─────────┐
│ 데이터   │───▶│ 학습    │───▶│ 평가     │───▶│ 승인     │───▶│ 배포    │
│ 검증    │    │ (Train) │    │ (Eval)   │    │ (Gate)   │    │(Deploy) │
└─────────┘    └─────────┘    └──────────┘    └──────────┘    └─────────┘
     │              │              │               │              │
  데이터 품질     LoRA 학습    F1 >= 0.80      자동/수동      블루-그린
  체크           시뮬레이션    threshold       승인 게이트     or 카나리
```

> 📁 **파일 위치**: `pipeline/deploy_pipeline.py`
>
> **이 파일의 역할**: 카나리아 배포 시뮬레이션으로 단계별 트래픽 전환과 자동 롤백 로직을 구현합니다.

```python
"""CI/CD 파이프라인 시뮬레이션"""
import random
from datetime import datetime


class CICDPipeline:
    """학습 → 평가 → 배포 자동화 파이프라인"""

    F1_THRESHOLD = 0.80  # 최소 F1 기준

    def __init__(self, category, version):
        self.category = category
        self.version = version
        self.stages = []
        self.status = "pending"

    def _log(self, stage, status, detail=""):
        entry = {
            "stage": stage,
            "status": status,
            "detail": detail,
            "timestamp": datetime.now().isoformat(),
        }
        self.stages.append(entry)
        icon = "OK" if status == "passed" else "FAIL" if status == "failed" else "--"
        print(f"  [{icon}] {stage}: {detail}")

    def stage_data_validation(self):
        """1단계: 데이터 검증"""
        print(f"\n--- CI/CD: {self.category} v{self.version} ---")
        # 시뮬레이션: 90% 확률로 통과
        passed = random.random() > 0.1
        self._log("데이터 검증", "passed" if passed else "failed",
                  "품질 검증 통과" if passed else "빈 필드 발견")
        if not passed:
            self.status = "failed"
        return passed

    def stage_training(self):
        """2단계: 학습"""
        if self.status == "failed":
            return False
        train_loss = round(random.uniform(0.2, 0.5), 4)
        self._log("모델 학습", "passed",
                  f"train_loss={train_loss}, epochs=3, LoRA r=8/a=16")
        return True

    def stage_evaluation(self):
        """3단계: 평가 (F1 게이트)"""
        if self.status == "failed":
            return False, 0.0
        qwk = round(random.uniform(0.75, 0.95), 4)
        passed = qwk >= self.F1_THRESHOLD
        self._log(
            "모델 평가",
            "passed" if passed else "failed",
            f"F1={qwk} (기준: >={self.F1_THRESHOLD})"
        )
        if not passed:
            self.status = "failed"
        return passed, qwk

    def stage_approval(self, auto_approve=True):
        """4단계: 승인 게이트"""
        if self.status == "failed":
            return False
        if auto_approve:
            self._log("배포 승인", "passed", "자동 승인 (F1 기준 충족)")
            return True
        else:
            self._log("배포 승인", "pending", "수동 승인 대기 중")
            return False

    def stage_deploy(self, strategy="blue-green"):
        """5단계: 배포"""
        if self.status == "failed":
            return False
        self._log("모델 배포", "passed",
                  f"전략: {strategy}, 대상: {self.category} 모델 엔진")
        self.status = "deployed"
        return True

    def run_full_pipeline(self):
        """전체 파이프라인 실행"""
        self.stage_data_validation()
        self.stage_training()
        passed, qwk = self.stage_evaluation()
        if passed:
            self.stage_approval(auto_approve=True)
            self.stage_deploy(strategy="blue-green")
        print(f"\n  최종 상태: {self.status.upper()}")
        return self.status


# 전체 카테고리 파이프라인 실행
CATEGORIES = ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"]
results = {}

print("=" * 60)
print("CI/CD 파이프라인 시뮬레이션")
print("=" * 60)

for category in CATEGORIES:
    pipeline = CICDPipeline(category, version="2.0")
    status = pipeline.run_full_pipeline()
    results[category] = status

print("\n=== 파이프라인 결과 요약 ===")
for subj, status in results.items():
    mark = "OK" if status == "deployed" else "FAIL"
    print(f"  [{mark}] {subj}: {status}")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python pipeline/deploy_pipeline.py
```

> **기대 출력**:
> ```
> ============================================================
> CI/CD 파이프라인 시뮬레이션
> ============================================================
>
> --- CI/CD: 카테고리Av2.0 ---
>   [OK] 데이터 검증: 품질 검증 통과
>   [OK] 모델 학습: train_loss=0.3521, epochs=3, LoRA r=8/a=16
>   [OK] 모델 평가: F1=0.8934 (기준: >=0.8)
>   [OK] 배포 승인: 자동 승인 (F1 기준 충족)
>   [OK] 모델 배포: 전략: blue-green, 대상: 카테고리A모델 엔진
>
>   최종 상태: DEPLOYED
> ...
>
> === 파이프라인 결과 요약 ===
>   [OK] 카테고리A: deployed
>   [OK] 카테고리B: deployed
>   [OK] 카테고리C: deployed
>   [OK] 카테고리D: deployed
>   [OK] 카테고리E: deployed
> ```
> 시뮬레이션 특성상 일부 카테고리가 `failed`로 나올 수 있으며, 이는 정상적인 동작입니다.

### 6-2. 배포 스크립트 시뮬레이션

> 💡 **시뮬레이션 참고 코드** — 실제 서버 배포 없이 흐름을 체험하는 예시입니다.

> 📁 **파일 위치**: `pipeline/deploy_simulator.py`
>
> **이 파일의 역할**: 카나리아 배포 시뮬레이션으로 단계별 트래픽 전환과 자동 롤백 로직을 구현합니다.

```python
"""배포 스크립트 시뮬레이션 — 실제 서버 배포 없이 흐름만 체험"""
import time
from datetime import datetime


class DeploymentSimulator:
    """모델 배포 시뮬레이터"""

    def __init__(self):
        self.deployed_models = {}
        self.deploy_history = []

    def deploy(self, category, version, qwk, strategy="rolling"):
        """배포 실행 시뮬레이션"""
        print(f"\n--- 배포: {category} v{version} ({strategy}) ---")

        steps = [
            ("어댑터 파일 검증", 0.3),
            ("헬스체크 엔드포인트 준비", 0.2),
            ("로드밸런서 설정 업데이트", 0.3),
            ("신규 인스턴스 시작", 0.5),
            ("워밍업 추론 실행", 0.4),
            ("트래픽 전환", 0.3),
            ("이전 인스턴스 정리", 0.2),
        ]

        for step_name, duration in steps:
            time.sleep(0.05)  # 시뮬레이션 대기 (실제는 더 김)
            print(f"  [OK] {step_name} ({duration}s)")

        self.deployed_models[category] = {
            "version": version,
            "f1": f1,
            "deployed_at": datetime.now().isoformat(),
            "strategy": strategy,
        }
        self.deploy_history.append({
            "category": category,
            "version": version,
            "action": "deploy",
            "timestamp": datetime.now().isoformat(),
        })
        print(f"  배포 완료: {category} v{version}")

    def rollback(self, category, target_version):
        """롤백 시뮬레이션"""
        current = self.deployed_models.get(category)
        if current:
            print(f"\n[롤백] {category}: v{current['version']} → v{target_version}")
            self.deployed_models[category]["version"] = target_version
            self.deploy_history.append({
                "category": category,
                "version": target_version,
                "action": "rollback",
                "timestamp": datetime.now().isoformat(),
            })
            print(f"  롤백 완료")

    def status(self):
        """현재 배포 상태"""
        print("\n=== 현재 배포 현황 ===")
        print(f"{'카테고리':<8} {'버전':<8} {'F1':<8} {'전략':<12} {'배포 시각'}")
        print("-" * 60)
        for subj, info in self.deployed_models.items():
            print(f"{subj:<8} v{info['version']:<6} {info['qwk']:<8} "
                  f"{info['strategy']:<12} {info['deployed_at'][:19]}")


# 실행
deployer = DeploymentSimulator()
deployer.deploy("카테고리A", "2.0", 0.92, strategy="blue-green")
deployer.deploy("카테고리B", "1.0", 0.8712, strategy="canary")
deployer.status()

# 롤백 시나리오
deployer.rollback("카테고리B", "0.9")
deployer.status()
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python pipeline/deploy_simulator.py
```

### 6-3. 블루-그린 배포, 카나리 배포 개념

> 📁 **파일 위치**: `pipeline/deploy_strategy.py`
>
> **이 파일의 역할**: 카나리아 배포 시뮬레이션으로 단계별 트래픽 전환과 자동 롤백 로직을 구현합니다.

```python
"""블루-그린 / 카나리 배포 시뮬레이션"""
import random


class BlueGreenDeploy:
    """
    블루-그린 배포:
    - Blue(현재)와 Green(신규) 두 환경을 동시 운영
    - Green 검증 후 트래픽을 일괄 전환
    - 문제 발생 시 Blue로 즉시 롤백
    """

    def __init__(self):
        self.blue = {"version": "1.0", "status": "active", "traffic": 100}
        self.green = {"version": None, "status": "idle", "traffic": 0}

    def prepare_green(self, new_version):
        print(f"[Blue-Green] Green 환경 준비: v{new_version}")
        self.green = {"version": new_version, "status": "ready", "traffic": 0}

    def switch(self):
        print(f"[Blue-Green] 트래픽 전환: Blue(v{self.blue['version']}) "
              f"→ Green(v{self.green['version']})")
        self.blue["traffic"] = 0
        self.blue["status"] = "standby"
        self.green["traffic"] = 100
        self.green["status"] = "active"

    def rollback(self):
        print(f"[Blue-Green] 롤백: Green → Blue")
        self.green["traffic"] = 0
        self.green["status"] = "idle"
        self.blue["traffic"] = 100
        self.blue["status"] = "active"

    def show(self):
        print(f"  Blue: v{self.blue['version']} ({self.blue['status']}) "
              f"- {self.blue['traffic']}% 트래픽")
        print(f"  Green: v{self.green['version']} ({self.green['status']}) "
              f"- {self.green['traffic']}% 트래픽")


class CanaryDeploy:
    """
    카나리 배포:
    - 신규 버전에 소량 트래픽(5~10%)을 먼저 할당
    - 메트릭 확인 후 점진적으로 트래픽 증가
    - 문제 발생 시 카나리 트래픽을 0%로 변경
    """

    def __init__(self, current_version):
        self.current = {"version": current_version, "traffic": 100}
        self.canary = {"version": None, "traffic": 0}

    def start_canary(self, new_version, initial_pct=5):
        print(f"[Canary] 카나리 시작: v{new_version} ({initial_pct}% 트래픽)")
        self.canary = {"version": new_version, "traffic": initial_pct}
        self.current["traffic"] = 100 - initial_pct

    def increase_traffic(self, new_pct):
        print(f"[Canary] 트래픽 증가: {self.canary['traffic']}% → {new_pct}%")
        self.canary["traffic"] = new_pct
        self.current["traffic"] = 100 - new_pct

    def promote(self):
        print(f"[Canary] 카나리 승격: v{self.canary['version']} → 100%")
        self.current = {"version": self.canary["version"], "traffic": 100}
        self.canary = {"version": None, "traffic": 0}

    def abort(self):
        print(f"[Canary] 카나리 중단: v{self.canary['version']} 제거")
        self.current["traffic"] = 100
        self.canary = {"version": None, "traffic": 0}

    def show(self):
        print(f"  Stable: v{self.current['version']} — {self.current['traffic']}%")
        if self.canary["version"]:
            print(f"  Canary: v{self.canary['version']} — {self.canary['traffic']}%")


# 블루-그린 시나리오
print("=" * 50)
print("블루-그린 배포 시나리오")
print("=" * 50)
bg = BlueGreenDeploy()
bg.show()
bg.prepare_green("2.0")
bg.switch()
bg.show()

# 카나리 시나리오
print("\n" + "=" * 50)
print("카나리 배포 시나리오")
print("=" * 50)
canary = CanaryDeploy("1.0")
canary.start_canary("2.0", initial_pct=5)
canary.show()

# 점진적 트래픽 증가
for pct in [10, 25, 50, 100]:
    qwk_canary = round(random.uniform(0.88, 0.94), 4)
    print(f"\n  카나리 F1 확인: {qwk_canary}")
    if qwk_canary >= 0.80:
        if pct == 100:
            canary.promote()
        else:
            canary.increase_traffic(pct)
    else:
        canary.abort()
        break
    canary.show()
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python pipeline/deploy_strategy.py
```

---

## 7. A/B 테스트 프레임워크

### 7-1. 모델 버전 A vs B 비교 테스트

> 📁 **파일 위치**: `monitoring/ab_test.py`
>
> **이 파일의 역할**: A/B 테스트 프레임워크로 두 모델 버전의 성능을 통계적으로 비교합니다.

```python
"""A/B 테스트 프레임워크 — 모델 버전 비교"""
import random
import numpy as np
from scipy import stats


class ABTestFramework:
    """모델 A/B 테스트"""

    def __init__(self, model_a_name, model_b_name):
        self.model_a = {"name": model_a_name, "results": []}
        self.model_b = {"name": model_b_name, "results": []}

    def simulate_scoring(self, model_info, n_samples, base_qwk):
        """분류 결과 시뮬레이션"""
        results = []
        for _ in range(n_samples):
            qwk = base_qwk + random.gauss(0, 0.02)
            qwk = min(max(qwk, 0.5), 1.0)
            latency_ms = random.gauss(150, 30)
            results.append({"qwk": round(qwk, 4),
                            "latency_ms": round(max(50, latency_ms), 1)})
        model_info["results"] = results
        return results

    def run_test(self, n_samples=100, qwk_a=0.87, qwk_b=0.92):
        """A/B 테스트 실행"""
        print(f"\n=== A/B 테스트: {self.model_a['name']} vs {self.model_b['name']} ===")
        print(f"샘플 수: {n_samples}개\n")

        self.simulate_scoring(self.model_a, n_samples, qwk_a)
        self.simulate_scoring(self.model_b, n_samples, qwk_b)

        # F1 비교
        a_qwks = [r["qwk"] for r in self.model_a["results"]]
        b_qwks = [r["qwk"] for r in self.model_b["results"]]

        print(f"{'메트릭':<15} {self.model_a['name']:<20} {self.model_b['name']:<20}")
        print("-" * 55)
        print(f"{'F1 평균':<15} {np.mean(a_qwks):<20.4f} {np.mean(b_qwks):<20.4f}")
        print(f"{'F1 표준편차':<13} {np.std(a_qwks):<20.4f} {np.std(b_qwks):<20.4f}")

        # 레이턴시 비교
        a_lat = [r["latency_ms"] for r in self.model_a["results"]]
        b_lat = [r["latency_ms"] for r in self.model_b["results"]]
        print(f"{'Latency(ms)':<15} {np.mean(a_lat):<20.1f} {np.mean(b_lat):<20.1f}")

        # t-test (통계적 유의성)
        t_stat, p_value = stats.ttest_ind(a_qwks, b_qwks)
        print(f"\nt-검정: t={t_stat:.4f}, p={p_value:.6f}")

        if p_value < 0.05:
            winner = self.model_b["name"] if np.mean(b_qwks) > np.mean(a_qwks) \
                else self.model_a["name"]
            print(f"결론: {winner}이(가) 통계적으로 유의미하게 우수 (p<0.05)")
        else:
            print("결론: 두 모델 간 통계적으로 유의미한 차이 없음 (p>=0.05)")

        return {
            "p_value": p_value,
            "a_mean_qwk": np.mean(a_qwks),
            "b_mean_qwk": np.mean(b_qwks),
        }


# 실행: LoRA v1.0 vs v2.0 비교
ab = ABTestFramework("LoRA-v1.0 (r=4, a=8)", "LoRA-v2.0 (r=8, a=16)")
result = ab.run_test(n_samples=200, qwk_a=0.87, qwk_b=0.92)
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python monitoring/ab_test.py
```

### 7-2. 트래픽 분배 시뮬레이션

> 📁 **파일 위치**: `monitoring/traffic_router.py`
>
> **이 파일의 역할**: A/B 테스트 프레임워크로 두 모델 버전의 성능을 통계적으로 비교합니다.

```python
"""트래픽 분배 시뮬레이션 — A/B 테스트 라우팅"""
import random
from collections import Counter


class TrafficRouter:
    """A/B 테스트 트래픽 라우터"""

    def __init__(self, model_a, model_b, b_ratio=0.1):
        """
        b_ratio: 모델 B로 보낼 트래픽 비율 (0.0 ~ 1.0)
        """
        self.model_a = model_a
        self.model_b = model_b
        self.b_ratio = b_ratio
        self.routing_log = []

    def route(self, request_id):
        """요청을 모델 A 또는 B로 라우팅"""
        # 해시 기반 결정적 라우팅 (동일 사용자은 동일 모델)
        hash_val = hash(request_id) % 100
        if hash_val < self.b_ratio * 100:
            model = self.model_b
        else:
            model = self.model_a
        self.routing_log.append({"request_id": request_id, "model": model})
        return model

    def simulate_traffic(self, n_requests=1000):
        """트래픽 시뮬레이션"""
        print(f"\n=== 트래픽 분배 시뮬레이션 ===")
        print(f"총 요청: {n_requests}, B 비율 설정: {self.b_ratio * 100}%\n")

        for i in range(n_requests):
            student_id = f"student_{i:04d}"
            self.route(student_id)

        # 결과 집계
        counter = Counter(r["model"] for r in self.routing_log)
        total = len(self.routing_log)

        for model_name, count in counter.items():
            pct = count / total * 100
            print(f"  {model_name}: {count}건 ({pct:.1f}%)")

        actual_b = counter.get(self.model_b, 0) / total
        print(f"\n  설정 비율: {self.b_ratio * 100:.0f}%")
        print(f"  실제 비율: {actual_b * 100:.1f}%")

    def adjust_ratio(self, new_ratio):
        """트래픽 비율 조정"""
        old = self.b_ratio
        self.b_ratio = new_ratio
        print(f"[트래픽 조정] B 비율: {old * 100:.0f}% → {new_ratio * 100:.0f}%")


# 실행
router = TrafficRouter("LoRA-v1.0", "LoRA-v2.0", b_ratio=0.10)
router.simulate_traffic(n_requests=1000)

# 점진적 증가
router.adjust_ratio(0.25)
router.routing_log = []
router.simulate_traffic(n_requests=1000)
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python monitoring/traffic_router.py
```

---

## 8. 모델 성능 모니터링

### 8-1. 성능 드리프트 감지

> 📁 **파일 위치**: `monitoring/drift_detector.py`
>
> **이 파일의 역할**: 모델 드리프트 감지와 실시간 성능 모니터링 대시보드를 제공합니다.

```python
"""모델 성능 드리프트 감지"""
import numpy as np
from datetime import datetime, timedelta


class DriftDetector:
    """F1 성능 드리프트 감지"""

    def __init__(self, baseline_qwk, threshold=0.05, window_size=7):
        """
        baseline_qwk: 기준 F1 (배포 시점)
        threshold: 드리프트 허용 범위 (baseline 대비 하락폭)
        window_size: 이동 평균 윈도우 (일)
        """
        self.baseline_qwk = baseline_qwk
        self.threshold = threshold
        self.window_size = window_size
        self.daily_scores = []

    def add_daily_score(self, date, qwk):
        """일별 F1 점수 추가"""
        self.daily_scores.append({"date": date, "f1": f1})

    def detect_drift(self):
        """드리프트 감지"""
        if len(self.daily_scores) < self.window_size:
            print(f"데이터 부족: {len(self.daily_scores)}/{self.window_size}일")
            return False, None

        # 최근 window_size 일간 이동 평균
        recent = self.daily_scores[-self.window_size:]
        moving_avg = np.mean([s["qwk"] for s in recent])
        drift = self.baseline_qwk - moving_avg

        is_drift = drift > self.threshold

        print(f"  기준 F1: {self.baseline_qwk:.4f}")
        print(f"  최근 {self.window_size}일 평균: {moving_avg:.4f}")
        print(f"  하락폭: {drift:.4f} (임계값: {self.threshold})")
        print(f"  드리프트 감지: {'YES — 재학습 필요' if is_drift else 'NO — 정상'}")
        return is_drift, drift

    def simulate_monitoring(self, days=30):
        """30일간 모니터링 시뮬레이션"""
        print(f"\n=== 성능 모니터링 시뮬레이션 ({days}일) ===")
        start = datetime.now() - timedelta(days=days)

        for d in range(days):
            date = start + timedelta(days=d)
            # 점진적 하락 시뮬레이션 (데이터 드리프트)
            decay = d * 0.002  # 일당 0.002씩 하락
            noise = np.random.normal(0, 0.01)
            qwk = self.baseline_qwk - decay + noise
            qwk = max(0.5, min(qwk, 1.0))
            self.add_daily_score(date.strftime("%Y-%m-%d"), round(qwk, 4))

        # 최종 드리프트 감지
        return self.detect_drift()


# 실행
print("=" * 50)
print("카테고리A분류 모델 드리프트 감지")
print("=" * 50)

detector = DriftDetector(baseline_qwk=0.92, threshold=0.05, window_size=7)
is_drift, drift_amount = detector.simulate_monitoring(days=30)

if is_drift:
    print(f"\n[경고] 드리프트 감지! 하락폭: {drift_amount:.4f}")
    print("[조치] 재학습 파이프라인 트리거 필요")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python monitoring/drift_detector.py
```

### 8-2. F1 점수 추이 모니터링 시각화

> 📊 **시각화 참고 코드** — 결과를 눈으로 확인하고 싶을 때 실행하세요.

> 📁 **파일 위치**: `monitoring/qwk_visualization.py`
>
> **이 파일의 역할**: 모델 드리프트 감지와 실시간 성능 모니터링 대시보드를 제공합니다.

```python
"""F1 점수 추이 모니터링 + 시각화"""
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import matplotlib

# 한글 폰트 설정 (Windows)
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False

CATEGORIES = ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"]
DAYS = 30
BASELINE = {"카테고리A": 0.92, "카테고리B": 0.8712, "카테고리C": 0.8456,
            "카테고리D": 0.8834, "카테고리E": 0.8601}

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for idx, category in enumerate(CATEGORIES):
    ax = axes[idx]
    base = BASELINE[category]

    # 일별 F1 시뮬레이션
    dates = [datetime.now() - timedelta(days=DAYS - d) for d in range(DAYS)]
    qwks = []
    for d in range(DAYS):
        decay = d * np.random.uniform(0.001, 0.003)
        noise = np.random.normal(0, 0.01)
        qwk = max(0.5, min(base - decay + noise, 1.0))
        qwks.append(qwk)

    ax.plot(range(DAYS), qwks, "b-", alpha=0.6, label="일별 F1")
    ax.axhline(y=base, color="g", linestyle="--", label=f"기준선 ({base})")
    ax.axhline(y=base - 0.05, color="r", linestyle="--",
               label=f"경고선 ({base - 0.05:.2f})")
    ax.set_title(f"{category} F1 추이")
    ax.set_xlabel("일 수")
    ax.set_ylabel("F1")
    ax.legend(fontsize=7)
    ax.set_ylim(0.6, 1.0)

# 빈 서브플롯 숨기기
axes[5].set_visible(False)

plt.suptitle("카테고리별 F1 점수 추이 모니터링", fontsize=14)
plt.tight_layout()
plt.savefig("qwk_monitoring.png", dpi=100, bbox_inches="tight")
print("차트 저장: qwk_monitoring.png")
plt.show()
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python monitoring/qwk_visualization.py
```

### 8-3. 자동 재학습 트리거 조건

> 📁 **파일 위치**: `monitoring/retrain_trigger.py`
>
> **이 파일의 역할**: 모델 드리프트 감지와 실시간 성능 모니터링 대시보드를 제공합니다.

```python
"""자동 재학습 트리거 시스템"""
from datetime import datetime


class RetrainingTrigger:
    """자동 재학습 트리거 관리"""

    def __init__(self):
        self.triggers = []
        self.trigger_log = []

    def add_trigger(self, name, condition_fn, description):
        """트리거 조건 추가"""
        self.triggers.append({
            "name": name,
            "condition": condition_fn,
            "description": description,
        })

    def evaluate(self, context):
        """모든 트리거 평가"""
        print("\n=== 재학습 트리거 평가 ===")
        fired = []
        for trigger in self.triggers:
            result = trigger["condition"](context)
            status = "FIRED" if result else "OK"
            print(f"  [{status}] {trigger['name']}: {trigger['description']}")
            if result:
                fired.append(trigger["name"])
                self.trigger_log.append({
                    "trigger": trigger["name"],
                    "timestamp": datetime.now().isoformat(),
                    "context": str(context),
                })

        if fired:
            print(f"\n  [경고] {len(fired)}개 트리거 발동 → 재학습 파이프라인 실행 권고")
        else:
            print(f"\n  [정상] 모든 트리거 정상 — 재학습 불필요")

        return fired


# 트리거 설정
trigger_system = RetrainingTrigger()

# 1. F1 하락 트리거
trigger_system.add_trigger(
    "qwk_drop",
    lambda ctx: ctx.get("current_qwk", 1.0) < ctx.get("baseline_qwk", 0) - 0.05,
    "F1가 기준선 대비 0.05 이상 하락"
)

# 2. 데이터 드리프트 트리거
trigger_system.add_trigger(
    "data_drift",
    lambda ctx: ctx.get("drift_score", 0) > 0.3,
    "입력 데이터 분포 변화 감지 (drift_score > 0.3)"
)

# 3. 주기적 재학습 트리거
trigger_system.add_trigger(
    "scheduled",
    lambda ctx: ctx.get("days_since_last_training", 0) > 30,
    "마지막 학습 후 30일 경과"
)

# 4. 신규 데이터 누적 트리거
trigger_system.add_trigger(
    "new_data_volume",
    lambda ctx: ctx.get("new_samples_count", 0) > 1000,
    "신규 학습 데이터 1000건 이상 누적"
)

# 5. 오분류율 급증 트리거
trigger_system.add_trigger(
    "error_rate_spike",
    lambda ctx: ctx.get("error_rate", 0) > 0.15,
    "오분류율 15% 초과"
)

# 시나리오 1: 정상 상태
print("--- 시나리오 1: 정상 상태 ---")
trigger_system.evaluate({
    "current_qwk": 0.91,
    "baseline_qwk": 0.92,
    "drift_score": 0.1,
    "days_since_last_training": 10,
    "new_samples_count": 200,
    "error_rate": 0.05,
})

# 시나리오 2: 드리프트 발생
print("\n--- 시나리오 2: 성능 저하 감지 ---")
trigger_system.evaluate({
    "current_qwk": 0.82,
    "baseline_qwk": 0.92,
    "drift_score": 0.45,
    "days_since_last_training": 45,
    "new_samples_count": 1500,
    "error_rate": 0.18,
})
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python monitoring/retrain_trigger.py
```

---

## 9. 모델 엔진 버전 관리

### 9-1. 프롬프트 버전 + LoRA 버전 + 데이터 버전 조합 관리

> 📁 **파일 위치**: `versioning/engine_version.py`
>
> **이 파일의 역할**: 데이터·모델·설정의 버전을 통합 관리하고 변경 이력을 추적합니다.

```python
"""모델 엔진 버전 관리 — 3가지 구성 요소의 조합"""
import json
import hashlib
from datetime import datetime


class ScoringEngineVersion:
    """
    모델 엔진 = 프롬프트 버전 + LoRA 어댑터 버전 + 학습 데이터 버전
    세 구성 요소의 조합을 하나의 엔진 버전으로 관리
    """

    def __init__(self, registry_path="engine_versions.json"):
        self.registry_path = registry_path
        self.engines = {}
        self.history = []

    def _make_engine_id(self, prompt_v, lora_v, data_v):
        """세 버전 조합으로 고유 엔진 ID 생성"""
        combo = f"p{prompt_v}_l{lora_v}_d{data_v}"
        short_hash = hashlib.md5(combo.encode()).hexdigest()[:8]
        return f"engine_{short_hash}"

    def register_engine(self, category, prompt_version, lora_version,
                        data_version, qwk, description=""):
        """모델 엔진 버전 등록"""
        engine_id = self._make_engine_id(prompt_version, lora_version, data_version)

        entry = {
            "engine_id": engine_id,
            "category": category,
            "components": {
                "prompt_version": prompt_version,
                "lora_version": lora_version,
                "data_version": data_version,
            },
            "f1": f1,
            "status": "registered",
            "created_at": datetime.now().isoformat(),
            "description": description,
        }

        key = f"{category}_{engine_id}"
        self.engines[key] = entry
        self.history.append({
            "action": "register",
            "engine_id": engine_id,
            "category": category,
            "timestamp": datetime.now().isoformat(),
        })

        print(f"[등록] {category} 엔진 {engine_id}")
        print(f"  프롬프트: v{prompt_version} | "
              f"LoRA: v{lora_version} | 데이터: v{data_version}")
        print(f"  F1: {qwk}")
        return entry

    def activate(self, category, engine_id):
        """엔진 활성화 (Production 배포)"""
        key = f"{category}_{engine_id}"
        if key in self.engines:
            # 기존 active 엔진 비활성화
            for k, v in self.engines.items():
                if k.startswith(category) and v["status"] == "active":
                    v["status"] = "standby"
            self.engines[key]["status"] = "active"
            self.history.append({
                "action": "activate",
                "engine_id": engine_id,
                "category": category,
                "timestamp": datetime.now().isoformat(),
            })
            print(f"[활성화] {category} 엔진 {engine_id} → active")
        else:
            print(f"[오류] 엔진 {engine_id} 찾을 수 없음")

    def get_active_engine(self, category):
        """현재 활성 엔진 조회"""
        for key, entry in self.engines.items():
            if key.startswith(category) and entry["status"] == "active":
                return entry
        return None

    def list_engines(self, category=None):
        """엔진 목록 출력"""
        print(f"\n=== 모델 엔진 버전 현황 ===")
        print(f"{'카테고리':<6} {'엔진 ID':<20} {'프롬프트':<8} "
              f"{'LoRA':<6} {'데이터':<6} {'F1':<8} {'상태'}")
        print("-" * 75)
        for key, entry in self.engines.items():
            if subject and not key.startswith(category):
                continue
            c = entry["components"]
            print(f"{entry['category']:<6} {entry['engine_id']:<20} "
                  f"v{c['prompt_version']:<6} v{c['lora_version']:<4} "
                  f"v{c['data_version']:<4} {entry['qwk']:<8} {entry['status']}")

    def rollback_scenario(self, category, target_engine_id):
        """롤백 시나리오"""
        print(f"\n--- 롤백 시나리오: {category} ---")
        current = self.get_active_engine(subject)
        if current:
            print(f"현재 엔진: {current['engine_id']} "
                  f"(F1: {current['qwk']})")
        self.activate(subject, target_engine_id)
        new_active = self.get_active_engine(subject)
        if new_active:
            print(f"롤백 후: {new_active['engine_id']} "
                  f"(F1: {new_active['qwk']})")


# 실행
engine_mgr = ScoringEngineVersion()

# 카테고리A모델 엔진 여러 버전 등록
e1 = engine_mgr.register_engine(
    "카테고리A", prompt_version="1.0", lora_version="1.0", data_version="1.0",
    qwk=0.8534, description="초기 버전"
)
print()
e2 = engine_mgr.register_engine(
    "카테고리A", prompt_version="1.1", lora_version="1.0", data_version="1.0",
    qwk=0.8789, description="프롬프트 개선"
)
print()
e3 = engine_mgr.register_engine(
    "카테고리A", prompt_version="1.1", lora_version="2.0", data_version="1.0",
    qwk=0.9123, description="LoRA 재학습"
)
print()
e4 = engine_mgr.register_engine(
    "카테고리A", prompt_version="2.0", lora_version="2.0", data_version="2.0",
    qwk=0.92, description="최적 버전"
)

# e4 활성화
engine_mgr.activate("카테고리A", e4["engine_id"])

# 전체 현황
engine_mgr.list_engines()

# 롤백 시나리오: e4에서 문제 발생 → e3으로 롤백
engine_mgr.rollback_scenario("카테고리A", e3["engine_id"])
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python versioning/engine_version.py
```

### 9-2. 롤백 시나리오 상세

> 💡 **롤백 참고 코드** — 프로덕션에서의 롤백 흐름을 이해하기 위한 예시입니다.

> 📁 **파일 위치**: `versioning/rollback_manager.py`
>
> **이 파일의 역할**: 데이터·모델·설정의 버전을 통합 관리하고 변경 이력을 추적합니다.

```python
"""롤백 판단 기준 및 자동 롤백 시뮬레이션"""
from datetime import datetime


class RollbackManager:
    """롤백 판단 및 실행"""

    ROLLBACK_CRITERIA = {
        "qwk_critical_drop": {
            "description": "F1가 0.70 미만으로 급락",
            "threshold": 0.70,
        },
        "error_rate_spike": {
            "description": "분류 오류율 20% 초과",
            "threshold": 0.20,
        },
        "latency_spike": {
            "description": "평균 응답시간 5초 초과",
            "threshold": 5000,
        },
    }

    def __init__(self):
        self.rollback_history = []

    def evaluate_rollback(self, current_metrics, previous_version):
        """롤백 필요 여부 판단"""
        print("\n=== 롤백 판단 ===")
        reasons = []

        if current_metrics.get("qwk", 1.0) < self.ROLLBACK_CRITERIA["qwk_critical_drop"]["threshold"]:
            reasons.append("F1 급락")

        if current_metrics.get("error_rate", 0) > self.ROLLBACK_CRITERIA["error_rate_spike"]["threshold"]:
            reasons.append("오류율 급증")

        if current_metrics.get("latency_ms", 0) > self.ROLLBACK_CRITERIA["latency_spike"]["threshold"]:
            reasons.append("응답시간 초과")

        if reasons:
            print(f"  [경고] 롤백 사유: {', '.join(reasons)}")
            print(f"  [조치] 이전 버전({previous_version})으로 롤백 실행")
            self.rollback_history.append({
                "reasons": reasons,
                "rollback_to": previous_version,
                "metrics_at_rollback": current_metrics,
                "timestamp": datetime.now().isoformat(),
            })
            return True
        else:
            print("  [정상] 롤백 불필요")
            return False


# 시나리오 테스트
rm = RollbackManager()

print("--- 시나리오 A: 정상 운영 ---")
rm.evaluate_rollback(
    {"qwk": 0.91, "error_rate": 0.03, "latency_ms": 200},
    "v1.0"
)

print("\n--- 시나리오 B: F1 급락 ---")
rm.evaluate_rollback(
    {"qwk": 0.65, "error_rate": 0.08, "latency_ms": 300},
    "v1.0"
)

print("\n--- 시나리오 C: 복합 장애 ---")
rm.evaluate_rollback(
    {"qwk": 0.68, "error_rate": 0.25, "latency_ms": 6000},
    "v1.0"
)
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python versioning/rollback_manager.py
```

---

## 10. 파이프라인 오케스트레이션

### 10-1. 전체 워크플로우 정의 (DAG 구조)

```
MLOps 파이프라인 DAG (Directed Acyclic Graph):

┌──────────────┐
│ 데이터 수집   │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ 데이터 전처리 │
└──────┬───────┘
       │
       ▼
┌──────────────┐     ┌───────────────────┐
│ 데이터 검증   │────▶│ 검증 실패 → 알림   │
└──────┬───────┘     └───────────────────┘
       │ (통과)
       ▼
┌──────────────┐
│ 모델 학습     │  ← LoRA Fine-Tuning (시뮬레이션)
│ (Train)      │
└──────┬───────┘
       │
       ▼
┌──────────────┐     ┌───────────────────┐
│ 모델 평가     │────▶│ F1 < 0.80 → 중단 │
│ (Evaluate)   │     └───────────────────┘
└──────┬───────┘
       │ (F1 >= 0.80)
       ▼
┌──────────────┐
│ 모델 등록     │  ← MLflow Model Registry
│ (Register)   │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ A/B 테스트    │  ← 카나리 배포 (10% 트래픽)
└──────┬───────┘
       │ (통과)
       ▼
┌──────────────┐
│ 프로덕션 배포 │  ← 블루-그린 전환
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ 모니터링      │  ← F1 추이 + 드리프트 감지
└──────────────┘
```

### 10-2. 간단한 파이프라인 실행기 구현

> 📁 **파일 위치**: `pipeline/orchestrator.py`
>
> **이 파일의 역할**: 전체 MLOps 파이프라인(데이터→학습→평가→배포→모니터링)을 자동으로 오케스트레이션합니다.

```python
"""파이프라인 오케스트레이터 — DAG 기반 실행"""
import time
import random
from datetime import datetime


class PipelineStep:
    """파이프라인 단일 단계"""

    def __init__(self, name, func, depends_on=None):
        self.name = name
        self.func = func
        self.depends_on = depends_on or []
        self.status = "pending"
        self.result = None
        self.duration = 0

    def run(self, context):
        self.status = "running"
        start = time.time()
        try:
            self.result = self.func(context)
            self.status = "completed"
        except Exception as e:
            self.status = "failed"
            self.result = str(e)
        self.duration = round(time.time() - start, 2)
        return self.status == "completed"


class PipelineOrchestrator:
    """DAG 기반 파이프라인 오케스트레이터"""

    def __init__(self, name):
        self.name = name
        self.steps = {}
        self.execution_order = []
        self.context = {}

    def add_step(self, name, func, depends_on=None):
        """단계 추가"""
        self.steps[name] = PipelineStep(name, func, depends_on)

    def _resolve_order(self):
        """의존성 기반 실행 순서 결정 (위상 정렬)"""
        visited = set()
        order = []

        def visit(name):
            if name in visited:
                return
            visited.add(name)
            step = self.steps[name]
            for dep in step.depends_on:
                visit(dep)
            order.append(name)

        for name in self.steps:
            visit(name)
        self.execution_order = order

    def run(self, initial_context=None):
        """파이프라인 전체 실행"""
        self.context = initial_context or {}
        self._resolve_order()

        print(f"\n{'=' * 60}")
        print(f"파이프라인 실행: {self.name}")
        print(f"시작 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"단계 수: {len(self.execution_order)}")
        print(f"실행 순서: {' → '.join(self.execution_order)}")
        print(f"{'=' * 60}\n")

        for step_name in self.execution_order:
            step = self.steps[step_name]

            # 의존 단계 성공 여부 확인
            deps_ok = all(
                self.steps[dep].status == "completed"
                for dep in step.depends_on
            )
            if not deps_ok:
                step.status = "skipped"
                print(f"  [SKIP] {step_name}: 의존 단계 실패로 건너뜀")
                continue

            print(f"  [....] {step_name} 실행 중...", end="")
            success = step.run(self.context)

            if success:
                print(f"\r  [ OK ] {step_name} ({step.duration}s)")
            else:
                print(f"\r  [FAIL] {step_name}: {step.result}")
                print(f"\n  파이프라인 중단: {step_name} 단계 실패")
                break

        # 결과 요약
        self._print_summary()
        return all(s.status == "completed" for s in self.steps.values())

    def _print_summary(self):
        print(f"\n{'=' * 60}")
        print(f"파이프라인 결과 요약")
        print(f"{'=' * 60}")
        print(f"{'단계':<20} {'상태':<12} {'소요시간'}")
        print("-" * 45)
        for name in self.execution_order:
            step = self.steps[name]
            print(f"{name:<20} {step.status:<12} {step.duration}s")

        completed = sum(1 for s in self.steps.values() if s.status == "completed")
        total = len(self.steps)
        print(f"\n완료: {completed}/{total} 단계")


# ─── 파이프라인 단계 함수 정의 ───

def step_data_collect(ctx):
    """데이터 수집"""
    ctx["raw_data_count"] = random.randint(500, 2000)
    return f"수집 완료: {ctx['raw_data_count']}건"

def step_data_preprocess(ctx):
    """데이터 전처리"""
    removed = int(ctx["raw_data_count"] * random.uniform(0.02, 0.10))
    ctx["processed_count"] = ctx["raw_data_count"] - removed
    return f"전처리 완료: {ctx['processed_count']}건 (제거: {removed}건)"

def step_data_validate(ctx):
    """데이터 검증"""
    if ctx["processed_count"] < 100:
        raise ValueError(f"데이터 부족: {ctx['processed_count']}건 < 100건")
    ctx["data_version"] = "v1.0"
    return "검증 통과"

def step_train(ctx):
    """모델 학습 (시뮬레이션)"""
    ctx["train_loss"] = round(random.uniform(0.2, 0.5), 4)
    time.sleep(0.1)  # 학습 시뮬레이션
    return f"학습 완료: loss={ctx['train_loss']}"

def step_evaluate(ctx):
    """모델 평가"""
    ctx["qwk"] = round(random.uniform(0.82, 0.95), 4)
    if ctx["qwk"] < 0.80:
        raise ValueError(f"F1 기준 미달: {ctx['qwk']} < 0.80")
    return f"평가 완료: F1={ctx['qwk']}"

def step_register(ctx):
    """모델 등록"""
    ctx["model_version"] = "v2.0"
    return f"모델 등록: v2.0 (F1={ctx['qwk']})"

def step_ab_test(ctx):
    """A/B 테스트"""
    ctx["ab_result"] = "B wins" if ctx["qwk"] > 0.85 else "No difference"
    return f"A/B 테스트: {ctx['ab_result']}"

def step_deploy(ctx):
    """프로덕션 배포"""
    ctx["deployed"] = True
    return f"배포 완료: v2.0 (블루-그린)"

def step_monitor(ctx):
    """모니터링 설정"""
    return "모니터링 활성화: F1 추적 + 드리프트 감지"


# ─── 파이프라인 구성 및 실행 ───

pipeline = PipelineOrchestrator("카테고리A분류 모델 MLOps 파이프라인")

pipeline.add_step("데이터수집", step_data_collect)
pipeline.add_step("데이터전처리", step_data_preprocess, depends_on=["데이터수집"])
pipeline.add_step("데이터검증", step_data_validate, depends_on=["데이터전처리"])
pipeline.add_step("모델학습", step_train, depends_on=["데이터검증"])
pipeline.add_step("모델평가", step_evaluate, depends_on=["모델학습"])
pipeline.add_step("모델등록", step_register, depends_on=["모델평가"])
pipeline.add_step("AB테스트", step_ab_test, depends_on=["모델등록"])
pipeline.add_step("프로덕션배포", step_deploy, depends_on=["AB테스트"])
pipeline.add_step("모니터링", step_monitor, depends_on=["프로덕션배포"])

# 실행
success = pipeline.run(initial_context={"category": "카테고리A"})
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python pipeline/orchestrator.py
```

### 10-3. 5카테고리 병렬 파이프라인

> 📁 **파일 위치**: `pipeline/parallel_pipeline.py`
>
> **이 파일의 역할**: 전체 MLOps 파이프라인(데이터→학습→평가→배포→모니터링)을 자동으로 오케스트레이션합니다.

```python
"""5카테고리 병렬 파이프라인 시뮬레이션"""
import random
from datetime import datetime


def run_category_pipeline(subject):
    """카테고리별 간이 파이프라인"""
    steps = ["수집", "전처리", "검증", "학습", "평가", "등록", "배포"]
    results = {}
    failed = False

    for step in steps:
        if failed:
            results[step] = "SKIP"
            continue

        # 각 단계 95% 확률 성공
        if random.random() > 0.05:
            results[step] = "OK"
        else:
            results[step] = "FAIL"
            failed = True

    qwk = round(random.uniform(0.82, 0.95), 4) if not failed else 0.0
    return {"category": category, "steps": results, "f1": f1, "success": not failed}


print("=" * 70)
print("5카테고리 병렬 파이프라인 실행")
print(f"시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

CATEGORIES = ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"]
all_results = []

for category in CATEGORIES:
    result = run_category_pipeline(subject)
    all_results.append(result)

# 결과 테이블
print(f"\n{'카테고리':<6}", end="")
steps = ["수집", "전처리", "검증", "학습", "평가", "등록", "배포"]
for s in steps:
    print(f"{s:<6}", end="")
print(f"{'F1':<8} {'결과'}")
print("-" * 70)

for r in all_results:
    print(f"{r['category']:<6}", end="")
    for s in steps:
        status = r["steps"][s]
        print(f"{status:<6}", end="")
    qwk_str = f"{r['f1']:.4f}" if r["success"] else "N/A"
    result_str = "성공" if r["success"] else "실패"
    print(f"{qwk_str:<8} {result_str}")

success_count = sum(1 for r in all_results if r["success"])
print(f"\n성공: {success_count}/{len(CATEGORIES)} 카테고리")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python pipeline/parallel_pipeline.py
```

---

## 11. 프로덕션 확장 비교표

### MLflow 로컬 vs 프로덕션 도구 비교

| 구분 | 연습 (현재) | 프로덕션 확장 |
|------|----------------|-----------|
| **실험 추적** | MLflow 로컬 (파일 기반) | MLflow 서버 (PostgreSQL + S3) |
| **모델 레지스트리** | MLflow 로컬 레지스트리 | MLflow + Harbor (컨테이너 레지스트리) |
| **파이프라인 오케스트레이션** | Python 스크립트 (커스텀) | Kubeflow Pipelines 또는 Apache Airflow |
| **모델 서빙** | 시뮬레이션 | vLLM(브이엘엘엠) + Kubernetes(쿠버네티스) + Triton |
| **GPU 관리** | 불필요 (시뮬레이션) | A100/RTX 4090 GPU 클러스터 (SLURM/K8s) |
| **데이터 버전 관리** | JSON 파일 해시 | DVC (Data Version Control) + S3 |
| **CI/CD** | Python 시뮬레이션 | GitLab CI/CD 또는 Jenkins |
| **모니터링** | 로컬 스크립트 | Prometheus + Grafana + 커스텀 대시보드 |
| **A/B 테스트** | 로컬 시뮬레이션 | Istio 서비스 메시 (트래픽 분배) |
| **배포 전략** | 개념 학습 | 블루-그린/카나리 (Kubernetes) |
| **보안/인증** | 없음 | RBAC + API(에이피아이, Application Programming Interface) Key 관리 |
| **확장성** | 단일 PC | 멀티노드 분산 학습 |

### 연습 → 프로덕션 전환 체크리스트

> 📁 **파일 위치**: `transition_checklist.py`
>
> **이 파일의 역할**: 연습 환경에서 프로덕션 환경으로의 전환 준비 상태를 점검하는 체크리스트를 제공합니다.

```python
"""연습 → 프로덕션 전환 준비도 체크리스트"""

TRANSITION_CHECKLIST = [
    {
        "category": "실험 추적",
        "poc_item": "MLflow 로컬 실험 기록",
        "production_item": "MLflow 서버 + DB 연동",
        "effort": "중",
        "notes": "PostgreSQL + S3 아티팩트 저장소 구성",
    },
    {
        "category": "모델 레지스트리",
        "poc_item": "JSON 파일 기반 레지스트리",
        "production_item": "MLflow Model Registry + 승인 워크플로",
        "effort": "중",
        "notes": "CI/CD 통합, 자동 스테이지 전환",
    },
    {
        "category": "데이터 파이프라인",
        "poc_item": "Python 스크립트",
        "production_item": "Airflow DAG 또는 Kubeflow Pipeline",
        "effort": "상",
        "notes": "스케줄링, 재시도, 알림 기능 추가",
    },
    {
        "category": "모델 서빙",
        "poc_item": "시뮬레이션",
        "production_item": "vLLM + Kubernetes 배포",
        "effort": "상",
        "notes": "A100/RTX 4090 GPU 서버, 오토스케일링 설정",
    },
    {
        "category": "모니터링",
        "poc_item": "로컬 드리프트 감지",
        "production_item": "Prometheus + Grafana 대시보드",
        "effort": "중",
        "notes": "실시간 F1 추적, 알림 설정",
    },
    {
        "category": "CI/CD",
        "poc_item": "Python 시뮬레이션",
        "production_item": "GitLab CI/CD 파이프라인",
        "effort": "중",
        "notes": "자동 테스트, 빌드, 배포",
    },
    {
        "category": "배포 전략",
        "poc_item": "개념 학습",
        "production_item": "Kubernetes 블루-그린/카나리",
        "effort": "상",
        "notes": "Istio 서비스 메시 구성",
    },
    {
        "category": "보안",
        "poc_item": "없음",
        "production_item": "RBAC + API 키 + 감사 로그",
        "effort": "중",
        "notes": "보안 기준 준수",
    },
]

print("=== 연습 → 프로덕션 전환 체크리스트 ===\n")
print(f"{'카테고리':<15} {'연습':<25} {'프로덕션':<30} {'난이도':<5}")
print("-" * 80)
for item in TRANSITION_CHECKLIST:
    print(f"{item['category']:<15} {item['poc_item']:<25} "
          f"{item['production_item']:<30} {item['effort']:<5}")
    print(f"{'':>15} 비고: {item['notes']}")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python transition_checklist.py
```

---

## 12. 연습 체크리스트

### 단계별 완료 확인

> 📁 **파일 위치**: `exercise_checklist.py`
>
> **이 파일의 역할**: MLOps 파이프라인 연습 과정의 전체 진행 상황을 추적하는 체크리스트를 제공합니다.

```python
"""MLOps 파이프라인 연습 체크리스트"""

CHECKLIST = [
    ("환경 설정", [
        "MLflow 설치 확인 (pip install mlflow)",
        "프로젝트 디렉토리 구조 생성",
        "MLflow 로컬 모드 동작 확인",
    ]),
    ("실험 추적", [
        "기본 실험 기록 (하이퍼파라미터 + F1)",
        "LoRA 하이퍼파라미터 그리드 비교",
        "에포크별 F1 추적",
        "MLflow UI 실행 및 결과 확인 (mlflow ui)",
    ]),
    ("모델 레지스트리", [
        "카테고리별 모델 등록",
        "스테이지 전환 (Staging → Production)",
        "모델 메타데이터 (모델 카드) 생성",
    ]),
    ("데이터 파이프라인", [
        "수집 → 전처리 → 검증 파이프라인 실행",
        "데이터 버전 관리 개념 이해",
        "데이터 품질 검증 체크리스트 실행",
    ]),
    ("모델 배포", [
        "CI/CD 파이프라인 시뮬레이션 실행",
        "배포 스크립트 시뮬레이션 실행",
        "블루-그린 배포 개념 이해",
        "카나리 배포 개념 이해",
    ]),
    ("A/B 테스트", [
        "모델 A vs B 비교 테스트 실행",
        "t-검정 결과 해석",
        "트래픽 분배 시뮬레이션 실행",
    ]),
    ("모니터링", [
        "성능 드리프트 감지 실행",
        "F1 추이 차트 생성",
        "자동 재학습 트리거 조건 설정 및 테스트",
    ]),
    ("모델 엔진 버전 관리", [
        "프롬프트 + LoRA + 데이터 버전 조합 관리",
        "엔진 활성화/비활성화",
        "롤백 시나리오 실행",
    ]),
    ("파이프라인 오케스트레이션", [
        "DAG 구조 이해",
        "파이프라인 오케스트레이터 실행",
        "5카테고리 병렬 파이프라인 실행",
    ]),
    ("프로덕션 확장", [
        "MLflow 로컬 vs Kubeflow/Airflow 비교 이해",
        "전환 체크리스트 검토",
    ]),
]

print("=" * 60)
print("MLOps 파이프라인 연습 체크리스트")
print("=" * 60)

total = 0
for section_name, items in CHECKLIST:
    print(f"\n[ ] {section_name}")
    for item in items:
        print(f"    [ ] {item}")
        total += 1

print(f"\n총 {total}개 항목")
print("완료 시 [ ] → [x]로 변경하세요.")
```

✅ **실행**:

```bash
cd ~/projects/mlops_practice
python exercise_checklist.py
```

### 학습 경로 요약

```
1일차: 환경 설정 + 실험 추적 (섹션 2~3)
       → MLflow 설치, 실험 기록, 하이퍼파라미터 비교

2일차: 모델 레지스트리 + 데이터 파이프라인 (섹션 4~5)
       → 버전 관리, 데이터 전처리/검증

3일차: 배포 파이프라인 + A/B 테스트 (섹션 6~7)
       → CI/CD, 블루-그린, 카나리, A/B 테스트

4일차: 모니터링 + 모델 엔진 버전 관리 (섹션 8~9)
       → 드리프트 감지, 롤백 시나리오

5일차: 오케스트레이션 + 프로덕션 확장 (섹션 10~11)
       → 전체 파이프라인 실행, 확장 계획 검토
```

---

## 참고: MLflow UI 실행 방법

```bash
# 로컬 MLflow UI 실행
cd ~/projects/mlops_practice
mlflow ui --port 5000

# 브라우저에서 접속
# http://localhost:5000
```

> **기대 출력**:
> ```
> [2026-03-11 09:00:00 +0900] [INFO] Starting gunicorn 21.x.x
> [2026-03-11 09:00:00 +0900] [INFO] Listening at: http://127.0.0.1:5000
> [2026-03-11 09:00:00 +0900] [INFO] Using worker: sync
> ```
> 위 메시지가 출력되면 브라우저에서 `http://localhost:5000`에 접속하여 실험 결과를 확인할 수 있습니다.
> 종료하려면 터미널에서 `Ctrl+C`를 누르세요.

MLflow UI에서 확인 가능한 항목:
- **Experiments**: 실험 목록, 하이퍼파라미터 비교
- **Runs**: 개별 실행 상세 (파라미터, 메트릭, 아티팩트)
- **Charts**: F1 추이 그래프, 파라미터별 산점도
- **Model Registry**: 모델 버전 및 스테이지 관리

---

## 트러블슈팅

| # | 증상 | 원인 | 해결 방법 |
|---|------|------|----------|
| 1 | `pip install mlflow` 실행 시 `ERROR: Could not build wheels for ...` | 빌드 도구 미설치 또는 Python 버전 불일치 | `pip install --upgrade pip setuptools wheel` 실행 후 재시도. Python 3.10 이상인지 `python --version`으로 확인 |
| 2 | `mlflow ui --port 5000` 실행 시 `Address already in use` (포트 충돌) | 이미 다른 프로세스가 5000번 포트를 사용 중 | `mlflow ui --port 5001` 등 다른 포트 번호 지정. 또는 `lsof -i :5000` (Linux/Mac) / `netstat -ano \| findstr :5000` (Windows)으로 기존 프로세스 확인 후 종료 |
| 3 | `ModuleNotFoundError: No module named 'mlflow'` | 가상 환경이 활성화되지 않았거나, 다른 환경에 설치됨 | `which python` 또는 `where python`으로 현재 Python 경로 확인. 가상 환경 활성화 후 `pip install mlflow` 재실행 |
| 4 | MLflow 실험 기록 시 `mlruns/` 디렉토리에 파일이 생성되지 않음 | `set_tracking_uri()` 경로가 잘못되었거나 쓰기 권한 없음 | `mlflow.set_tracking_uri("mlruns")` 경로 확인. 해당 디렉토리에 쓰기 권한이 있는지 확인. 절대 경로 사용 권장 (`file:///절대경로/mlruns`) |
| 5 | `ImportError: cannot import name 'MlflowClient'` | MLflow 버전이 너무 낮음 | `pip install --upgrade mlflow`로 최신 버전 설치. `from mlflow.tracking import MlflowClient` 구문이 MLflow 1.x 이상 필요 |
| 6 | 파이프라인 실행 시 `KeyError` 또는 `context` 관련 오류 | 파이프라인 단계 순서가 잘못되었거나, 이전 단계의 context 값 누락 | `depends_on` 의존성 설정 확인. 각 단계 함수가 `ctx` 딕셔너리에 올바른 키를 추가하는지 확인 |
| 7 | `scipy` 미설치로 A/B 테스트 `t-test` 실행 실패 (`ModuleNotFoundError: No module named 'scipy'`) | scipy 패키지가 기본 설치 목록에 포함되지 않음 | `pip install scipy` 실행 후 재시도 |
| 8 | 모델 레지스트리 JSON 파일이 깨져서 `json.decoder.JSONDecodeError` 발생 | 스크립트가 비정상 종료되어 JSON 파일이 불완전하게 저장됨 | `model_registry.json` 파일 삭제 후 스크립트 재실행. 자동으로 새 레지스트리 파일 생성됨 |
| 9 | `matplotlib` 한글 폰트 깨짐 (네모 박스로 표시) | 시스템에 `Malgun Gothic` 폰트 미설치 (Linux/Mac 환경) | Linux: `sudo apt install fonts-nanum` 후 `matplotlib.rcParams["font.family"] = "NanumGothic"` 변경. Mac: `AppleGothic` 사용 |
| 10 | MLflow UI 접속 시 실험 목록이 비어 있음 | `mlflow ui` 실행 위치와 `set_tracking_uri()` 경로 불일치 | `mlflow ui` 명령을 `mlruns/` 폴더가 있는 디렉토리에서 실행하거나, `mlflow ui --backend-store-uri ./mlruns` 옵션으로 경로 명시 |

---

참고 모델: Llama 3.1-8B-Instruct, 작성일: 2026-03-11
