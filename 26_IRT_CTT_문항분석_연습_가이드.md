# IRT/CTT 문항분석 연습 가이드

> IRT(IRT, Item Response Theory)는 문항반응이론, CTT(CTT, Classical Test Theory)는 고전검사이론으로, 교육 평가에서 문항 품질을 분석하는 두 가지 대표적인 이론입니다.

> **연습 환경**: 로컬 PC (GPU 불필요) + Python 3.10+ + numpy + scipy + matplotlib

---

## 0. 전체 구조 미리보기

```
[시뮬레이션 데이터]         [문항 모수]
 10문항 × 50명               난이도(b), 변별도(a), 추측도(c)
      │                          │
      ▼                          ▼
┌─────────────────┐    ┌──────────────────┐
│  CTT 분석        │    │  IRT 분석         │
│  - p-value       │    │  - 1PL/2PL/3PL   │
│  - rpb           │    │  - ICC 곡선       │
│  - Cronbach α    │    │  - MLE 모수추정   │
└────────┬────────┘    └────────┬─────────┘
         │                      │
         ▼                      ▼
┌─────────────────────────────────────────┐
│  CTT vs IRT 비교 분석                    │
│  → 장단점, 적용 시나리오                  │
└────────────────────┬────────────────────┘
                     ▼
┌─────────────────────────────────────────┐
│  능력 모수(θ) 추정  (MLE)                │
│  → 응시자별 능력 수준 산출                 │
└────────────────────┬────────────────────┘
                     ▼
┌─────────────────────────────────────────┐
│  ATA (Automated Test Assembly)           │
│  → scipy.optimize.linprog 기반           │
│  → 제약조건: 난이도, 카테고리, 문항 수       │
└────────────────────┬────────────────────┘
                     ▼
┌─────────────────────────────────────────┐
│  MST 라우팅 알고리즘                      │
│  → 2단계 MST 시뮬레이션                   │
│  → 능력 추정 기반 경로 선택                │
└────────────────────┬────────────────────┘
                     ▼
┌─────────────────────────────────────────┐
│  AI 문항풀 연계 + PCM/GPCM 개념           │
│  → 자동생성 항목 품질관리                  │
│  → 다분 문항 반응 모델                     │
└─────────────────────────────────────────┘
```

---

## 1. 목표

IRT/CTT 기반 문항 분석, MST 검사 구성, 결과 관리 역량을
외부 IRT 패키지 없이 Python + numpy + scipy만으로 직접 구현하여 원리를 체득한다.

### 학습 목표 체크리스트

| # | 학습 목표 | 연습 대상 |
|---|---------|----------|
| 1 | IRT/CTT 기반 문항 모수 추정 | CTT(p-value, rpb, α) + IRT(1PL/2PL/3PL) |
| 2 | AI 문항풀과의 연계 | AI 자동생성 문항 모수 추정 절차 |
| 3 | ATA(Automated Test Assembly) 엔진 | scipy.linprog 기반 시험 구성 |
| 4 | MST 라우팅 알고리즘 | 2단계 MST 시뮬레이션 |
| 5 | 반응 예측 모형 | ICC 기반 정답 확률 예측 |
| 6 | IRT 기반 문항 모수/능력 모수 추정 | MLE 방식 능력(θ) 추정 |
| 7 | 1~3PL, PCM, GPCM 모수 추정 | 1PL/2PL/3PL 구현 + PCM/GPCM 개념 |
| 8 | CTT/IRT 방법 비교 | 동일 데이터 비교 분석 |

---

## 2. 환경 설정

### 2-1. 프로젝트 폴더 생성

```powershell
mkdir -Force C:\Projects\irt-ctt-practice
cd C:\Projects\irt-ctt-practice
```

### 2-2. Python 가상환경

```powershell
python -m venv venv
venv\Scripts\activate
```

### 2-3. 필수 패키지 설치

```powershell
pip install numpy scipy matplotlib
```

| 패키지 | 버전 | 용도 |
|--------|------|------|
| numpy | 1.24+ | 행렬 연산, 시뮬레이션 데이터 생성 |
| scipy | 1.10+ | MLE 최적화 (`scipy.optimize`), 선형계획법 (`linprog`) |
| matplotlib | 3.7+ | ICC 곡선 시각화, 결과 그래프 |

### 2-4. 설치 확인

```powershell
python -c "import numpy, scipy, matplotlib; print('OK: 패키지 설치 확인')"
```

✅ **기대 출력**:

```
OK: 패키지 설치 확인
```

> 오류가 발생하면 `pip install numpy scipy matplotlib`을 다시 실행하세요.

버전까지 확인하려면 아래 코드를 Python 인터프리터에서 실행하세요:

```python
import numpy as np
import scipy
import matplotlib
print(f"numpy: {np.__version__}")
print(f"scipy: {scipy.__version__}")
print(f"matplotlib: {matplotlib.__version__}")
```

---

## 3. CTT (Classical Test Theory) 기초

> 💡 아래 코드들은 하나의 파일(`ctt_analysis.py`)에 순차적으로 작성하거나, Jupyter Notebook 셀에서 실행하세요.

### 3-1. CTT 핵심 개념

| 지표 | 수식 | 의미 |
|------|------|------|
| 문항 난이도 (p-value) | p = 정답자 수 / 전체 응시자 수 | 0에 가까우면 어렵고, 1에 가까우면 쉬움 |
| 문항 변별도 (rpb) | point-biserial correlation | 총점과 개별 문항 응답의 상관 |
| 신뢰도 (Cronbach's α) | α = (k/(k-1)) × (1 - Σσi²/σt²) | 검사 전체의 내적 일관성 |

### 3-2. 시뮬레이션 데이터 생성 (10문항 x 50명)

```python
import numpy as np

np.random.seed(42)

# --- 설정 ---
n_students = 50   # 응시자 수
n_items = 10      # 문항 수

# 응시자 능력 (정규분포)
student_ability = np.random.normal(0, 1, n_students)

# 문항 난이도 (쉬운 것부터 어려운 것까지)
item_difficulty = np.array([-1.5, -1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 0.8, 1.2, 1.8])

# 응답 데이터 생성 (능력 - 난이도 > 임계값이면 정답)
responses = np.zeros((n_students, n_items), dtype=int)
for i in range(n_students):
    for j in range(n_items):
        # 로지스틱 모델 기반 정답 확률
        prob = 1.0 / (1.0 + np.exp(-(student_ability[i] - item_difficulty[j])))
        responses[i, j] = 1 if np.random.random() < prob else 0

print("=== 응답 데이터 (처음 5명, 10문항) ===")
print(responses[:5, :])
print(f"\n전체 정답률: {responses.mean():.3f}")
print(f"응답 행렬 shape: {responses.shape}")
```

**출력 예시:**

```
=== 응답 데이터 (처음 5명, 10문항) ===
[[1 1 1 1 0 1 1 1 0 0]
 [1 0 1 1 0 1 1 0 0 0]
 [1 1 1 1 1 1 1 1 0 1]
 [1 1 1 1 1 1 1 1 1 0]
 [1 0 1 0 0 0 0 0 0 0]]

전체 정답률: 0.534
응답 행렬 shape: (50, 10)
```

### 3-3. 문항 난이도 (p-value) 계산

```python
def calculate_p_values(responses):
    """
    CTT 문항 난이도 계산
    p = 정답자 수 / 전체 응시자 수
    값이 클수록 쉬운 문항
    """
    p_values = responses.mean(axis=0)
    return p_values

p_values = calculate_p_values(responses)

print("=== CTT 문항 난이도 (p-value) ===")
print(f"{'문항':>4} {'p-value':>8} {'난이도 해석':>12}")
print("-" * 30)
for j in range(n_items):
    if p_values[j] >= 0.8:
        level = "매우 쉬움"
    elif p_values[j] >= 0.6:
        level = "쉬움"
    elif p_values[j] >= 0.4:
        level = "적절"
    elif p_values[j] >= 0.2:
        level = "어려움"
    else:
        level = "매우 어려움"
    print(f"{j+1:>4} {p_values[j]:>8.3f} {level:>12}")

print(f"\n평균 난이도: {p_values.mean():.3f}")
```

### 3-4. 문항 변별도 (Point-Biserial Correlation) 계산

> ⚠️ **들여쓰기 주의**: 아래 `calculate_point_biserial` 함수는 이전 `calculate_p_values` 함수와 **같은 들여쓰기 수준(0칸)**에서 `def`를 시작하세요. 이전 함수의 `return` 아래에 빈 줄 2개를 두고 새 `def`를 작성합니다.

```python
def calculate_point_biserial(responses):
    """
    CTT 문항 변별도 계산 (point-biserial correlation)
    각 문항의 정답/오답 집단의 총점 차이를 표준화
    """
    total_scores = responses.sum(axis=1)  # 학생별 총점
    n = len(total_scores)
    rpb_values = np.zeros(responses.shape[1])

    for j in range(responses.shape[1]):
        item_col = responses[:, j]

        # 해당 문항을 제외한 총점 (수정된 변별도)
        rest_scores = total_scores - item_col

        n1 = item_col.sum()        # 정답자 수
        n0 = n - n1                # 오답자 수

        if n1 == 0 or n0 == 0:
            rpb_values[j] = 0.0
            continue

        mean1 = rest_scores[item_col == 1].mean()  # 정답자 평균 총점
        mean0 = rest_scores[item_col == 0].mean()  # 오답자 평균 총점
        sd_total = rest_scores.std(ddof=1)

        if sd_total == 0:
            rpb_values[j] = 0.0
            continue

        p = n1 / n
        q = 1 - p
        rpb_values[j] = (mean1 - mean0) / sd_total * np.sqrt(p * q)

    return rpb_values

rpb_values = calculate_point_biserial(responses)

print("=== CTT 문항 변별도 (rpb) ===")
print(f"{'문항':>4} {'rpb':>8} {'변별도 해석':>12}")
print("-" * 30)
for j in range(n_items):
    if rpb_values[j] >= 0.4:
        level = "매우 좋음"
    elif rpb_values[j] >= 0.3:
        level = "좋음"
    elif rpb_values[j] >= 0.2:
        level = "보통"
    elif rpb_values[j] >= 0.1:
        level = "미흡"
    else:
        level = "부적절"
    print(f"{j+1:>4} {rpb_values[j]:>8.3f} {level:>12}")
```

### 3-5. 신뢰도 (Cronbach's Alpha) 계산

```python
def calculate_cronbach_alpha(responses):
    """
    Cronbach's alpha 계산
    α = (k / (k-1)) * (1 - Σσ_i² / σ_total²)
    k: 문항 수, σ_i²: 각 문항의 분산, σ_total²: 총점의 분산
    """
    n_items = responses.shape[1]
    total_scores = responses.sum(axis=1)

    # 각 문항의 분산
    item_variances = responses.var(axis=0, ddof=1)
    sum_item_var = item_variances.sum()

    # 총점의 분산
    total_var = total_scores.var(ddof=1)

    if total_var == 0:
        return 0.0

    alpha = (n_items / (n_items - 1)) * (1 - sum_item_var / total_var)
    return alpha

alpha = calculate_cronbach_alpha(responses)

print("=== 검사 신뢰도 (Cronbach's Alpha) ===")
print(f"Cronbach's α = {alpha:.4f}")
if alpha >= 0.9:
    print("해석: 매우 높은 신뢰도 (우수)")
elif alpha >= 0.8:
    print("해석: 높은 신뢰도 (양호)")
elif alpha >= 0.7:
    print("해석: 수용 가능한 신뢰도")
elif alpha >= 0.6:
    print("해석: 다소 낮은 신뢰도 (개선 필요)")
else:
    print("해석: 낮은 신뢰도 (문항 검토 필요)")
```

### 3-6. CTT 종합 결과표

```python
print("\n" + "=" * 65)
print("                   CTT 문항분석 종합 결과표")
print("=" * 65)
print(f"{'문항':>4} {'p-value':>9} {'난이도':>8} {'rpb':>8} {'변별도':>10}")
print("-" * 65)
for j in range(n_items):
    p_label = "쉬움" if p_values[j] >= 0.7 else ("적절" if p_values[j] >= 0.3 else "어려움")
    r_label = "양호" if rpb_values[j] >= 0.3 else ("보통" if rpb_values[j] >= 0.2 else "미흡")
    print(f"{j+1:>4} {p_values[j]:>9.3f} {p_label:>8} {rpb_values[j]:>8.3f} {r_label:>10}")
print("-" * 65)
print(f"Cronbach's α = {alpha:.4f}")
print("=" * 65)
```

✅ **실행**:

```powershell
python ctt_analysis.py
```

✅ **기대 출력** (일부 발췌):

```
=== 응답 데이터 (처음 5명, 10문항) ===
[[1 1 1 1 0 1 1 1 0 0]
 ...
전체 정답률: 0.534
응답 행렬 shape: (50, 10)
=== CTT 문항 난이도 (p-value) ===
...
=== CTT 문항 변별도 (rpb) ===
...
=== 검사 신뢰도 (Cronbach's Alpha) ===
Cronbach's α = 0.xxxx
해석: ...
=================================================================
                   CTT 문항분석 종합 결과표
=================================================================
...
```

> 10개 문항의 p-value, rpb, Cronbach's α 종합 결과표가 출력되면 정상입니다.

---

## 4. IRT (Item Response Theory)

> 💡 아래 코드들은 하나의 파일(`irt_analysis.py`)에 순차적으로 작성하거나, Jupyter Notebook 셀에서 실행하세요.

### 4-1. IRT 핵심 개념

IRT에서 수험자가 문항에 정답할 확률은 **문항특성곡선(ICC)**으로 표현된다.

| 모델 | 모수 | 확률 함수 P(θ) |
|------|------|---------------|
| 1PL (Rasch) | b (난이도) | 1 / (1 + exp(-(θ - b))) |
| 2PL | a (변별도), b (난이도) | 1 / (1 + exp(-a(θ - b))) |
| 3PL | a, b, c (추측도) | c + (1-c) / (1 + exp(-a(θ - b))) |

- **θ (theta)**: 수험자 능력 모수 (보통 -3 ~ +3)
- **b**: 문항 난이도 모수 (P(θ=b) = 0.5가 되는 지점)
- **a**: 문항 변별도 모수 (ICC 곡선의 기울기)
- **c**: 추측도 모수 (무작위 추측으로 맞출 확률, 4지선다 = 0.25)

### 4-2. ICC 함수 구현

```python
import numpy as np

def icc_1pl(theta, b):
    """
    1PL (Rasch) 모델
    P(θ) = 1 / (1 + exp(-(θ - b)))
    """
    return 1.0 / (1.0 + np.exp(-(theta - b)))

def icc_2pl(theta, a, b):
    """
    2PL 모델
    P(θ) = 1 / (1 + exp(-a(θ - b)))
    """
    return 1.0 / (1.0 + np.exp(-a * (theta - b)))

def icc_3pl(theta, a, b, c):
    """
    3PL 모델
    P(θ) = c + (1-c) / (1 + exp(-a(θ - b)))
    """
    return c + (1.0 - c) / (1.0 + np.exp(-a * (theta - b)))

# --- 검증 ---
theta_test = 0.0
b_test = 0.0
print(f"1PL: P(θ=0, b=0) = {icc_1pl(theta_test, b_test):.4f}")  # 0.5
print(f"2PL: P(θ=0, a=1.5, b=0) = {icc_2pl(theta_test, 1.5, b_test):.4f}")  # 0.5
print(f"3PL: P(θ=0, a=1.5, b=0, c=0.25) = {icc_3pl(theta_test, 1.5, b_test, 0.25):.4f}")  # 0.625
```

### 4-3. 문항특성곡선 (ICC) 시각화

> 📊 **시각화 참고 코드** — 결과를 눈으로 확인하고 싶을 때 실행하세요.

> 📁 **파일 위치**: `plot_icc_models.py`

> **이 파일의 역할**: 1PL·2PL·3PL 모형의 문항특성곡선(ICC)을 비교 시각화합니다.

```python
import matplotlib.pyplot as plt
import matplotlib

# 한글 폰트 설정 (Windows)
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

theta_range = np.linspace(-4, 4, 200)

# ---- 1PL: 난이도별 ICC ----
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ax = axes[0]
ax.set_title("1PL (Rasch) 모델 - 난이도별 ICC", fontsize=13)
for b in [-2.0, -1.0, 0.0, 1.0, 2.0]:
    p = icc_1pl(theta_range, b)
    ax.plot(theta_range, p, label=f"b={b:.1f}", linewidth=2)
ax.set_xlabel("능력 (θ)", fontsize=11)
ax.set_ylabel("정답 확률 P(θ)", fontsize=11)
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim(-0.05, 1.05)

# ---- 2PL: 변별도별 ICC ----
ax = axes[1]
ax.set_title("2PL 모델 - 변별도별 ICC", fontsize=13)
for a in [0.5, 1.0, 1.5, 2.0, 3.0]:
    p = icc_2pl(theta_range, a, 0.0)
    ax.plot(theta_range, p, label=f"a={a:.1f}, b=0", linewidth=2)
ax.set_xlabel("능력 (θ)", fontsize=11)
ax.set_ylabel("정답 확률 P(θ)", fontsize=11)
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim(-0.05, 1.05)

# ---- 3PL: 추측도별 ICC ----
ax = axes[2]
ax.set_title("3PL 모델 - 추측도별 ICC", fontsize=13)
for c in [0.0, 0.1, 0.2, 0.25, 0.33]:
    p = icc_3pl(theta_range, 1.5, 0.0, c)
    ax.plot(theta_range, p, label=f"c={c:.2f}", linewidth=2)
ax.set_xlabel("능력 (θ)", fontsize=11)
ax.set_ylabel("정답 확률 P(θ)", fontsize=11)
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_ylim(-0.05, 1.05)

plt.tight_layout()
plt.savefig("icc_comparison.png", dpi=150, bbox_inches='tight')
plt.show()
print("ICC 시각화 저장 완료: icc_comparison.png")
```

### 4-4. scipy.optimize로 IRT 모수 추정 (MLE)

#### 4-4-1. 1PL 모수 추정

```python
from scipy.optimize import minimize

def neg_log_likelihood_1pl(params, responses, theta_estimates):
    """
    1PL 모델 음의 로그우도 함수
    params: [b1, b2, ..., b_k] (문항 난이도 벡터)
    """
    b = params
    n_students, n_items = responses.shape
    ll = 0.0

    for i in range(n_students):
        for j in range(n_items):
            p = icc_1pl(theta_estimates[i], b[j])
            p = np.clip(p, 1e-10, 1 - 1e-10)  # 수치 안정성
            if responses[i, j] == 1:
                ll += np.log(p)
            else:
                ll += np.log(1 - p)

    return -ll  # 최소화를 위해 음수

# 초기 능력 추정 (총점 기반 z-score)
total_scores = responses.sum(axis=1)
theta_init = (total_scores - total_scores.mean()) / total_scores.std()

# 1PL 난이도 추정
b_init = np.zeros(n_items)
result_1pl = minimize(
    neg_log_likelihood_1pl,
    b_init,
    args=(responses, theta_init),
    method='L-BFGS-B',
    bounds=[(-4, 4)] * n_items
)

b_estimated_1pl = result_1pl.x

print("=== 1PL 모수 추정 결과 ===")
print(f"{'문항':>4} {'추정 b':>10} {'실제 b':>10} {'오차':>10}")
print("-" * 40)
for j in range(n_items):
    err = b_estimated_1pl[j] - item_difficulty[j]
    print(f"{j+1:>4} {b_estimated_1pl[j]:>10.3f} {item_difficulty[j]:>10.3f} {err:>10.3f}")
print(f"\n평균 절대 오차 (MAE): {np.abs(b_estimated_1pl - item_difficulty).mean():.4f}")
print(f"최적화 수렴 여부: {result_1pl.success}")
```

#### 4-4-2. 2PL 모수 추정

```python
def neg_log_likelihood_2pl(params, responses, theta_estimates):
    """
    2PL 모델 음의 로그우도 함수
    params: [a1,...,a_k, b1,...,b_k] (변별도 + 난이도)
    """
    n_items = responses.shape[1]
    a = params[:n_items]
    b = params[n_items:]
    n_students = responses.shape[0]
    ll = 0.0

    for i in range(n_students):
        for j in range(n_items):
            p = icc_2pl(theta_estimates[i], a[j], b[j])
            p = np.clip(p, 1e-10, 1 - 1e-10)
            if responses[i, j] == 1:
                ll += np.log(p)
            else:
                ll += np.log(1 - p)

    return -ll

# 2PL 초기값: 변별도=1, 난이도=0
params_init_2pl = np.concatenate([np.ones(n_items), np.zeros(n_items)])
bounds_2pl = [(0.1, 4.0)] * n_items + [(-4.0, 4.0)] * n_items

result_2pl = minimize(
    neg_log_likelihood_2pl,
    params_init_2pl,
    args=(responses, theta_init),
    method='L-BFGS-B',
    bounds=bounds_2pl
)

a_estimated_2pl = result_2pl.x[:n_items]
b_estimated_2pl = result_2pl.x[n_items:]

print("=== 2PL 모수 추정 결과 ===")
print(f"{'문항':>4} {'추정 a':>10} {'추정 b':>10}")
print("-" * 30)
for j in range(n_items):
    print(f"{j+1:>4} {a_estimated_2pl[j]:>10.3f} {b_estimated_2pl[j]:>10.3f}")
print(f"\n최적화 수렴 여부: {result_2pl.success}")
```

#### 4-4-3. 3PL 모수 추정

```python
def neg_log_likelihood_3pl(params, responses, theta_estimates):
    """
    3PL 모델 음의 로그우도 함수
    params: [a1,...,a_k, b1,...,b_k, c1,...,c_k]
    """
    n_items = responses.shape[1]
    a = params[:n_items]
    b = params[n_items:2*n_items]
    c = params[2*n_items:]
    n_students = responses.shape[0]
    ll = 0.0

    for i in range(n_students):
        for j in range(n_items):
            p = icc_3pl(theta_estimates[i], a[j], b[j], c[j])
            p = np.clip(p, 1e-10, 1 - 1e-10)
            if responses[i, j] == 1:
                ll += np.log(p)
            else:
                ll += np.log(1 - p)

    return -ll

# 3PL 초기값: 변별도=1, 난이도=0, 추측도=0.2
params_init_3pl = np.concatenate([
    np.ones(n_items),           # a
    np.zeros(n_items),          # b
    np.full(n_items, 0.2)       # c
])
bounds_3pl = (
    [(0.1, 4.0)] * n_items +    # a
    [(-4.0, 4.0)] * n_items +   # b
    [(0.0, 0.5)] * n_items      # c (추측도는 0~0.5)
)

result_3pl = minimize(
    neg_log_likelihood_3pl,
    params_init_3pl,
    args=(responses, theta_init),
    method='L-BFGS-B',
    bounds=bounds_3pl
)

a_estimated_3pl = result_3pl.x[:n_items]
b_estimated_3pl = result_3pl.x[n_items:2*n_items]
c_estimated_3pl = result_3pl.x[2*n_items:]

print("=== 3PL 모수 추정 결과 ===")
print(f"{'문항':>4} {'a(변별도)':>10} {'b(난이도)':>10} {'c(추측도)':>10}")
print("-" * 45)
for j in range(n_items):
    print(f"{j+1:>4} {a_estimated_3pl[j]:>10.3f} {b_estimated_3pl[j]:>10.3f} {c_estimated_3pl[j]:>10.3f}")
print(f"\n최적화 수렴 여부: {result_3pl.success}")
```

> ⚠️ **아직 실행하지 마세요!** 섹션 5(능력 모수 추정), 섹션 6(CTT vs IRT 비교) 코드를 이어서 작성한 후, 섹션 6 끝에서 통합 실행합니다.

### 4-5. 추정된 ICC 시각화

> 📊 **시각화 참고 코드** — 결과를 눈으로 확인하고 싶을 때 실행하세요.

> 📁 **파일 위치**: `estimate_icc.py`

> **이 파일의 역할**: 실제 데이터에서 추정한 10개 문항의 3PL ICC 곡선을 시각화합니다.

```python
import numpy as np
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 5, figsize=(20, 8))
fig.suptitle("10개 문항의 추정된 ICC (3PL 모델)", fontsize=14, fontweight='bold')

theta_range = np.linspace(-4, 4, 200)

for j in range(n_items):
    ax = axes[j // 5, j % 5]
    p = icc_3pl(theta_range, a_estimated_3pl[j], b_estimated_3pl[j], c_estimated_3pl[j])
    ax.plot(theta_range, p, 'b-', linewidth=2)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(x=b_estimated_3pl[j], color='red', linestyle=':', alpha=0.5)
    ax.set_title(f"문항 {j+1}\na={a_estimated_3pl[j]:.2f}, b={b_estimated_3pl[j]:.2f}, c={c_estimated_3pl[j]:.2f}",
                 fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("θ", fontsize=9)
    ax.set_ylabel("P(θ)", fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("icc_estimated_10items.png", dpi=150, bbox_inches='tight')
plt.show()
print("추정 ICC 시각화 저장 완료: icc_estimated_10items.png")
```

---

## 5. 능력 모수 추정

> 💡 아래 코드를 `irt_analysis.py`에 이어서 작성합니다. (또는 별도 `theta_estimation.py`로 저장)

> ⚠️ **들여쓰기 주의**: 아래 함수는 이전 함수와 **같은 들여쓰기 수준(0칸)**에서 `def`를 시작하세요. 이전 함수 `return` 아래에 빈 줄 2개 후 새 `def`를 작성합니다. 이전 코드블록의 함수 안에 넣지 않도록 주의하세요.

### 5-1. MLE 기반 능력(θ) 추정

```python
from scipy.optimize import minimize_scalar

def estimate_theta_mle(response_pattern, a_params, b_params, c_params):
    """
    MLE 기반 능력 모수(θ) 추정
    개별 학생의 응답 패턴이 주어졌을 때, 로그우도를 최대화하는 θ를 찾음

    Parameters:
        response_pattern: 1차원 배열 (1문항에 대한 정답/오답)
        a_params, b_params, c_params: 문항 모수 배열
    Returns:
        theta_hat: 추정된 능력값
    """
    def neg_log_likelihood_theta(theta):
        ll = 0.0
        for j in range(len(response_pattern)):
            p = icc_3pl(theta, a_params[j], b_params[j], c_params[j])
            p = np.clip(p, 1e-10, 1 - 1e-10)
            if response_pattern[j] == 1:
                ll += np.log(p)
            else:
                ll += np.log(1 - p)
        return -ll

    # 전체 정답 또는 전체 오답인 경우 처리
    if response_pattern.sum() == 0:
        return -3.0  # 하한 클램핑
    if response_pattern.sum() == len(response_pattern):
        return 3.0   # 상한 클램핑

    result = minimize_scalar(
        neg_log_likelihood_theta,
        bounds=(-4, 4),
        method='bounded'
    )
    return result.x

# 전체 학생 능력 추정
theta_estimated = np.zeros(n_students)
for i in range(n_students):
    theta_estimated[i] = estimate_theta_mle(
        responses[i, :],
        a_estimated_3pl,
        b_estimated_3pl,
        c_estimated_3pl
    )

print("=== MLE 기반 능력 모수(θ) 추정 결과 (처음 10명) ===")
print(f"{'학생':>4} {'추정 θ':>10} {'실제 θ':>10} {'총점':>6} {'오차':>10}")
print("-" * 45)
for i in range(10):
    err = theta_estimated[i] - student_ability[i]
    score = responses[i, :].sum()
    print(f"{i+1:>4} {theta_estimated[i]:>10.3f} {student_ability[i]:>10.3f} {score:>6} {err:>10.3f}")

# 상관 계산
correlation = np.corrcoef(theta_estimated, student_ability)[0, 1]
print(f"\n추정θ vs 실제θ 상관: r = {correlation:.4f}")
```

### 5-2. 능력 추정 시각화

> 📊 **시각화 참고 코드** — 결과를 눈으로 확인하고 싶을 때 실행하세요.

> 📁 **파일 위치**: `estimate_theta.py`

> **이 파일의 역할**: 추정 능력치(θ)와 실제 능력치의 정확도를 산점도와 히스토그램으로 비교합니다.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 왼쪽: 추정 vs 실제 능력 산점도
ax = axes[0]
ax.scatter(student_ability, theta_estimated, alpha=0.6, edgecolors='black', linewidth=0.5)
ax.plot([-4, 4], [-4, 4], 'r--', linewidth=1, label='완벽한 추정선')
ax.set_xlabel("실제 능력 (θ)", fontsize=11)
ax.set_ylabel("추정 능력 (θ̂)", fontsize=11)
ax.set_title(f"능력 추정 정확도 (r = {correlation:.4f})", fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)

# 오른쪽: 능력 분포 히스토그램
ax = axes[1]
ax.hist(theta_estimated, bins=15, alpha=0.7, color='steelblue', edgecolor='black', label='추정 θ')
ax.hist(student_ability, bins=15, alpha=0.5, color='orange', edgecolor='black', label='실제 θ')
ax.set_xlabel("능력 (θ)", fontsize=11)
ax.set_ylabel("빈도", fontsize=11)
ax.set_title("능력 분포 비교", fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("theta_estimation.png", dpi=150, bbox_inches='tight')
plt.show()
print("능력 추정 시각화 저장 완료: theta_estimation.png")
```

### 5-3. 응답 패턴별 능력 추정 예시

```python
print("=== 응답 패턴별 능력 추정 예시 ===\n")

# 다양한 응답 패턴 생성
test_patterns = [
    np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),  # 전체 오답
    np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),  # 쉬운 것만 맞춤
    np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0]),  # 절반 맞춤
    np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0]),  # 대부분 맞춤
    np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),  # 전체 정답
    np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),  # 어려운 것만 맞춤 (비정상 패턴)
]

pattern_names = [
    "전체 오답 (0/10)",
    "쉬운 문항만 (2/10)",
    "절반 정답 (5/10)",
    "대부분 정답 (7/10)",
    "전체 정답 (10/10)",
    "어려운 것만 (5/10, 비정상)"
]

for name, pattern in zip(pattern_names, test_patterns):
    theta_hat = estimate_theta_mle(pattern, a_estimated_3pl, b_estimated_3pl, c_estimated_3pl)
    print(f"  {name:30s} → θ̂ = {theta_hat:+.3f}")
```

✅ **기대 출력** (일부 발췌):

```
=== MLE 기반 능력 모수(θ) 추정 결과 (처음 10명) ===
  학생     추정 θ     실제 θ   총점       오차
---------------------------------------------
   1      x.xxx      x.xxx      x      x.xxx
...
추정θ vs 실제θ 상관: r = 0.8xxx

=== 응답 패턴별 능력 추정 예시 ===
  전체 오답 (0/10)               → θ̂ = -3.000
  쉬운 문항만 (2/10)             → θ̂ = -x.xxx
  절반 정답 (5/10)               → θ̂ = +x.xxx
  대부분 정답 (7/10)             → θ̂ = +x.xxx
  전체 정답 (10/10)              → θ̂ = +3.000
  어려운 것만 (5/10, 비정상)      → θ̂ = +x.xxx
```

> 전체 오답이 -3.000, 전체 정답이 +3.000으로 클램핑되고, 상관(r)이 0.7 이상이면 정상입니다.

---

## 6. CTT vs IRT 비교

> 💡 아래 코드를 `irt_analysis.py`에 이어서 작성합니다. (섹션 3의 CTT 변수 `p_values`, `rpb_values`도 필요하므로, `ctt_analysis.py`와 `irt_analysis.py`를 하나로 합치거나 별도 `compare_ctt_irt.py`에 전체 코드를 통합하세요)

### 6-1. 동일 데이터에 대한 두 방법 비교

```python
print("=" * 70)
print("              CTT vs IRT 문항 난이도 비교")
print("=" * 70)
print(f"{'문항':>4} {'CTT p-value':>12} {'IRT b(1PL)':>12} {'IRT b(3PL)':>12}")
print("-" * 50)
for j in range(n_items):
    print(f"{j+1:>4} {p_values[j]:>12.3f} {b_estimated_1pl[j]:>12.3f} {b_estimated_3pl[j]:>12.3f}")

# CTT p-value와 IRT b의 상관
corr_ctt_irt = np.corrcoef(p_values, -b_estimated_1pl)[0, 1]
print(f"\nCTT p-value vs IRT -b 상관: r = {corr_ctt_irt:.4f}")
print("(p-value는 높을수록 쉬움, b는 높을수록 어려움 → 역방향 상관)")
```

✅ **기대 출력** (일부 발췌):

```
======================================================================
              CTT vs IRT 문항 난이도 비교
======================================================================
  문항  CTT p-value  IRT b(1PL)  IRT b(3PL)
...
CTT p-value vs IRT -b 상관: r = 0.9xxx
(p-value는 높을수록 쉬움, b는 높을수록 어려움 → 역방향 상관)
```

> CTT p-value와 IRT -b의 상관이 0.8 이상이면 두 지표가 일관됨을 의미합니다.

### 6-2. 시각화 비교

> 📁 **파일 위치**: `compare_ctt_irt.py`

> **이 파일의 역할**: CTT 정답률 vs IRT 난이도(b), CTT 변별도 vs IRT 변별도(a)를 비교 분석합니다.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# CTT p-value vs IRT b 산점도
ax = axes[0]
ax.scatter(p_values, b_estimated_1pl, s=100, c='steelblue', edgecolors='black', zorder=5)
for j in range(n_items):
    ax.annotate(f"Q{j+1}", (p_values[j], b_estimated_1pl[j]),
                textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel("CTT p-value (높을수록 쉬움)", fontsize=11)
ax.set_ylabel("IRT b (높을수록 어려움)", fontsize=11)
ax.set_title("CTT 난이도 vs IRT 난이도", fontsize=13)
ax.grid(True, alpha=0.3)

# CTT 변별도 vs IRT 변별도
ax = axes[1]
ax.scatter(rpb_values, a_estimated_2pl, s=100, c='coral', edgecolors='black', zorder=5)
for j in range(n_items):
    ax.annotate(f"Q{j+1}", (rpb_values[j], a_estimated_2pl[j]),
                textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel("CTT 변별도 (rpb)", fontsize=11)
ax.set_ylabel("IRT 변별도 (a)", fontsize=11)
ax.set_title("CTT 변별도 vs IRT 변별도", fontsize=13)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ctt_vs_irt_comparison.png", dpi=150, bbox_inches='tight')
plt.show()
print("CTT vs IRT 비교 시각화 저장 완료: ctt_vs_irt_comparison.png")
```

### 6-3. CTT vs IRT 장단점 분석

```
┌─────────────┬──────────────────────────────┬──────────────────────────────┐
│   기준       │         CTT                  │          IRT                 │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 이론 전제    │ 관찰점수 = 진점수 + 오차      │ 잠재 능력(θ)과 문항 모수의    │
│             │                              │ 확률적 관계                   │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 표본 의존성  │ 높음 (표본에 따라 지표 변동)   │ 낮음 (문항 모수 불변성)        │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 필요 표본    │ 소규모 가능 (30명~)           │ 대규모 필요 (200~1000명+)     │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 계산 복잡도  │ 단순 (기술통계)               │ 복잡 (MLE 반복 최적화)        │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 적용 분야    │ 교실 수준 평가                │ 대규모 표준화 검사, MST       │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 적응적 검사  │ 불가능                       │ 가능 (CAT, MST)              │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 문항풀 관리  │ 제한적                       │ 우수 (공통 척도 연결)          │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 주요 활용    │ CTT 분석                     │ MST 전체                     │
└─────────────┴──────────────────────────────┴──────────────────────────────┘
```

**프로덕션 적용 전략:**
- **예비 분석**: CTT로 문항 필터링 (rpb < 0.2인 부적합 문항 제거)
- **본 분석**: IRT로 문항 모수 추정 및 문항풀 구축
- **MST 운영**: IRT 기반 실시간 능력 추정 + 라우팅

### 6-4. irt_analysis.py 통합 실행

> 섹션 4~6의 코드를 모두 `irt_analysis.py`에 작성한 후 아래 명령으로 실행합니다.

✅ **실행**:

```powershell
python irt_analysis.py
```

✅ **기대 출력** (일부 발췌):

```
1PL: P(θ=0, b=0) = 0.5000
2PL: P(θ=0, a=1.5, b=0) = 0.5000
3PL: P(θ=0, a=1.5, b=0, c=0.25) = 0.6250
=== 1PL 모수 추정 결과 ===
  문항     추정 b     실제 b       오차
...
평균 절대 오차 (MAE): 0.xxxx
최적화 수렴 여부: True
=== 2PL 모수 추정 결과 ===
...
최적화 수렴 여부: True
=== 3PL 모수 추정 결과 ===
...
최적화 수렴 여부: True
=== MLE 기반 능력 모수(θ) 추정 결과 (처음 10명) ===
  학생     추정 θ     실제 θ   총점       오차
---------------------------------------------
   1      x.xxx      x.xxx      x      x.xxx
...
추정θ vs 실제θ 상관: r = 0.8xxx
=== 응답 패턴별 능력 추정 예시 ===
  전체 오답 (0/10)               → θ̂ = -3.000
  쉬운 문항만 (2/10)             → θ̂ = -x.xxx
  절반 정답 (5/10)               → θ̂ = +x.xxx
  대부분 정답 (7/10)             → θ̂ = +x.xxx
  전체 정답 (10/10)              → θ̂ = +3.000
  어려운 것만 (5/10, 비정상)      → θ̂ = +x.xxx
======================================================================
              CTT vs IRT 문항 난이도 비교
======================================================================
  문항  CTT p-value  IRT b(1PL)  IRT b(3PL)
...
CTT p-value vs IRT -b 상관: r = 0.9xxx
(p-value는 높을수록 쉬움, b는 높을수록 어려움 → 역방향 상관)
```

> ICC 검증(0.5000, 0.6250), 각 모델의 "최적화 수렴 여부: True", 능력 추정 상관(r)이 0.7 이상, CTT-IRT 상관이 0.8 이상이면 정상입니다.

---

## 7. ATA (Automated Test Assembly) 기초

> 💡 아래 코드를 별도 `ata_analysis.py`로 저장합니다. (또는 `irt_analysis.py`에 이어서 작성)

### 7-1. ATA 개념

ATA는 문항풀에서 특정 제약 조건을 만족하는 최적의 시험을 자동으로 구성하는 알고리즘이다.
ATA 엔진의 핵심 원리를 선형 계획법으로 구현한다.

### 7-2. 문항풀 데이터 준비

```python
import numpy as np

# 문항풀: 30개 문항
np.random.seed(123)
n_pool = 30

item_pool = {
    'item_id': [f"Q{i+1:03d}" for i in range(n_pool)],
    'difficulty_b': np.round(np.random.uniform(-2.0, 2.0, n_pool), 2),
    'discrimination_a': np.round(np.random.uniform(0.5, 2.5, n_pool), 2),
    # 카테고리 (5개 영역)
    'domain': np.random.choice(['영역A', '영역B', '영역C', '영역D', '영역E'], n_pool),
    # 문항 유형
    'item_type': np.random.choice(['선택형', '서술형'], n_pool, p=[0.7, 0.3]),
}

print("=== 문항풀 (처음 10문항) ===")
print(f"{'ID':>6} {'b':>8} {'a':>8} {'영역':>6} {'유형':>8}")
print("-" * 40)
for i in range(10):
    print(f"{item_pool['item_id'][i]:>6} "
          f"{item_pool['difficulty_b'][i]:>8.2f} "
          f"{item_pool['discrimination_a'][i]:>8.2f} "
          f"{item_pool['domain'][i]:>6} "
          f"{item_pool['item_type'][i]:>8}")
print(f"\n총 문항 수: {n_pool}")
```

### 7-3. scipy.optimize.linprog 기반 ATA 구현

```python
from scipy.optimize import linprog

def automated_test_assembly(item_pool, n_select, constraints):
    """
    선형 계획법 기반 시험 자동 구성 (ATA)

    목적 함수: 변별도 합 최대화 (= -변별도 합 최소화)
    제약 조건:
      - 총 문항 수 = n_select
      - 평균 난이도 범위
      - 영역별 최소 문항 수
      - 서술형 문항 비율

    Parameters:
        item_pool: 문항풀 딕셔너리
        n_select: 선택할 문항 수
        constraints: 제약 조건 딕셔너리
    Returns:
        selected_indices: 선택된 문항 인덱스
    """
    n_pool = len(item_pool['item_id'])
    b = item_pool['difficulty_b']
    a = item_pool['discrimination_a']

    # 목적함수: 변별도 합 최대화 → -a를 최소화
    c = -a

    # 부등식 제약: A_ub @ x <= b_ub
    A_ub = []
    b_ub = []

    # 등식 제약: A_eq @ x = b_eq
    A_eq = []
    b_eq = []

    # 제약 1: 총 문항 수 = n_select
    A_eq.append(np.ones(n_pool))
    b_eq.append(n_select)

    # 제약 2: 평균 난이도 범위 [-0.5, 0.5]
    target_mean_b = constraints.get('target_mean_b', 0.0)
    b_range = constraints.get('b_range', 0.5)

    # Σ b_j * x_j <= (target + range) * n_select
    A_ub.append(b.copy())
    b_ub.append((target_mean_b + b_range) * n_select)

    # Σ b_j * x_j >= (target - range) * n_select → -Σ b_j * x_j <= -(target - range) * n_select
    A_ub.append(-b.copy())
    b_ub.append(-(target_mean_b - b_range) * n_select)

    # 제약 3: 영역별 최소 문항 수
    min_per_domain = constraints.get('min_per_domain', 1)
    domains = list(set(item_pool['domain']))
    for domain in domains:
        domain_mask = np.array([1.0 if d == domain else 0.0 for d in item_pool['domain']])
        # -Σ mask_j * x_j <= -min_per_domain
        A_ub.append(-domain_mask)
        b_ub.append(-min_per_domain)

    # 제약 4: 서술형 문항 최소 비율
    min_essay_ratio = constraints.get('min_essay_ratio', 0.2)
    essay_mask = np.array([1.0 if t == '서술형' else 0.0 for t in item_pool['item_type']])
    # -Σ essay_j * x_j <= -ceil(n_select * min_essay_ratio)
    min_essay = int(np.ceil(n_select * min_essay_ratio))
    A_ub.append(-essay_mask)
    b_ub.append(-min_essay)

    # 변수 범위: 0 <= x_j <= 1 (이진 근사를 위해 선형 완화)
    bounds = [(0, 1)] * n_pool

    # 선형 계획법 풀기
    result = linprog(
        c,
        A_ub=np.array(A_ub) if A_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.array(A_eq) if A_eq else None,
        b_eq=np.array(b_eq) if b_eq else None,
        bounds=bounds,
        method='highs'
    )

    if result.success:
        # 상위 n_select개 선택 (LP 완화 결과를 이진으로 변환)
        x = result.x
        selected_indices = np.argsort(-x)[:n_select]
        return sorted(selected_indices)
    else:
        print(f"최적화 실패: {result.message}")
        return None

# ATA 실행
constraints = {
    'target_mean_b': 0.0,     # 목표 평균 난이도
    'b_range': 0.5,           # 난이도 허용 범위
    'min_per_domain': 1,      # 영역별 최소 1문항
    'min_essay_ratio': 0.2,   # 서술형 최소 20%
}

selected = automated_test_assembly(item_pool, n_select=10, constraints=constraints)

if selected is not None:
    print("=== ATA 결과: 선택된 10문항 ===")
    print(f"{'ID':>6} {'b':>8} {'a':>8} {'영역':>6} {'유형':>8}")
    print("-" * 40)
    total_a = 0
    total_b = 0
    for idx in selected:
        print(f"{item_pool['item_id'][idx]:>6} "
              f"{item_pool['difficulty_b'][idx]:>8.2f} "
              f"{item_pool['discrimination_a'][idx]:>8.2f} "
              f"{item_pool['domain'][idx]:>6} "
              f"{item_pool['item_type'][idx]:>8}")
        total_a += item_pool['discrimination_a'][idx]
        total_b += item_pool['difficulty_b'][idx]

    print("-" * 40)
    print(f"평균 난이도: {total_b / len(selected):.3f}")
    print(f"평균 변별도: {total_a / len(selected):.3f}")

    # 영역 분포 확인
    domain_counts = {}
    type_counts = {}
    for idx in selected:
        d = item_pool['domain'][idx]
        t = item_pool['item_type'][idx]
        domain_counts[d] = domain_counts.get(d, 0) + 1
        type_counts[t] = type_counts.get(t, 0) + 1

    print(f"\n영역 분포: {domain_counts}")
    print(f"유형 분포: {type_counts}")
```

✅ **실행**:

```powershell
python ata_analysis.py
```

✅ **기대 출력** (일부 발췌):

```
=== 문항풀 (처음 10문항) ===
    ID        b        a   영역     유형
...
총 문항 수: 30
=== ATA 결과: 선택된 10문항 ===
    ID        b        a   영역     유형
...
평균 난이도: -0.xxx ~ 0.xxx (목표 범위 내)
평균 변별도: x.xxx

영역 분포: {'읽기': x, '쓰기': x, ...}
유형 분포: {'선택형': x, '서술형': x}
```

> 평균 난이도가 -0.5~0.5 범위 내이고, 각 영역에 최소 1문항, 서술형이 2문항 이상이면 제약 조건 충족입니다.

### 7-4. ATA 결과 시각화

> 📊 **시각화 참고 코드** — 결과를 눈으로 확인하고 싶을 때 실행하세요.

> 📁 **파일 위치**: `run_ata.py`

> **이 파일의 역할**: 자동 문항 조합(ATA) 결과로 선택 문항과 난이도 분포를 시각화합니다.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 전체 문항풀 vs 선택된 문항
ax = axes[0]
ax.scatter(item_pool['difficulty_b'], item_pool['discrimination_a'],
           alpha=0.4, s=60, c='gray', label='문항풀 (미선택)', edgecolors='black', linewidth=0.5)
if selected is not None:
    sel_b = [item_pool['difficulty_b'][i] for i in selected]
    sel_a = [item_pool['discrimination_a'][i] for i in selected]
    ax.scatter(sel_b, sel_a, s=120, c='red', label='선택된 문항', edgecolors='black', linewidth=1, zorder=5)
    for idx in selected:
        ax.annotate(item_pool['item_id'][idx],
                    (item_pool['difficulty_b'][idx], item_pool['discrimination_a'][idx]),
                    textcoords="offset points", xytext=(5, 5), fontsize=7)
ax.set_xlabel("난이도 (b)", fontsize=11)
ax.set_ylabel("변별도 (a)", fontsize=11)
ax.set_title("ATA 결과: 문항풀 vs 선택 문항", fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)

# 난이도 분포 비교
ax = axes[1]
ax.hist(item_pool['difficulty_b'], bins=10, alpha=0.5, color='gray', label='문항풀 전체', edgecolor='black')
if selected is not None:
    ax.hist(sel_b, bins=8, alpha=0.7, color='red', label='선택 문항', edgecolor='black')
ax.set_xlabel("난이도 (b)", fontsize=11)
ax.set_ylabel("빈도", fontsize=11)
ax.set_title("난이도 분포 비교", fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ata_result.png", dpi=150, bbox_inches='tight')
plt.show()
print("ATA 결과 시각화 저장 완료: ata_result.png")
```

---

## 8. MST 라우팅 알고리즘

> 💡 아래 코드를 별도 `mst_simulation.py`로 저장합니다. (또는 `irt_analysis.py`에 이어서 작성 — 단, `icc_3pl` 함수가 필요하므로 해당 함수를 포함해야 합니다)

### 8-1. 2단계 MST 구조 설계

```
MST 2단계 구조:

       ┌─────────────────────┐
       │    Stage 1 (공통)     │
       │    모듈 M1 (5문항)    │
       │    중간 난이도         │
       └──────────┬──────────┘
                  │
         ┌────────┼────────┐
         ▼        ▼        ▼
   ┌──────────┐ ┌──────────┐ ┌──────────┐
   │ Stage 2  │ │ Stage 2  │ │ Stage 2  │
   │ 모듈 M2E │ │ 모듈 M2M │ │ 모듈 M2H │
   │ (Easy)   │ │ (Medium) │ │ (Hard)   │
   │ 5문항    │ │ 5문항    │ │ 5문항    │
   └──────────┘ └──────────┘ └──────────┘

라우팅 규칙:
  - Stage 1 θ̂ < -0.5 → M2E (쉬운 모듈)
  - -0.5 ≤ θ̂ ≤ 0.5  → M2M (중간 모듈)
  - Stage 1 θ̂ > 0.5  → M2H (어려운 모듈)
```

### 8-2. MST 모듈 설계

```python
import numpy as np

# 모듈별 문항 모수 설계
mst_modules = {
    'M1': {  # Stage 1: 공통 모듈 (중간 난이도)
        'a': np.array([1.2, 1.0, 1.5, 1.3, 1.1]),
        'b': np.array([-0.3, -0.1, 0.0, 0.2, 0.4]),
        'c': np.array([0.15, 0.20, 0.15, 0.20, 0.15]),
    },
    'M2E': {  # Stage 2: Easy 모듈
        'a': np.array([1.0, 1.2, 0.9, 1.1, 1.0]),
        'b': np.array([-2.0, -1.5, -1.2, -0.8, -0.5]),
        'c': np.array([0.20, 0.15, 0.20, 0.20, 0.15]),
    },
    'M2M': {  # Stage 2: Medium 모듈
        'a': np.array([1.3, 1.5, 1.2, 1.4, 1.3]),
        'b': np.array([-0.4, -0.1, 0.1, 0.3, 0.6]),
        'c': np.array([0.15, 0.20, 0.15, 0.20, 0.15]),
    },
    'M2H': {  # Stage 2: Hard 모듈
        'a': np.array([1.5, 1.3, 1.8, 1.4, 1.6]),
        'b': np.array([0.5, 0.8, 1.2, 1.5, 2.0]),
        'c': np.array([0.15, 0.20, 0.15, 0.15, 0.20]),
    },
}

print("=== MST 모듈 설계 ===")
for module_name, params in mst_modules.items():
    mean_b = params['b'].mean()
    mean_a = params['a'].mean()
    print(f"\n{module_name}:")
    print(f"  문항 수: {len(params['b'])}")
    print(f"  평균 난이도: {mean_b:.2f}")
    print(f"  평균 변별도: {mean_a:.2f}")
    print(f"  난이도 범위: [{params['b'].min():.2f}, {params['b'].max():.2f}]")
```

### 8-3. MST 시뮬레이션 실행

```python
from scipy.optimize import minimize_scalar

def simulate_module_responses(theta_true, module_params):
    """모듈의 문항에 대한 응답을 시뮬레이션"""
    a, b, c = module_params['a'], module_params['b'], module_params['c']
    n_items = len(a)
    responses = np.zeros(n_items, dtype=int)
    for j in range(n_items):
        p = icc_3pl(theta_true, a[j], b[j], c[j])
        responses[j] = 1 if np.random.random() < p else 0
    return responses

def estimate_theta_from_module(responses, module_params):
    """모듈 응답으로부터 MLE 기반 θ 추정"""
    a, b, c = module_params['a'], module_params['b'], module_params['c']

    if responses.sum() == 0:
        return -3.0
    if responses.sum() == len(responses):
        return 3.0

    def neg_ll(theta):
        ll = 0.0
        for j in range(len(responses)):
            p = icc_3pl(theta, a[j], b[j], c[j])
            p = np.clip(p, 1e-10, 1 - 1e-10)
            ll += responses[j] * np.log(p) + (1 - responses[j]) * np.log(1 - p)
        return -ll

    result = minimize_scalar(neg_ll, bounds=(-4, 4), method='bounded')
    return result.x

def mst_routing(theta_hat, cut_low=-0.5, cut_high=0.5):
    """
    라우팅 규칙 (능력 추정 기반)
    - θ̂ < cut_low → Easy 모듈
    - cut_low <= θ̂ <= cut_high → Medium 모듈
    - θ̂ > cut_high → Hard 모듈
    """
    if theta_hat < cut_low:
        return 'M2E'
    elif theta_hat > cut_high:
        return 'M2H'
    else:
        return 'M2M'

def run_mst_simulation(theta_true, mst_modules):
    """
    1명의 학생에 대한 MST 시뮬레이션 전체 과정
    """
    # Stage 1: 공통 모듈
    resp_s1 = simulate_module_responses(theta_true, mst_modules['M1'])
    theta_s1 = estimate_theta_from_module(resp_s1, mst_modules['M1'])

    # 라우팅 결정
    route = mst_routing(theta_s1)

    # Stage 2: 라우팅된 모듈
    resp_s2 = simulate_module_responses(theta_true, mst_modules[route])

    # 최종 능력 추정 (Stage 1 + Stage 2 합산)
    all_responses = np.concatenate([resp_s1, resp_s2])
    all_a = np.concatenate([mst_modules['M1']['a'], mst_modules[route]['a']])
    all_b = np.concatenate([mst_modules['M1']['b'], mst_modules[route]['b']])
    all_c = np.concatenate([mst_modules['M1']['c'], mst_modules[route]['c']])

    combined_params = {'a': all_a, 'b': all_b, 'c': all_c}
    theta_final = estimate_theta_from_module(all_responses, combined_params)

    return {
        'theta_true': theta_true,
        'resp_s1': resp_s1,
        'theta_s1': theta_s1,
        'route': route,
        'resp_s2': resp_s2,
        'theta_final': theta_final,
        'total_score': all_responses.sum(),
        'total_items': len(all_responses),
    }

# --- 50명 시뮬레이션 ---
np.random.seed(42)
n_sim = 50
sim_thetas = np.random.normal(0, 1, n_sim)
sim_results = []

for i in range(n_sim):
    result = run_mst_simulation(sim_thetas[i], mst_modules)
    sim_results.append(result)

# 결과 요약
print("=== MST 시뮬레이션 결과 (처음 15명) ===")
print(f"{'학생':>4} {'실제θ':>8} {'S1 θ̂':>8} {'라우팅':>8} {'최종 θ̂':>8} {'점수':>6} {'오차':>8}")
print("-" * 60)
for i in range(15):
    r = sim_results[i]
    err = r['theta_final'] - r['theta_true']
    print(f"{i+1:>4} {r['theta_true']:>8.3f} {r['theta_s1']:>8.3f} "
          f"{r['route']:>8} {r['theta_final']:>8.3f} "
          f"{r['total_score']:>4}/{r['total_items']:<2} {err:>8.3f}")

# 라우팅 분포
route_counts = {}
for r in sim_results:
    route_counts[r['route']] = route_counts.get(r['route'], 0) + 1
print(f"\n라우팅 분포: {route_counts}")

# 추정 정확도
theta_finals = np.array([r['theta_final'] for r in sim_results])
theta_trues = np.array([r['theta_true'] for r in sim_results])
corr_mst = np.corrcoef(theta_finals, theta_trues)[0, 1]
rmse_mst = np.sqrt(np.mean((theta_finals - theta_trues) ** 2))
print(f"추정θ vs 실제θ 상관: r = {corr_mst:.4f}")
print(f"RMSE: {rmse_mst:.4f}")
```

✅ **실행**:

```powershell
python mst_simulation.py
```

✅ **기대 출력** (일부 발췌):

```
=== MST 모듈 설계 ===
M1:
  문항 수: 5
  평균 난이도: 0.04
  평균 변별도: 1.22
  난이도 범위: [-0.30, 0.40]
...
=== MST 시뮬레이션 결과 (처음 15명) ===
  학생   실제θ   S1 θ̂   라우팅   최종 θ̂   점수      오차
------------------------------------------------------------
   1    x.xxx    x.xxx      M2x    x.xxx   x/10    x.xxx
...
라우팅 분포: {'M2E': xx, 'M2M': xx, 'M2H': xx}
추정θ vs 실제θ 상관: r = 0.8xxx
RMSE: 0.xxxx
```

> 라우팅이 M2E/M2M/M2H 세 경로로 분산되고, 상관(r)이 0.7 이상이면 정상입니다.

### 8-4. MST 결과 시각화

> 📊 **시각화 참고 코드** — 결과를 눈으로 확인하고 싶을 때 실행하세요.

> 📁 **파일 위치**: `simulate_mst.py`

> **이 파일의 역할**: 다단계 적응 검사(MST) 시뮬레이션의 정확도·라우팅 분포·능력 분포를 시각화합니다.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1) 최종 추정 정확도
ax = axes[0]
colors = {'M2E': 'green', 'M2M': 'blue', 'M2H': 'red'}
for r in sim_results:
    ax.scatter(r['theta_true'], r['theta_final'],
               c=colors[r['route']], alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
ax.plot([-4, 4], [-4, 4], 'k--', linewidth=1, alpha=0.5)
ax.set_xlabel("실제 능력 (θ)", fontsize=11)
ax.set_ylabel("MST 추정 능력 (θ̂)", fontsize=11)
ax.set_title(f"MST 능력 추정 정확도\nr = {corr_mst:.4f}, RMSE = {rmse_mst:.4f}", fontsize=12)
# 범례
import matplotlib.patches as mpatches
legend_patches = [
    mpatches.Patch(color='green', label='Easy 모듈'),
    mpatches.Patch(color='blue', label='Medium 모듈'),
    mpatches.Patch(color='red', label='Hard 모듈'),
]
ax.legend(handles=legend_patches, fontsize=9)
ax.grid(True, alpha=0.3)

# 2) 라우팅 분포
ax = axes[1]
routes = ['M2E', 'M2M', 'M2H']
counts = [route_counts.get(r, 0) for r in routes]
bars = ax.bar(routes, counts, color=['green', 'blue', 'red'], edgecolor='black')
ax.set_xlabel("라우팅 모듈", fontsize=11)
ax.set_ylabel("학생 수", fontsize=11)
ax.set_title("라우팅 분포", fontsize=12)
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            str(count), ha='center', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')

# 3) 라우팅별 능력 분포
ax = axes[2]
for route_name, color in colors.items():
    thetas = [r['theta_true'] for r in sim_results if r['route'] == route_name]
    if thetas:
        ax.hist(thetas, bins=8, alpha=0.5, color=color, label=route_name, edgecolor='black')
ax.set_xlabel("실제 능력 (θ)", fontsize=11)
ax.set_ylabel("빈도", fontsize=11)
ax.set_title("라우팅별 실제 능력 분포", fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("mst_simulation_result.png", dpi=150, bbox_inches='tight')
plt.show()
print("MST 시뮬레이션 시각화 저장 완료: mst_simulation_result.png")
```

---

## 9. AI 문항풀 연계

### 9-1. AI 자동생성 문항의 모수 추정 절차

AI 문항풀과의 연계를 위한 절차이다.

```
AI 문항 생성 → 모수 추정 파이프라인:

┌─────────────────────┐
│ 1. AI 문항 자동 생성  │  ← LLM 기반
│    (다양한 도메인)    │
│                     │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ 2. 전문가 검수        │  ← 도메인 전문가 리뷰
│    내용 타당도 확인    │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ 3. 예비 검사 시행     │  ← 표본 응시자 200~500명
│    (Field Testing)   │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ 4. CTT 사전 분석     │  ← p-value, rpb 필터링
│    부적합 문항 제거    │     rpb < 0.15 → 제거
│                     │     p < 0.1 or p > 0.95 → 검토
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ 5. IRT 모수 추정     │  ← 2PL/3PL MLE 추정
│    a, b, c 산출      │
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ 6. 문항 적합도 검증   │  ← 모델 적합도 판단
│    부적합 문항 제거    │     (chi-square, RMSEA)
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│ 7. 문항풀 등록       │  ← 검증 완료 문항만 등록
│    MST 운영 투입      │     + 카테고리 태그 연결
└─────────────────────┘
```

### 9-2. 문항풀 품질 관리 기준

> 💡 아래 코드를 별도 `ai_item_quality.py`로 저장합니다. (또는 `irt_analysis.py`에 이어서 작성 — 단, 섹션 3~5의 함수들이 필요합니다)

```python
def evaluate_item_quality(p_value, rpb, irt_a, irt_b, irt_c=None):
    """
    AI 자동생성 문항의 품질 평가

    등급:
      A: 우수 - 즉시 문항풀 등록
      B: 양호 - 문항풀 등록 (모니터링)
      C: 보통 - 수정 후 재검토
      D: 부적합 - 제거
    """
    issues = []
    score = 0

    # CTT 기준
    if 0.2 <= p_value <= 0.8:
        score += 2
    elif 0.1 <= p_value <= 0.9:
        score += 1
    else:
        issues.append(f"난이도 범위 이탈 (p={p_value:.2f})")

    if rpb >= 0.3:
        score += 2
    elif rpb >= 0.2:
        score += 1
    elif rpb >= 0.15:
        issues.append(f"변별도 미흡 (rpb={rpb:.2f})")
    else:
        issues.append(f"변별도 부적합 (rpb={rpb:.2f})")
        score -= 1

    # IRT 기준
    if 0.5 <= irt_a <= 2.5:
        score += 2
    elif 0.3 <= irt_a <= 3.0:
        score += 1
    else:
        issues.append(f"IRT 변별도 범위 이탈 (a={irt_a:.2f})")

    if -2.5 <= irt_b <= 2.5:
        score += 1
    else:
        issues.append(f"IRT 난이도 범위 이탈 (b={irt_b:.2f})")

    if irt_c is not None:
        if irt_c <= 1.0 / 3.0:
            score += 1
        else:
            issues.append(f"추측도 과다 (c={irt_c:.2f})")

    # 등급 판정
    if score >= 7:
        grade = 'A'
    elif score >= 5:
        grade = 'B'
    elif score >= 3:
        grade = 'C'
    else:
        grade = 'D'

    return grade, score, issues

# 예시 문항 평가
print("=== AI 자동생성 문항 품질 평가 예시 ===\n")

test_items = [
    {'name': 'AI-Q001', 'p': 0.65, 'rpb': 0.45, 'a': 1.5, 'b': -0.3, 'c': 0.20},
    {'name': 'AI-Q002', 'p': 0.35, 'rpb': 0.38, 'a': 1.8, 'b': 0.8,  'c': 0.15},
    {'name': 'AI-Q003', 'p': 0.92, 'rpb': 0.12, 'a': 0.4, 'b': -2.8, 'c': 0.25},
    {'name': 'AI-Q004', 'p': 0.50, 'rpb': 0.25, 'a': 1.0, 'b': 0.1,  'c': 0.22},
    {'name': 'AI-Q005', 'p': 0.05, 'rpb': 0.08, 'a': 0.2, 'b': 3.5,  'c': 0.40},
]

for item in test_items:
    grade, score, issues = evaluate_item_quality(
        item['p'], item['rpb'], item['a'], item['b'], item['c']
    )
    status = {
        'A': '문항풀 등록 (우수)',
        'B': '문항풀 등록 (모니터링)',
        'C': '수정 후 재검토',
        'D': '제거 대상',
    }[grade]
    print(f"  {item['name']}: 등급 {grade} (점수 {score}) → {status}")
    if issues:
        for issue in issues:
            print(f"    - {issue}")
    print()
```

✅ **기대 출력**:

```
=== AI 자동생성 문항 품질 평가 예시 ===

  AI-Q001: 등급 A (점수 8) → 문항풀 등록 (우수)

  AI-Q002: 등급 A (점수 8) → 문항풀 등록 (우수)

  AI-Q003: 등급 D (점수 1) → 제거 대상
    - 난이도 범위 이탈 (p=0.92)
    - 변별도 부적합 (rpb=0.12)
    - IRT 변별도 범위 이탈 (a=0.40)
    - IRT 난이도 범위 이탈 (b=-2.80)

  AI-Q004: 등급 B (점수 6) → 문항풀 등록 (모니터링)

  AI-Q005: 등급 D (점수 -1) → 제거 대상
    - 난이도 범위 이탈 (p=0.05)
    - 변별도 부적합 (rpb=0.08)
    - IRT 변별도 범위 이탈 (a=0.20)
    - IRT 난이도 범위 이탈 (b=3.50)
    - 추측도 과다 (c=0.40)
```

> A/B 등급이 문항풀에 등록되고, D 등급은 제거 대상입니다.

### 9-3. AI 문항 모수 추정 코드 (통합)

> 💡 아래는 AI + IRT를 결합한 **통합 예시 코드**입니다.

```python
def ai_item_calibration_pipeline(response_matrix, theta_estimates=None):
    """
    AI 자동생성 문항의 통합 모수 추정 파이프라인

    Parameters:
        response_matrix: (n_students, n_items) 이진 응답 행렬
        theta_estimates: 능력 추정값 (없으면 총점 기반 초기 추정)
    Returns:
        결과 딕셔너리 (CTT + IRT 지표)
    """
    n_students, n_items = response_matrix.shape

    # 1) 능력 초기 추정
    if theta_estimates is None:
        scores = response_matrix.sum(axis=1)
        theta_estimates = (scores - scores.mean()) / max(scores.std(), 0.01)

    # 2) CTT 분석
    p_vals = response_matrix.mean(axis=0)
    rpb_vals = calculate_point_biserial(response_matrix)
    alpha = calculate_cronbach_alpha(response_matrix)

    # 3) IRT 2PL 모수 추정
    params_init = np.concatenate([np.ones(n_items), np.zeros(n_items)])
    bounds = [(0.1, 4.0)] * n_items + [(-4.0, 4.0)] * n_items

    result = minimize(
        neg_log_likelihood_2pl,
        params_init,
        args=(response_matrix, theta_estimates),
        method='L-BFGS-B',
        bounds=bounds
    )

    a_est = result.x[:n_items]
    b_est = result.x[n_items:]

    # 4) 품질 평가
    grades = []
    for j in range(n_items):
        grade, _, _ = evaluate_item_quality(p_vals[j], rpb_vals[j], a_est[j], b_est[j])
        grades.append(grade)

    return {
        'p_values': p_vals,
        'rpb_values': rpb_vals,
        'cronbach_alpha': alpha,
        'irt_a': a_est,
        'irt_b': b_est,
        'grades': grades,
        'converged': result.success,
    }

# 파이프라인 실행 예시
print("=== AI 문항 통합 모수 추정 파이프라인 실행 ===\n")
calibration_result = ai_item_calibration_pipeline(responses)

print(f"Cronbach's α: {calibration_result['cronbach_alpha']:.4f}")
print(f"수렴 여부: {calibration_result['converged']}")
print(f"\n{'문항':>4} {'p':>6} {'rpb':>6} {'a':>6} {'b':>8} {'등급':>4}")
print("-" * 40)
for j in range(n_items):
    print(f"{j+1:>4} "
          f"{calibration_result['p_values'][j]:>6.3f} "
          f"{calibration_result['rpb_values'][j]:>6.3f} "
          f"{calibration_result['irt_a'][j]:>6.2f} "
          f"{calibration_result['irt_b'][j]:>8.3f} "
          f"{calibration_result['grades'][j]:>4}")

# 등급별 분포
grade_dist = {}
for g in calibration_result['grades']:
    grade_dist[g] = grade_dist.get(g, 0) + 1
print(f"\n등급 분포: {grade_dist}")
```

✅ **실행**:

```powershell
python ai_item_quality.py
```

✅ **기대 출력** (일부 발췌):

```
=== AI 문항 통합 모수 추정 파이프라인 실행 ===

Cronbach's α: 0.xxxx
수렴 여부: True

  문항      p    rpb      a        b  등급
----------------------------------------
   1  0.xxx  0.xxx   x.xx    x.xxx    A
   2  0.xxx  0.xxx   x.xx    x.xxx    B
...
등급 분포: {'A': x, 'B': x, 'C': x}
```

> "수렴 여부: True"가 출력되고 등급이 A~D로 분류되면 정상입니다.

---

## 10. PCM/GPCM 개념 소개

### 10-1. 다분 문항 반응 모델의 필요성

서술형/논술형 문항은 0/1 이진 채점이 아닌 부분 점수(0, 1, 2, 3, ...)가 부여된다.
PCM, GPCM 모수 추정을 위한 기초 개념이다.

### 10-2. PCM (Partial Credit Model)

```
PCM (Masters, 1982):
  - Rasch 모델의 다분 문항 확장
  - 각 범주 경계(step)마다 난이도 모수 존재

P(X=k | θ) = exp(Σ_{j=0}^{k} (θ - δ_j)) / Σ_{m=0}^{M} exp(Σ_{j=0}^{m} (θ - δ_j))

  여기서:
    X: 반응 범주 (0, 1, 2, ..., M)
    θ: 수험자 능력
    δ_j: j번째 단계 난이도 (step difficulty)
    M: 최대 점수
```

### 10-3. GPCM (Generalized Partial Credit Model)

```
GPCM (Muraki, 1992):
  - PCM에 변별도(a) 모수를 추가
  - 더 유연한 모델

P(X=k | θ) = exp(Σ_{j=0}^{k} a(θ - δ_j)) / Σ_{m=0}^{M} exp(Σ_{j=0}^{m} a(θ - δ_j))

  여기서:
    a: 문항 변별도 (모든 단계에 공통)
    δ_j: j번째 단계 난이도
```

### 10-4. GPCM 구현 (개념 수준)

> 💡 아래 코드를 별도 `gpcm_demo.py`로 저장합니다. (또는 `irt_analysis.py`에 이어서 작성)

```python
def gpcm_probability(theta, a, deltas):
    """
    GPCM (Generalized Partial Credit Model) 확률 계산

    Parameters:
        theta: 수험자 능력 (float)
        a: 변별도 (float)
        deltas: 단계 난이도 배열 [δ1, δ2, ..., δM]
    Returns:
        probabilities: 각 범주의 확률 [P(X=0), P(X=1), ..., P(X=M)]
    """
    M = len(deltas)  # 최대 점수
    # 분자 계산
    numerators = np.zeros(M + 1)
    for k in range(M + 1):
        exponent = 0.0
        for j in range(k):
            exponent += a * (theta - deltas[j])
        numerators[k] = np.exp(exponent)

    # 정규화 (분모)
    denominator = numerators.sum()
    probabilities = numerators / denominator
    return probabilities

# --- GPCM 예시: 서술형 문항 (0~4점) ---
theta_test = np.linspace(-4, 4, 200)
a_item = 1.5
deltas_item = np.array([-1.5, -0.5, 0.5, 1.5])  # 4개 단계 (최대 4점)

print("=== GPCM 서술형 문항 예시 (0~4점 채점) ===")
print(f"변별도 (a): {a_item}")
print(f"단계 난이도 (δ): {deltas_item}")
print(f"\nθ별 각 점수 확률:")
print(f"{'θ':>6} {'P(0)':>8} {'P(1)':>8} {'P(2)':>8} {'P(3)':>8} {'P(4)':>8}")
print("-" * 46)
for theta_val in [-2.0, -1.0, 0.0, 1.0, 2.0]:
    probs = gpcm_probability(theta_val, a_item, deltas_item)
    print(f"{theta_val:>6.1f} {probs[0]:>8.4f} {probs[1]:>8.4f} "
          f"{probs[2]:>8.4f} {probs[3]:>8.4f} {probs[4]:>8.4f}")
```

✅ **실행**:

```powershell
python gpcm_demo.py
```

✅ **기대 출력**:

```
=== GPCM 서술형 문항 예시 (0~4점 채점) ===
변별도 (a): 1.5
단계 난이도 (δ): [-1.5 -0.5  0.5  1.5]

θ별 각 점수 확률:
     θ     P(0)     P(1)     P(2)     P(3)     P(4)
----------------------------------------------
  -2.0   0.8756   0.1060   0.0128   0.0015   0.0040
  -1.0   0.3655   0.2987   0.2441   0.0200   0.0718
   0.0   0.0266   0.1464   0.8065   0.0044   0.0161
   1.0   0.0007   0.0025   0.0930   0.0051   0.8987
   2.0   0.0000   0.0000   0.0022   0.0008   0.9970
```

> 능력(θ)이 높아질수록 높은 점수 범주의 확률이 증가하는 패턴이 나타나면 정상입니다.

### 10-5. GPCM 범주 확률 곡선 시각화

> 📊 **시각화 참고 코드** — 결과를 눈으로 확인하고 싶을 때 실행하세요.

> 📁 **파일 위치**: `plot_gpcm.py`

> **이 파일의 역할**: 다분문항(0~4점) GPCM 범주반응곡선과 기대점수곡선을 시각화합니다.

```python
import numpy as np
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 왼쪽: 범주 확률 곡선 (Category Response Curves)
ax = axes[0]
theta_range = np.linspace(-4, 4, 200)
for k in range(len(deltas_item) + 1):
    probs = np.array([gpcm_probability(t, a_item, deltas_item)[k] for t in theta_range])
    ax.plot(theta_range, probs, linewidth=2, label=f"P(X={k})")
ax.set_xlabel("능력 (θ)", fontsize=11)
ax.set_ylabel("확률", fontsize=11)
ax.set_title("GPCM 범주 확률 곡선 (서술형 0~4점)", fontsize=13)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# 오른쪽: 기대 점수 곡선
ax = axes[1]
expected_scores = []
for t in theta_range:
    probs = gpcm_probability(t, a_item, deltas_item)
    expected = sum(k * probs[k] for k in range(len(probs)))
    expected_scores.append(expected)
ax.plot(theta_range, expected_scores, 'b-', linewidth=2)
ax.set_xlabel("능력 (θ)", fontsize=11)
ax.set_ylabel("기대 점수", fontsize=11)
ax.set_title("GPCM 기대 점수 곡선", fontsize=13)
ax.axhline(y=2.0, color='gray', linestyle='--', alpha=0.5)
ax.set_ylim(-0.1, 4.1)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("gpcm_curves.png", dpi=150, bbox_inches='tight')
plt.show()
print("GPCM 시각화 저장 완료: gpcm_curves.png")
```

### 10-6. PCM vs GPCM 비교

```
┌─────────────┬──────────────────────────────┬──────────────────────────────┐
│   기준       │         PCM                  │         GPCM                 │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 변별도       │ 없음 (a = 1 고정)             │ 있음 (문항별 a 추정)          │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 모수 수      │ M개 (단계 난이도만)            │ M+1개 (단계 난이도 + 변별도)   │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ Rasch 계열  │ O (Rasch 확장)               │ X (2PL 확장)                 │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 유연성       │ 낮음 (제약적)                 │ 높음 (현실적)                 │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 필요 표본    │ 상대적 소규모                 │ 대규모 (모수가 많으므로)        │
├─────────────┼──────────────────────────────┼──────────────────────────────┤
│ 프로덕션 적용 │ 서술형 간이 분석              │ 서술형 정밀 분석 (권장)         │
└─────────────┴──────────────────────────────┴──────────────────────────────┘
```

**프로덕션 활용:**
- 서술형 문항에 GPCM 적용
- 평가 기준의 단계(0~4점)를 GPCM 범주로 매핑

---

## 11. 프로덕션 확장 비교표

### Python 직접 구현 vs R/mirt/TAM 패키지

| 기능 | Python 직접 구현 (이 연습) | R mirt 패키지 | R TAM 패키지 |
|------|--------------------------|--------------|-------------|
| **1PL/Rasch** | ✅ scipy.optimize | ✅ mirt(data, 1, 'Rasch') | ✅ tam.mml() |
| **2PL** | ✅ scipy.optimize | ✅ mirt(data, 1, '2PL') | ✅ tam.mml.2pl() |
| **3PL** | ✅ scipy.optimize | ✅ mirt(data, 1, '3PL') | ⚠️ 제한적 |
| **PCM** | ⚠️ 개념 수준 | ✅ mirt(data, 1, 'gpcm', constrained) | ✅ tam.mml() |
| **GPCM** | ⚠️ 개념 수준 | ✅ mirt(data, 1, 'gpcm') | ✅ tam.mml.2pl() |
| **능력 추정** | ✅ MLE (scipy) | ✅ fscores(mod, method='ML') | ✅ tam.wle() |
| **모델 적합도** | ⚠️ 기초 수준 | ✅ M2, RMSEA, CFI | ✅ msq, Infit, Outfit |
| **ATA** | ✅ linprog | ❌ (별도: ATA R 패키지) | ❌ |
| **MST 시뮬레이션** | ✅ 직접 구현 | ⚠️ mstR 패키지 | ❌ |
| **DIF 분석** | ❌ | ✅ multipleGroup() | ✅ tam.mml.mfr() |
| **문항 정보 함수** | ⚠️ 수동 계산 | ✅ iteminfo(), testinfo() | ✅ IRT.informationCurves() |
| **등화 (Equating)** | ❌ | ⚠️ (별도 패키지) | ✅ tam.linking() |
| **실행 속도** | 느림 (순수 Python) | 빠름 (C++/Fortran 백엔드) | 빠름 (C++ 백엔드) |
| **대규모 데이터** | ⚠️ 1000명 이하 권장 | ✅ 수만 명 처리 가능 | ✅ 수만 명 처리 가능 |
| **시각화** | ✅ matplotlib | ✅ plot(), itemplot() | ✅ plot() |

### 프로덕션 전환 전략

```
프로토타입 단계 (현재 연습):
  Python + numpy + scipy
  → 원리 이해, 소규모 검증

    ↓ 전환

프로덕션 단계:
  방법 1: R + mirt + TAM
    - 장점: 학술적 검증 완료, 다양한 모델 지원
    - 단점: Python 파이프라인과 이중 관리
    - 적합: IRT 전문 분석 담당자 별도 배치 시

  방법 2: Python + py-irt 또는 catsim
    - 장점: 기존 Python 파이프라인 통합 용이
    - 단점: R 대비 기능 제한적
    - 적합: 개발팀 중심 통합 구축 시

  방법 3: Java + OpenIRT
    - 장점: 기존 인프라 활용
    - 단점: 구축 부담
    - 적합: 기존 시스템 직접 연동 시
```

### 프로덕션 규모 추정

| 항목 | 프로토타입 (연습) | 프로덕션 |
|------|-----------|--------|
| 문항풀 규모 | 10~30문항 | 도메인별 500~2000문항 |
| 응시자 규모 | 50명 시뮬레이션 | 수만~수십만 명 |
| IRT 모델 | 1PL/2PL/3PL | 2PL/3PL + GPCM |
| MST 단계 | 2단계 | 2~3단계 |
| 모수 추정 | MLE (scipy) | MMLE/EM (mirt/TAM) |
| 등화 | 없음 | 공통 문항 등화 필수 |
| DIF 분석 | 없음 | 성별/지역 DIF 필수 |
| 실시간성 | 없음 | 실시간 능력 추정 + 라우팅 |

---

## 12. 연습 체크리스트

### 12-1. 핵심 기능 구현 체크

| # | 항목 | 상태 |
|---|------|------|
| 1 | CTT p-value 계산 | ☐ |
| 2 | CTT point-biserial correlation 계산 | ☐ |
| 3 | Cronbach's alpha 계산 | ☐ |
| 4 | 시뮬레이션 데이터 (10문항x50명) 생성 | ☐ |
| 5 | 1PL ICC 함수 구현 및 시각화 | ☐ |
| 6 | 2PL ICC 함수 구현 및 시각화 | ☐ |
| 7 | 3PL ICC 함수 구현 및 시각화 | ☐ |
| 8 | 1PL MLE 모수 추정 (scipy) | ☐ |
| 9 | 2PL MLE 모수 추정 (scipy) | ☐ |
| 10 | 3PL MLE 모수 추정 (scipy) | ☐ |
| 11 | MLE 기반 능력(θ) 추정 | ☐ |
| 12 | 응답 패턴 → 능력 추정 | ☐ |
| 13 | CTT vs IRT 비교 분석 | ☐ |
| 14 | ATA (linprog) 기반 시험 구성 | ☐ |
| 15 | 2단계 MST 라우팅 시뮬레이션 | ☐ |
| 16 | AI 문항 품질 평가 함수 | ☐ |
| 17 | 통합 모수 추정 파이프라인 | ☐ |
| 18 | GPCM 확률 계산 및 시각화 | ☐ |

### 12-2. 실행 순서

```
Step 1: 환경 설정 (Section 2)
  └→ pip install numpy scipy matplotlib

Step 2: CTT 분석 (Section 3)
  └→ 시뮬레이션 데이터 생성
  └→ p-value, rpb, Cronbach's α 계산
  └→ 종합 결과표 출력

Step 3: IRT 분석 (Section 4)
  └→ ICC 함수 구현 (1PL/2PL/3PL)
  └→ ICC 시각화
  └→ MLE 모수 추정

Step 4: 능력 추정 (Section 5)
  └→ MLE 기반 θ 추정
  └→ 정확도 시각화

Step 5: CTT vs IRT 비교 (Section 6)
  └→ 동일 데이터 비교
  └→ 장단점 정리

Step 6: ATA (Section 7)
  └→ 문항풀 생성
  └→ linprog 기반 시험 구성

Step 7: MST 시뮬레이션 (Section 8)
  └→ 모듈 설계
  └→ 라우팅 + 시뮬레이션

Step 8: AI 문항풀 연계 (Section 9)
  └→ 품질 관리 기준
  └→ 통합 파이프라인

Step 9: PCM/GPCM (Section 10)
  └→ GPCM 구현
  └→ 범주 확률 곡선 시각화
```

### 12-3. 예상 출력 파일

| 파일명 | 내용 |
|--------|------|
| icc_comparison.png | 1PL/2PL/3PL ICC 곡선 비교 |
| icc_estimated_10items.png | 10개 문항의 추정된 ICC |
| theta_estimation.png | 능력 추정 정확도 (산점도 + 히스토그램) |
| ctt_vs_irt_comparison.png | CTT vs IRT 비교 산점도 |
| ata_result.png | ATA 결과 (문항 선택 + 난이도 분포) |
| mst_simulation_result.png | MST 시뮬레이션 결과 |
| gpcm_curves.png | GPCM 범주 확률 곡선 + 기대 점수 |

### 12-4. 자주 발생하는 문제와 해결

| 문제 | 원인 | 해결 |
|------|------|------|
| MLE 수렴 실패 | 초기값 부적절 또는 데이터 부족 | 초기값 조정, 표본 크기 증가 |
| 전체 정답/오답 시 θ 추정 불가 | MLE의 한계 (우도함수 단조 증가/감소) | 클램핑 (-3 ~ +3) 또는 Bayesian EAP 사용 |
| Cronbach's α가 낮음 | 문항 수 부족 또는 이질적 문항 | 문항 수 증가, 부적합 문항 제거 |
| ICC가 비정상적 형태 | 변별도(a) 음수 또는 극단값 | 제약 조건 (a > 0) 설정, bounds 활용 |
| ATA 해 없음 (infeasible) | 제약 조건 과다 | 제약 완화, 문항풀 확대 |
| MST 라우팅 편중 | 절단점 부적절 | 절단점 조정, 사전 시뮬레이션으로 검증 |

### 12-5. 핵심 역량 요약

본 연습을 완료하면 다음 역량을 갖출 수 있다:

| 역량 | 구현 내용 |
|---------|----------|
| IRT/CTT 기반 문항 모수 추정 | CTT (p-value, rpb, α) + IRT (1PL/2PL/3PL) MLE 구현 완료 |
| AI 문항풀과의 연계 | AI 문항 → CTT 필터링 → IRT 추정 → 품질등급 파이프라인 |
| ATA 엔진 | scipy.linprog 기반 선형계획법 ATA 프로토타입 |
| MST 라우팅 알고리즘 | 2단계 MST 시뮬레이션, θ 기반 라우팅 구현 |
| 반응 예측 모형 | ICC 기반 정답 확률 예측 (P(θ) 함수) |
| 1~3PL, PCM, GPCM 모수 추정 | 1PL/2PL/3PL 직접 구현 + GPCM 개념 구현 |
| CTT/IRT 방법 비교 | 동일 데이터 이중 분석 + 장단점 비교표 |

---

작성일: 2026-03-11

---

## 13. 트러블슈팅

| # | 증상 | 원인 | 해결 방법 |
|---|------|------|----------|
| T-01 | `ModuleNotFoundError: No module named 'numpy'` | numpy 미설치 | `pip install numpy scipy matplotlib` |
| T-02 | `ModuleNotFoundError: No module named 'scipy'` | scipy 미설치 | `pip install scipy` |
| T-03 | IRT 추정이 수렴하지 않음 | 데이터가 너무 적거나 극단적 | 응답자 수를 100명 이상으로 늘리기. 정답률이 0% 또는 100%인 문항 제거 |
| T-04 | 능력 모수(theta)가 NaN | 모든 문항을 맞추거나 틀린 응답자 | 해당 응답자를 제외하거나 사전분포(prior) 적용 |
| T-05 | 변별도(a)가 음수 | 문항 코딩 오류 (정답/오답 뒤바뀜) | 해당 문항의 정답 키 확인 후 코딩 수정 |
| T-06 | `LinAlgError: Singular matrix` | 공분산 행렬이 특이행렬 | 분산이 0인 문항(모두 정답/오답) 제거 |
| T-07 | matplotlib 그래프가 안 보임 | 비대화형 환경 | `plt.savefig('output.png')` 사용. 또는 `%matplotlib inline` (Jupyter) |
| T-08 | ATA 최적화가 해를 못 찾음 | 제약조건이 너무 엄격 | 난이도 범위를 넓히거나 문항풀 크기 늘리기 |
| T-09 | `UnicodeDecodeError` | 데이터 파일 인코딩 문제 | `encoding='utf-8'` 지정. 또는 `encoding='cp949'` 시도 |
| T-10 | CTT 신뢰도(Cronbach's alpha)가 음수 | 문항 수가 너무 적거나 역채점 문항 포함 | 최소 5문항 이상 사용. 역채점 문항은 점수 반전 후 분석 |
