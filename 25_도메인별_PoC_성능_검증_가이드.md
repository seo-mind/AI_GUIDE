# 도메인별 PoC 성능 검증 가이드

> **목적**: AI를 새로운 도메인에 적용할 때 mini-PoC(소규모 검증)로 성능을 빠르게 확인하는 방법 안내
> **전략**: Validate-Then-Decide — 도메인별 mini-PoC로 검증 후 확대 여부 결정
> **기준 모델**: Llama 3.1-8B-Instruct (메인), Llama 3.2-3B-Instruct (경량 테스트용)
> **추론 환경**: vLLM (로컬 GPU: RTX 3090/4090)

---

## 목차

1. [PoC 검증이 필요한 이유](#1-poc-검증이-필요한-이유)
2. [도메인별 PoC 설계 방법](#2-도메인별-poc-설계-방법)
3. [평가 지표 선정](#3-평가-지표-선정)
4. [PoC 성공/실패 판정 기준 설정](#4-poc-성공실패-판정-기준-설정)
5. [PoC 실행 체크리스트](#5-poc-실행-체크리스트)
6. [PoC 결과 보고서 템플릿](#6-poc-결과-보고서-템플릿)
7. [실습: 텍스트 분류 mini-PoC](#7-실습-텍스트-분류-mini-poc)

---

## 1. PoC 검증이 필요한 이유

### 1-1. 한 도메인에서의 성공이 다른 도메인을 보장하지 않음

AI 모델은 도메인 특성에 따라 성능 편차가 큽니다. 예를 들어 고객지원 분류에서 F1 0.90을 달성한 모델이 법률 문서 분류에서는 F1 0.60에 머무를 수 있습니다.

| 성능 편차 요인 | 설명 | 예시 |
|---------------|------|------|
| 전문 용어 밀도 | 도메인 전문 용어가 많을수록 일반 LLM 성능 저하 | 의료: ICD-10 코드, 법률: 법조문 인용 |
| 데이터 형식 | 구조화 수준에 따라 전처리 복잡도 다름 | 금융: 숫자+텍스트 혼합, 의료: 약어 다수 |
| 판단 기준 복잡도 | 다의적 해석이 많을수록 분류/생성 어려움 | 법률: 동일 사안 다른 판례, 의료: 증상 중복 |
| 언어적 특수성 | 한국어 전문 분야 데이터 부족 여부 | 한국 법률 용어, 한의학 용어 |
| 멀티모달 의존도 | 이미지/표/그래프 필요 여부 | 의료: X-ray, 금융: 차트 |

### 1-2. mini-PoC의 핵심 가치

```
1. 최소 투자로 최대 정보 획득 (Lean Validation)
2. 도메인당 3~5일 이내 완료 목표
3. Go/No-Go 의사결정의 정량적 근거 확보
4. 본 프로젝트 리스크 사전 제거
5. 모델/파이프라인 적합성을 실데이터로 검증
```

---

## 2. 도메인별 PoC 설계 방법

### 2-1. 도메인 분석 프레임워크

PoC 설계 전에 대상 도메인의 특성을 분석합니다.

| 분석 항목 | 질문 | 고객지원 예시 | 의료 예시 | 법률 예시 |
|----------|------|-------------|----------|----------|
| 작업 유형 | 분류? 생성? 추출? | 문의 분류 | 증상→질환 매핑 | 판례 검색+요약 |
| 입력 형태 | 텍스트? 이미지? 혼합? | 순수 텍스트 | 텍스트+수치 | 장문 텍스트 |
| 출력 형태 | 카테고리? 자유 텍스트? | 카테고리+응답 | 진단 코드+설명 | 요약+관련 조문 |
| 전문성 수준 | 일반인? 전문가? | 일반 | 전문가 수준 | 전문가 수준 |
| 데이터 확보 난이도 | 쉬움? 어려움? | 쉬움 (로그) | 어려움 (개인정보) | 보통 (공개 판례) |
| 정답 기준 | 명확? 주관적? | 비교적 명확 | 전문가 합의 필요 | 해석에 따라 다름 |

### 2-2. PoC 범위 설정

```
원칙: "좁고 깊게" — 전체 도메인이 아닌 핵심 하위 작업 1~2개만 검증

예시:
  고객지원: 전체 CS 자동화 X → "문의 유형 자동 분류" 1건만 검증
  의료: 전체 진단 보조 X → "증상 기술 → 의심 질환 3순위 추천" 1건만 검증
  법률: 전체 법률 자문 X → "계약서 핵심 조항 추출" 1건만 검증
  금융: 전체 리스크 분석 X → "뉴스 기반 기업 센티먼트 분류" 1건만 검증
```

### 2-3. 데이터 요구사항

| 항목 | 최소 수량 | 권장 수량 | 비고 |
|------|----------|----------|------|
| 전체 샘플 수 | 100건 | 500건 이상 | 도메인 복잡도에 따라 조정 |
| 학습 데이터 | 전체의 10~20% | 전체의 20% | few-shot 또는 LoRA 학습용 |
| 검증 데이터 | 전체의 10% | 전체의 10% | 하이퍼파라미터 조정용 |
| 테스트 데이터 | 전체의 70~80% | 전체의 70% | 최종 성능 측정용 |
| 카테고리 수 | 3개 이상 | 5~10개 | 불균형 비율 확인 필요 |

### 2-4. 도메인별 전처리 고려사항

| 도메인 | 특수 전처리 | 예시 |
|--------|-----------|------|
| 고객지원 | 비속어/이모지 정규화, 개인정보 마스킹 | "010-****-1234" 치환 |
| 의료 | 의학 약어 확장, 수치+단위 정규화 | "BP 120/80" → "혈압 수축기 120, 이완기 80" |
| 법률 | 법조문 참조 해석, 판례 번호 정규화 | "대법원 2023다12345" 구조화 |
| 금융 | 숫자 단위 정규화, 시계열 텍스트 변환 | "10.5B KRW" → "105억 원" |
| 교육 | 수식 텍스트 변환, 난이도 태깅 | "x^2" → "x의 제곱" |

---

## 3. 평가 지표 선정

### 3-1. 작업 유형별 권장 지표

| 작업 유형 | 주요 지표 | 보조 지표 | 설명 |
|----------|----------|----------|------|
| **텍스트 분류** | F1 Score (Macro) | Accuracy, Precision, Recall | 클래스 불균형에 강건한 F1 Macro 권장 |
| **감성 분석** | F1 Score, Accuracy | Cohen's Kappa | 주관적 판단 일치도 확인용 Kappa |
| **채점/등급 판정** | Cohen's Kappa (Quadratic Weighted) | 정확 일치율 | 순서형 레이블 간 일치도 측정 |
| **텍스트 생성** | BLEU, ROUGE-L | BERTScore, 사람 평가 | 자동 지표 + 사람 평가 병행 권장 |
| **정보 추출** | Exact Match, F1 (Token) | Precision, Recall | 추출 범위 정확도 측정 |
| **RAG 질의응답** | 정답률, 근거 적합도 | MRR, nDCG | 검색 품질 + 생성 품질 분리 측정 |
| **요약** | ROUGE-1, ROUGE-L | BERTScore, 사람 평가 | 핵심 정보 포함 여부 확인 |

### 3-2. 주요 지표 해설

**F1 Score**
```
F1 = 2 * (Precision * Recall) / (Precision + Recall)

- Precision: 모델이 "A"라고 한 것 중 실제 A인 비율
- Recall: 실제 A인 것 중 모델이 "A"라고 한 비율
- Macro F1: 각 클래스 F1의 단순 평균 (클래스 불균형에 강건)
- Weighted F1: 클래스 비율로 가중 평균
```

**Cohen's Kappa**
```
Kappa = (Po - Pe) / (1 - Pe)

- Po: 실제 일치율
- Pe: 우연 일치 확률
- 0.0: 우연 수준, 0.6~0.8: 상당한 일치, 0.8~1.0: 거의 완벽한 일치
- Quadratic Weighted Kappa (QWK): 순서형 레이블에 사용. 먼 오차에 더 큰 페널티
```

**BLEU / ROUGE**
```
BLEU: 생성 텍스트와 참조 텍스트의 n-gram 일치율 (정밀도 기반)
ROUGE: 생성 텍스트와 참조 텍스트의 n-gram 일치율 (재현율 기반)

- BLEU: 번역/생성 품질 측정에 주로 사용
- ROUGE-1: unigram 일치, ROUGE-L: 최장 공통 부분 수열
```

---

## 4. PoC 성공/실패 판정 기준 설정

### 4-1. 범용 판정 기준 템플릿

| 등급 | 기준 | 판정 | 후속 조치 |
|------|------|------|----------|
| **Pass** | 목표 지표 달성 | 즉시 본 프로젝트 적용 | 데이터 확대 + 파인튜닝 고도화 |
| **Conditional** | 목표의 90~99% 달성 | 조건부 적용 | 데이터 증강 + 프롬프트 튜닝 후 재검증 |
| **Fail** | 목표의 90% 미만 | 추가 전략 필요 | 모델 교체, 전처리 강화, 또는 태스크 재정의 |

### 4-2. 도메인별 목표 지표 예시

| 도메인 | 작업 | 지표 | Pass | Conditional | Fail |
|--------|------|------|------|-------------|------|
| 고객지원 | 문의 분류 | F1 Macro | >= 0.85 | 0.75~0.84 | < 0.75 |
| 의료 | 증상→질환 추천 | Top-3 Accuracy | >= 0.80 | 0.70~0.79 | < 0.70 |
| 법률 | 조항 추출 | Exact Match | >= 0.75 | 0.65~0.74 | < 0.65 |
| 금융 | 센티먼트 분류 | F1 Macro | >= 0.80 | 0.70~0.79 | < 0.70 |
| 교육 | 답안 채점 | QWK | >= 0.80 | 0.70~0.79 | < 0.70 |
| 범용 | 텍스트 요약 | ROUGE-L | >= 0.40 | 0.30~0.39 | < 0.30 |

### 4-3. 판정 기준 설정 원칙

```
1. 목표 지표는 프로젝트 시작 전에 합의하여 확정
2. 업계 표준 또는 기존 시스템 성능을 기준선(baseline)으로 설정
3. Pass 기준은 "실서비스 투입 가능 수준"
4. Conditional 기준은 "개선 여지가 있어 추가 투자 가치 있음"
5. Fail이라도 근본 원인 분석 후 대안 전략 수립
```

---

## 5. PoC 실행 체크리스트

### 5-1. 사전 준비

```
[ ] GPU 환경 확인 (RTX 3090/4090, VRAM >= 24GB)
[ ] 모델 다운로드 완료 (Llama 3.1-8B-Instruct)
[ ] vLLM 추론 서버 가동 확인 (또는 Ollama 설치 확인)
[ ] 평가 라이브러리 설치 (scikit-learn, rouge-score 등)
[ ] 도메인 데이터 확보 및 전처리 완료
[ ] Pass/Fail 판정 기준 사전 확정
```

### 5-2. 도메인별 실행 체크리스트 (복사하여 사용)

```
[도메인: _________]  날짜: ____/____/____

-- 데이터 준비 --
[ ] 데이터 수집 완료 (총 ___건)
[ ] 라벨/정답 검증 완료
[ ] 전처리 파이프라인 적용 (정규화, 마스킹 등)
[ ] Train:Val:Test 분할 완료 (___:___:___)
[ ] 도메인 특화 전처리 적용 (해당 시)

-- 모델 실행 --
[ ] Zero-shot 테스트 (프롬프트만으로 성능 확인)
   결과: ________
[ ] Few-shot 테스트 (예시 3~5건 포함)
   결과: ________
[ ] LoRA 파인튜닝 (필요 시)
   시작: ____:____ → 종료: ____:____
   결과: ________

-- 평가 --
[ ] 주요 지표 계산: ________
[ ] 보조 지표 계산: ________
[ ] 오류 패턴 분석 완료

-- 판정 --
[ ] Pass / Conditional / Fail
[ ] 카테고리별/유형별 성능 편차 확인
[ ] 결과 보고서 작성 완료
```

---

## 6. PoC 결과 보고서 템플릿

```markdown
# [도메인명] mini-PoC 결과 보고서

## 1. 개요
- 검증 기간: YYYY-MM-DD ~ YYYY-MM-DD
- 도메인: (예: 고객지원 문의 분류)
- 모델: (예: Llama 3.1-8B-Instruct)
- 데이터 규모: (예: 총 500건, 학습 100건, 테스트 400건)

## 2. 실험 설정
- 추론 환경: (예: RTX 4090, vLLM 0.6.x)
- 프롬프트 전략: (예: zero-shot / few-shot / LoRA 파인튜닝)
- 하이퍼파라미터: (LoRA Rank, Alpha, Epochs 등)
- 전처리: (적용한 전처리 목록)

## 3. 결과 요약

| 지표 | 목표 | 결과 | 판정 |
|------|------|------|------|
| (주요 지표) | >= X.XX | X.XX | Pass/Fail |
| (보조 지표) | >= X.XX | X.XX | Pass/Fail |

## 4. 상세 분석
- 카테고리별 성능 편차
- 오분류/오생성 패턴 (top-5 오류 유형)
- 어려운 사례(edge case) 분석

## 5. 판정 및 권고
- 최종 판정: Pass / Conditional / Fail
- 본 프로젝트 전환 시 권고사항
- 추가 데이터/전처리/모델 변경 필요 여부

## 6. 부록
- 프롬프트 템플릿
- 오분류 샘플 목록
- 실험 로그
```

---

## 7. 실습: 텍스트 분류 mini-PoC

고객지원 문의를 자동 분류하는 간단한 mini-PoC를 실행합니다.

### 7-0. 환경 설정

```bash
# 프로젝트 폴더 및 가상환경 생성
mkdir -p ~/mini_poc && cd ~/mini_poc

python -m venv venv
source venv/bin/activate

# 기대 출력: 프롬프트 앞에 (venv) 표시

pip install requests scikit-learn

# 기대 출력:
# Successfully installed requests-... scikit-learn-...
```

> vLLM 서버 또는 Ollama가 이미 실행 중이어야 합니다.
> vLLM 사용 시: `vllm serve` 실행 후, `huggingface-cli download meta-llama/Llama-3.2-3B-Instruct` 로 모델 다운로드

### 7-1. 평가 스크립트 작성

> **파일 위치**: `~/mini_poc/evaluate_classification.py`
> **이 파일의 역할**: 도메인별 분류 프롬프트를 LLM에 보내 자동 분류한 후,
> 정답과 비교하여 F1 Score와 Accuracy를 계산합니다.

```python
"""evaluate_classification.py -- mini-PoC 텍스트 분류 평가"""
import json
import requests
from sklearn.metrics import f1_score, accuracy_score, classification_report


# -- 설정 --
# vLLM 서버 사용 시:
# API_URL = "http://localhost:8000/v1/chat/completions"
# MODEL = "meta-llama/Llama-3.1-8B-Instruct"

# Ollama 사용 시:
API_URL = "http://localhost:11434/v1/chat/completions"
MODEL = "llama3.2:3b"


def call_llm(prompt: str, system: str = "", temperature: float = 0.1) -> str:
    """LLM 호출 (OpenAI 호환 API)"""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    resp = requests.post(API_URL, json={
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 64,
        "stream": False,
    }, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def classify_one(text: str, categories: list[str]) -> str:
    """단일 텍스트 분류"""
    cats_str = ", ".join(categories)
    system = (
        f"당신은 텍스트 분류 전문가입니다.\n"
        f"주어진 텍스트를 다음 카테고리 중 하나로 분류하세요: [{cats_str}]\n"
        f'반드시 JSON으로만 응답: {{"category": "카테고리명"}}'
    )
    prompt = f"다음 텍스트를 분류하세요:\n\n{text}"

    raw = call_llm(prompt, system)
    try:
        result = json.loads(raw)
        cat = result.get("category", "")
        if cat in categories:
            return cat
        # 부분 일치 시도
        for c in categories:
            if c in raw:
                return c
        return categories[-1]  # 매칭 실패 시 마지막 카테고리 반환
    except (json.JSONDecodeError, KeyError):
        for c in categories:
            if c in raw:
                return c
        return categories[-1]


def evaluate_classification(scenarios: list[dict], categories: list[str]) -> dict:
    """시나리오 리스트로 분류 성능 계산

    Args:
        scenarios: [{"text", "gold_category"}, ...]
        categories: ["카테고리1", "카테고리2", ...]

    Returns:
        {"f1_macro", "accuracy", "report"}
    """
    gold_labels = []
    pred_labels = []

    for i, s in enumerate(scenarios, 1):
        print(f"  [{i}/{len(scenarios)}] 분류중...")
        pred = classify_one(s["text"], categories)
        gold = s["gold_category"]
        gold_labels.append(gold)
        pred_labels.append(pred)
        match = "O" if gold == pred else "X"
        print(f"    정답: {gold}, 예측: {pred} {match}")

    f1 = f1_score(gold_labels, pred_labels, average="macro", zero_division=0)
    acc = accuracy_score(gold_labels, pred_labels)
    report = classification_report(
        gold_labels, pred_labels, zero_division=0
    )

    return {
        "f1_macro": round(f1, 4),
        "accuracy": round(acc, 4),
        "report": report,
    }


# -- 테스트 실행 --
if __name__ == "__main__":
    # 고객지원 문의 분류 시나리오 (6건)
    categories = ["배송", "환불", "교환", "품질", "기타"]

    scenarios = [
        {
            "text": "주문한 지 일주일이 넘었는데 아직 배송이 안 왔어요. 언제 오나요?",
            "gold_category": "배송",
        },
        {
            "text": "제품을 받았는데 마음에 안 들어서 환불하고 싶습니다. 절차가 어떻게 되나요?",
            "gold_category": "환불",
        },
        {
            "text": "사이즈가 맞지 않아서 다른 사이즈로 교환하고 싶습니다.",
            "gold_category": "교환",
        },
        {
            "text": "제품을 개봉했더니 표면에 스크래치가 있습니다. 불량인 것 같아요.",
            "gold_category": "품질",
        },
        {
            "text": "택배 기사가 부재중이라 경비실에 맡겼다는데 경비실에 없다고 합니다.",
            "gold_category": "배송",
        },
        {
            "text": "결제했는데 취소하고 카드 환불받을 수 있나요?",
            "gold_category": "환불",
        },
    ]

    print("=" * 50)
    print("  mini-PoC 텍스트 분류 평가 (고객지원)")
    print("=" * 50)

    result = evaluate_classification(scenarios, categories)
    print(f"\n  F1 (Macro): {result['f1_macro']}")
    print(f"  Accuracy:   {result['accuracy']}")
    threshold = 0.60  # 6건 소규모 테스트이므로 낮은 기준
    status = "PASS" if result["f1_macro"] >= threshold else "FAIL"
    print(f"  {status} (기준: F1 >= {threshold})")
    print("=" * 50)
    print("\n분류 리포트:")
    print(result["report"])
```

### 7-2. 실행 방법

```bash
cd ~/mini_poc
python evaluate_classification.py

# 기대 출력 (값은 실행 시마다 달라질 수 있음):
# ==================================================
#   mini-PoC 텍스트 분류 평가 (고객지원)
# ==================================================
#   [1/6] 분류중...
#     정답: 배송, 예측: 배송 O
#   [2/6] 분류중...
#     정답: 환불, 예측: 환불 O
#   [3/6] 분류중...
#     정답: 교환, 예측: 교환 O
#   [4/6] 분류중...
#     정답: 품질, 예측: 품질 O
#   [5/6] 분류중...
#     정답: 배송, 예측: 배송 O
#   [6/6] 분류중...
#     정답: 환불, 예측: 환불 O
#
#   F1 (Macro): 1.0
#   Accuracy:   1.0
#   PASS (기준: F1 >= 0.60)
# ==================================================
```

> **참고**: 위 6건은 명확한 예시이므로 높은 점수가 나옵니다.
> 실제 PoC에서는 모호한 경계 사례를 포함시켜 현실적인 성능을 측정해야 합니다.
> 최소 100건 이상의 테스트 데이터로 평가하는 것을 권장합니다.

### 7-3. PoC 확장 방법

위 기본 스크립트를 본인 도메인에 맞게 확장합니다.

```
확장 단계:
1. scenarios 리스트에 본인 도메인 데이터 추가 (최소 100건)
2. categories를 본인 도메인 카테고리로 변경
3. system 프롬프트에 도메인 맥락 추가
4. 필요 시 few-shot 예시를 프롬프트에 포함
5. 결과 분석 후 LoRA 파인튜닝 여부 판단
```

**도메인별 system 프롬프트 예시**:

```python
# 의료 분류
system_medical = (
    "당신은 의료 상담 분류 전문가입니다.\n"
    "환자의 상담 내용을 다음 진료과 중 하나로 분류하세요: "
    "[내과, 외과, 정형외과, 피부과, 이비인후과, 기타]\n"
    '반드시 JSON으로만 응답: {"category": "진료과명"}'
)

# 법률 분류
system_legal = (
    "당신은 법률 상담 분류 전문가입니다.\n"
    "상담 내용을 다음 법률 분야 중 하나로 분류하세요: "
    "[민사, 형사, 가사, 행정, 노동, 기타]\n"
    '반드시 JSON으로만 응답: {"category": "법률분야명"}'
)

# 금융 센티먼트
system_finance = (
    "당신은 금융 뉴스 센티먼트 분석 전문가입니다.\n"
    "뉴스 기사를 다음 센티먼트 중 하나로 분류하세요: "
    "[긍정, 부정, 중립]\n"
    '반드시 JSON으로만 응답: {"category": "센티먼트"}'
)
```

---

## 8. 의사결정 플로우차트

```
도메인별 mini-PoC 실행
        |
        v
  목표 지표 달성?
   +----+----+
   | Yes     | No
   v         v
  Pass    목표의 90% 이상?
   |      +----+----+
   |      | Yes     | No
   |      v         v
   |   Conditional  Fail
   |      |         |
   |      v         v
   |   데이터 증강   대안 전략 수립
   |   프롬프트 튜닝  +- 더 큰 모델?
   |   2주 후 재검증  +- 도메인 특화 모델?
   |      |         +- 전처리 강화?
   |      v              |
   |   재검증 결과        v
   |   Pass?         대안 mini-PoC
   |   +--+--+          |
   |   Yes   No         v
   |   |     +-->  Go/No-Go 재판정
   |   |
   v   v
  본 프로젝트 전환
  전체 데이터로 확대
```

---

## 9. 시나리오별 대응 전략

### 시나리오 A: Pass (목표 달성)

```
-> 최상의 시나리오
-> 동일 모델 + 데이터 확대로 본 프로젝트 진행
-> LoRA 파인튜닝으로 추가 성능 개선 시도
-> 본 프로젝트 전환 가이드(G-27) 참조
```

### 시나리오 B: Conditional (목표 근접)

```
-> 가장 흔한 시나리오
-> 오류 패턴 분석 후 개선 방향 수립
-> 1차: 프롬프트 개선 (few-shot 추가, 지시문 구체화)
-> 2차: 데이터 증강 (라벨링 추가, 경계 사례 보강)
-> 3차: LoRA 파인튜닝 (학습 데이터 300건 이상)
-> 2주 내 재검증 후 최종 판정
```

### 시나리오 C: Fail (목표 미달)

```
-> 근본 원인 분석이 핵심
-> 원인 1: 데이터 품질 문제 → 라벨링 재검토, 전처리 강화
-> 원인 2: 모델 능력 한계 → 더 큰 모델(70B급) 또는 도메인 특화 모델 검토
-> 원인 3: 태스크 정의 문제 → 카테고리 재설계, 작업 범위 축소
-> Go/No-Go 판정 후 프로젝트 전략 재수립
```

---

## 10. 트러블슈팅

| # | 증상 | 원인 | 해결 방법 |
|---|------|------|----------|
| T-01 | `ModuleNotFoundError: sklearn` | scikit-learn 미설치 | `pip install scikit-learn` |
| T-02 | `ConnectionError: localhost:11434` | Ollama가 실행되지 않음 | `ollama serve` 실행 |
| T-03 | `ConnectionError: localhost:8000` | vLLM 서버가 실행되지 않음 | vLLM 서버 시작 확인 |
| T-04 | F1이 매번 다름 | LLM은 비결정적 | 정상. temperature=0.1이어도 완전히 동일하지 않음. 3회 평균 사용 |
| T-05 | `json.JSONDecodeError` | 모델이 JSON 형식을 지키지 않음 | 프롬프트에 JSON 예시 추가, 파싱 fallback 구현 |
| T-06 | `KeyError: 'choices'` | API 경로 또는 모델명 오류 | API URL과 모델명 확인. `vllm 서버 상태 확인` |
| T-07 | 분류 결과가 카테고리에 없음 | 모델이 지정 카테고리 외의 답변 생성 | system 프롬프트에 카테고리 목록 재강조. 파싱 시 부분 일치 로직 추가 |
| T-08 | 모든 입력에 동일 카테고리 | 프롬프트 편향 또는 모델 한계 | 프롬프트 재설계, few-shot 예시 추가, 더 큰 모델 시도 |

---

> **핵심 요약**: mini-PoC는 "이 도메인에 이 모델을 적용할 수 있는가?"에 대한 정량적 답을 얻는 과정입니다.
> 도메인당 3~5일을 투자하여 Pass/Conditional/Fail 판정을 내리고, 그 결과를 근거로 본 프로젝트 전환 여부를 결정하세요.
> 판정 기준은 반드시 사전에 확정하고, 결과에 따라 유연하게 전략을 조정합니다.
