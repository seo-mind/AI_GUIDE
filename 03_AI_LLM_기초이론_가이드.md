# AI / LLM(엘엘엠, Large Language Model) 기초이론 — 개발자를 위한 입문 가이드

> **목적**: 개발자가 AI·LLM 핵심 개념을 빠르게 습득하고, 오픈소스 LLM으로 첫 실습을 수행
> **실습 모델**: Llama 3.2-3B-Instruct (로컬) → 프로덕션: Llama 3.1-8B-Instruct (GPU 서버)

---

## 목차

1. [AI → ML → DL → LLM 계보](#1-ai--ml--dl--llm-계보)
2. [Transformer 아키텍처 핵심](#2-transformer-아키텍처-핵심)
3. [오픈소스 LLM 모델](#3-오픈소스-llm-모델)
4. [Java ↔ Python 대응표](#4-java--python-대응표)
5. [LLM 핵심 파라미터](#5-llm-핵심-파라미터)
6. [프롬프트 엔지니어링 기초](#6-프롬프트-엔지니어링-기초)
7. [vLLM/Transformers로 첫 실습](#7-vllmtransformers로-첫-실습)
8. [실습 과제](#8-실습-과제)

---

## 0. 사전 준비 (실습 시작 전 확인)

### 0-1. 필수 소프트웨어 확인

아래 항목을 실습 시작 전에 확인하세요. 하나라도 안 되면 Python 환경설정 가이드를 먼저 참고합니다.

| # | 항목 | 확인 명령어 | ✅ 기대 출력 |
|---|------|-----------|------------|
| 1 | Python 설치 | `python --version` | `Python 3.10.x` 이상 |
| 2 | pip 동작 | `pip --version` | `pip 24.x from ...` |
| 3 | GPU 확인 | `nvidia-smi` | GPU 정보 출력 (GPU 없으면 CPU로도 가능) |
| 4 | 네트워크 | `curl http://localhost:8000/health` | 서버 상태 응답 |

```bash
# 한번에 확인하기 — 아래 명령어를 터미널에 복사하세요
python --version; pip --version; nvidia-smi
```

> ✅ **기대 출력 예시**:
> ```
> Python 3.10.11
> pip 24.0 from /usr/lib/python3/dist-packages/pip (python 3.10)
> (GPU 정보 출력)
> ```

> **Windows PowerShell**: Windows 환경에서는 `python --version; pip --version; nvidia-smi` 동일하게 사용 가능합니다.

### 0-2. 실습용 프로젝트 폴더 생성

```bash
mkdir -p ~/Projects/ai-education/practice
cd ~/Projects/ai-education/practice
python -m venv venv
source venv/bin/activate
pip install requests openai transformers torch
```

> ✅ **기대 출력** (`pip install` 완료 시):
> ```
> Successfully installed requests-2.31.0 openai-1.x.x ...
> ```

> **Windows PowerShell**: `python -m venv venv && venv\Scripts\activate`로 가상환경을 활성화하세요.

📁 **저장 위치**: `~/Projects/ai-education/practice/` — 실습 코드를 여기에 저장합니다.

### 0-3. 모델 서버 시작

```bash
# 터미널 1: vLLM으로 Llama 3.2-3B 실행 (서버 시작)
pip install vllm
vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000
```

> GPU가 없는 경우 Transformers로 직접 실행할 수 있습니다:
> ```python
> from transformers import pipeline
> pipe = pipeline("text-generation", model="meta-llama/Llama-3.2-3B-Instruct")
> print(pipe("테스트: 1+1은?", max_new_tokens=50)[0]["generated_text"])
> ```

> ⚠️ **안 되면?**: 아래 [트러블슈팅](#트러블슈팅) 섹션을 확인하세요.

---

## 1. AI → ML → DL → LLM 계보

### 1-1. 전체 계보도

```
AI (인공지능, 1956~)
 └── ML (머신러닝, 1980s~)
      ├── 전통 ML: SVM, Random Forest, XGBoost
      │    └── 정형 데이터(표, 수치) 처리에 강함
      └── DL (딥러닝, 2012~)
           ├── CNN: 이미지 인식 (ResNet, YOLO)
           ├── RNN/LSTM: 순차 데이터 (시계열, 번역)
           └── Transformer (2017~)
                ├── Encoder 계열: BERT (분류, 임베딩)
                ├── Encoder-Decoder: T5 (번역, 요약)
                └── Decoder-Only: GPT, Llama, Mistral 등
                     └── LLM (대규모 언어모델)
                          └── Llama 3.1-8B-Instruct 등
```

### 1-2. 개발자 관점에서 보는 AI

| Java/Spring 세계 | AI/ML 세계 | 비유 |
|------------------|-----------|------|
| `if-else` 비즈니스 로직 | 학습된 가중치(weight)가 판단 | 규칙 vs 학습 |
| DTO/Entity 설계 | 데이터셋 + 레이블 설계 | 구조 정의 |
| JUnit 테스트 | 평가 지표 (QWK, BLEU, F1) | 품질 검증 |
| Maven 의존성 | pip 라이브러리 (torch, transformers) | 패키지 관리 |
| 배포 (jar/war) | 모델 서빙 (vLLM, Transformers) | 프로덕션 |
| @RestController | FastAPI(패스트에이피아이) @app.post() | API(에이피아이, Application Programming Interface) 엔드포인트 |

### 1-3. 왜 LLM인가?

기존 ML 방식 (SVM, BERT fine-tuning) 대비 LLM의 장점:

```
[기존 방식]  데이터 수집 → 라벨링 → 학습 → 평가 → 배포  (수개월)
[LLM 방식]   프롬프트 설계 → 테스트 → (선택) 파인튜닝 → 배포  (수일~수주)
```

- **프롬프트만으로 동작**: 평가 기준을 프롬프트에 넣으면 바로 분류/평가 가능
- **범용성**: 같은 모델로 분류, 생성, 대화, 추천 모두 수행
- **빠른 프로토타이핑**: 소규모 모델로 구조를 잡고, 대형 모델에서 품질 확보

### 1-4. 토큰화(Tokenization) 이해

LLM은 텍스트를 **토큰** 단위로 처리합니다.

```
입력: "사용자의 입력을 분석해주세요"
토큰화 예시: ["사용자", "의", " 입", "력을", " 분", "석", "해", "주세요"]
토큰 ID:    [12847, 234, 8921, 4532, 7821, 3421, 892, 15632]
```

**한국어 토큰화 특징**:
- 영어보다 토큰 수가 많음 (같은 의미라도 1.5~2배)
- BPE(Byte Pair Encoding) 기반: 자주 나오는 문자열을 하나의 토큰으로
- 모델마다 토크나이저가 다르므로 한국어 토큰화 효율이 다름

```python
# 토큰 수 확인 예시 (Colab 또는 로컬에서 실행)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")

text_ko = "사용자의 입력을 분석해주세요"
text_en = "Please analyze the user's input"

print(f"한국어: {len(tokenizer.encode(text_ko))} 토큰")  # ~8 토큰
print(f"영어:   {len(tokenizer.encode(text_en))} 토큰")  # ~6 토큰
```

### 1-5. 임베딩(Embedding) 이해

토큰을 **고차원 벡터**로 변환하는 과정입니다.

```
"수학" → [0.23, -0.15, 0.87, ..., 0.42]  (4096차원)
"산수" → [0.21, -0.14, 0.85, ..., 0.40]  (의미 유사 → 벡터 유사)
"영어" → [0.91, 0.33, -0.22, ..., 0.15]  (의미 다름 → 벡터 다름)
```

**RAG(검색증강생성)에서 임베딩 활용**:
```
[참조 문서]   → 임베딩 → 벡터 DB(FAISS/ChromaDB) 저장
[사용자 질문] → 임베딩 → 벡터 DB에서 유사 문서 검색
                          → 검색된 문서 + 질문 → LLM → 답변 생성
```

---

## 2. Transformer(트랜스포머) 아키텍처 핵심

### 2-1. Attention is All You Need (2017)

Transformer의 핵심 아이디어: **Self-Attention(셀프어텐션, 자기주의 메커니즘)**

```
기존 RNN: 순차적 처리 → 긴 문장에서 앞부분 정보 손실
Transformer: 모든 위치를 동시에 참조 → 병렬 처리 + 장거리 의존성 포착
```

### 2-2. Self-Attention 시각적 설명

```
입력: "사용자가 삼각형의 넓이를 구했다"

            사용자가  삼각형의   넓이를   구했다
 사용자가    0.15     0.10     0.05    0.70  ← "사용자가"는 "구했다"와 강하게 연결
 삼각형의    0.05     0.20     0.65    0.10  ← "삼각형의"는 "넓이를"과 강하게 연결
 넓이를      0.05     0.60     0.15    0.20
 구했다      0.65     0.10     0.15    0.10  ← "구했다"는 "사용자가"와 강하게 연결

→ 모델이 문맥을 이해하는 방식: 단어 간 관계를 수치화
```

**Java 비유**: Attention은 `HashMap<String, Double>` 같은 것. 각 단어가 다른 모든 단어에 대해 "얼마나 관련 있는지"를 점수로 계산합니다.

### 2-3. Encoder vs Decoder

```
[Encoder-Only] BERT 계열
  - 입력 전체를 양방향으로 봄
  - 분류, 임베딩에 적합
  - 예: 문장 유사도, 감성 분석

[Decoder-Only] GPT, Llama 계열
  - 왼쪽→오른쪽 방향으로만 봄 (자동회귀)
  - 텍스트 생성에 적합
  - 예: 분석 의견 생성, 콘텐츠 생성, 대화

[Encoder-Decoder] T5 계열
  - 입력(Encoder)과 출력(Decoder) 분리
  - 번역, 요약에 적합
```

**Decoder-Only가 많이 사용되는 이유**:
1. 분석 "의견"을 자연어로 생성해야 함
2. 콘텐츠를 새로 "생성"해야 함
3. 사용자와 "대화"해야 함
4. → 모두 **텍스트 생성** 태스크 → Decoder-Only가 최적

### 2-4. 모델 크기와 성능

```
파라미터 수(Billion)   예시 모델                     용도
─────────────────────────────────────────────────────────
  1B~3B              Llama 3.2-3B (실습용)          빠른 프로토타이핑
  7B~8B              Llama 3.1-8B                   경량 프로덕션
  13B~14B            Llama 2-13B                    중간 규모
  70B+               Llama 3.1-70B                  고품질 프로덕션
─────────────────────────────────────────────────────────
실습: 3B로 구조 학습 → 프로덕션: 8B 이상으로 품질 확보
```

> **핵심 인사이트**: 소형 모델(3B)로 프롬프트 구조를 잡고, 대형 모델(8B+)에서 실행하면 품질이 크게 향상됩니다.
> 실습에서는 3B로 빠르게 반복 실험하고, 프로덕션 배포 시 8B 이상으로 전환합니다.

---

## 3. 오픈소스 LLM 모델

### 3-1. 오픈소스 LLM 생태계

- Meta, Google, Mistral 등이 고성능 오픈소스 LLM을 공개
- 한국어 + 영어 + 코드 등 다국어 학습 데이터로 사전학습
- 다양한 오픈소스 라이선스 → 상용 이용 가능한 모델 다수
- 활발한 커뮤니티 → 파인튜닝, 양자화 등 풍부한 생태계

### 3-2. Llama 모델 라인업

| 모델 | 파라미터 | VRAM(브이램, Video RAM) 요구 | 용도 |
|------|---------|----------|------|
| **Llama 3.2-3B-Instruct** | 30억 | 4~6GB (CPU 가능) | 실습·프로토타입 |
| **Llama 3.2-3B-Instruct** (Colab) | 30억 | 4~6GB | HF Transformers 학습 |
| **Llama 3.1-8B-Instruct** | 80억 | 16~20GB | 프로덕션 배포 |

### 3-3. 오픈소스 LLM 비교

| 항목 | Llama 3.1-8B | Mistral-7B | GPT-4o |
|------|-------------|-------------|--------|
| 한국어 성능 | 상 | 중상 | 최상 |
| 라이선스 | Llama License | Apache 2.0 | 상용 API |
| 온프레미스 | 가능 | 가능 | 불가 |
| 파인튜닝 | LoRA(로라, Low-Rank Adaptation)/QLoRA(큐로라, Quantized Low-Rank Adaptation) 지원 | 지원 | 불가 |
| 데이터 보안 | 높음 (로컬 실행) | 높음 (로컬 실행) | 낮음 (데이터 외부 전송) |
| 기술 지원 | 커뮤니티 | 커뮤니티 | OpenAI |

> **오픈소스 LLM을 선택하는 핵심 이유**:
> 1. 온프레미스 배포 가능 → 데이터 보안 확보
> 2. 파인튜닝으로 도메인 특화 가능
> 3. 라이선스 이슈 최소화
> 4. 커뮤니티 기반 빠른 발전

### 3-4. 실습 환경별 모델 매핑

```
┌─────────────────────────────────────────────────────────┐
│  모델 사용 흐름                                          │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  로컬 실습 (vLLM/Transformers)                           │
│  ┌──────────────────────────┐                           │
│  │ Llama 3.2-3B (로컬)      │  RAM 8GB, CPU만으로 실행  │
│  │ 프롬프트 구조 학습        │  빠른 반복 실험에 최적    │
│  └──────────────────────────┘                           │
│           ↓                                             │
│  Google Colab GPU 실습                                   │
│  ┌──────────────────────────┐                           │
│  │ Llama 3.2-3B (Colab)     │  T4 GPU + Transformers   │
│  │ 파인튜닝 실습             │  QLoRA 실제 학습 체험     │
│  └──────────────────────────┘                           │
│           ↓                                             │
│  프로덕션 (GPU 서버)                                     │
│  ┌──────────────────────────┐                           │
│  │ Llama 3.1-8B (vLLM)      │  GPU 서버               │
│  │ 고품질 추론               │  실서비스 배포           │
│  └──────────────────────────┘                           │
└─────────────────────────────────────────────────────────┘
```

---

## 4. Java ↔ Python 대응표 (참고)

### 4-1. 개발 패러다임 비교

| 항목 | Java (Spring Boot) | Python (FastAPI) |
|------|-------------------|-----------------|
| 타입 시스템 | 정적 타입 (컴파일) | 동적 타입 + 타입 힌트 |
| 패키지 관리 | Maven / Gradle | pip / poetry |
| 프로젝트 구조 | src/main/java/... | src/ or 단일 파일 |
| 웹 프레임워크 | Spring Boot | FastAPI |
| API 문서 | Swagger (springdoc) | Swagger (자동 생성) |
| DI | @Autowired, @Component | Depends() |
| ORM | JPA / Hibernate | SQLAlchemy |
| 테스트 | JUnit + Mockito | pytest |
| 빌드/실행 | mvn spring-boot:run | uvicorn main:app |

### 4-2. 데이터 타입 대응

```java
// Java
Map<String, Object> data = new HashMap<>();
List<String> subjects = List.of("도메인A", "도메인B", "도메인C");
Optional<String> result = Optional.ofNullable(value);
record ScoringResult(int score, String feedback) {}
```

```python
# Python 대응
data: dict[str, Any] = {}
subjects: list[str] = ["도메인A", "도메인B", "도메인C"]
result: str | None = value  # Optional 대응
@dataclass
class ScoringResult:
    score: int
    feedback: str
```

### 4-3. HTTP 서버 비교

**Spring Boot Controller:**
```java
@RestController
@RequestMapping("/api/scoring")
public class ScoringController {

    @Autowired
    private ScoringService scoringService;

    @PostMapping("/grade")
    public ResponseEntity<ScoringResponse> grade(
            @RequestBody ScoringRequest request) {
        ScoringResponse result = scoringService.grade(request);
        return ResponseEntity.ok(result);
    }
}
```

#### 🐍 Python(FastAPI) 버전

```python
# Python (FastAPI)
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class ScoringRequest(BaseModel):
    subject: str
    student_answer: str

class ScoringResponse(BaseModel):
    score: int
    feedback: str

@app.post("/api/scoring/grade")
async def grade(request: ScoringRequest) -> ScoringResponse:
    # AI 채점 로직
    return ScoringResponse(score=4, feedback="정답입니다")
```

**FastAPI 대응:**
```python
from fastapi import FastAPI, Depends
from pydantic import BaseModel

app = FastAPI()

class ScoringRequest(BaseModel):    # Java의 DTO에 해당
    subject: str                    # @NotNull String subject
    question: str
    student_answer: str
    rubric: str

class ScoringResponse(BaseModel):
    score: int
    feedback: str
    qwk: float | None = None

@app.post("/api/scoring/grade")     # @PostMapping 대응
async def grade(
    request: ScoringRequest,        # @RequestBody 대응 (자동 역직렬화)
    engine: ScoringEngine = Depends(get_engine)  # @Autowired 대응
) -> ScoringResponse:
    result = await engine.grade(request)
    return result
```

### 4-4. 비동기 처리 비교

```java
// Java: CompletableFuture
CompletableFuture<ScoringResult> future = CompletableFuture.supplyAsync(() -> {
    return scoringService.grade(request);
});
ScoringResult result = future.get(60, TimeUnit.SECONDS);
```

#### 🐍 Python 버전

```python
# Python: asyncio
import asyncio

async def score_async(request):
    result = await scoring_service.grade(request)  # 비동기 호출
    return result

# 타임아웃 포함
result = await asyncio.wait_for(score_async(request), timeout=60)
```

```python
# Python: async/await
async def grade(request: ScoringRequest) -> ScoringResult:
    result = await scoring_engine.grade(request)  # 비동기 대기
    return result

# 여러 채점을 동시에
results = await asyncio.gather(
    grade(req1), grade(req2), grade(req3)
)
```

### 4-5. 프로젝트 구조 비교

```
[Java Spring Boot]                    [Python FastAPI]
my-app/                               my-app/
├── pom.xml                           ├── requirements.txt   (pom.xml 대응)
├── src/                              ├── src/
│   ├── main/                         │   ├── main.py         (Application.java)
│   │   ├── java/com/myapp/          │   ├── scoring/
│   │   │   ├── controller/          │   │   ├── engine.py    (Service 대응)
│   │   │   ├── service/             │   │   └── models.py    (DTO 대응)
│   │   │   ├── dto/                 │   ├── rag/
│   │   │   └── config/             │   │   └── pipeline.py
│   │   └── resources/              │   └── config/
│   │       └── application.yml     │       └── settings.py   (yml 대응)
│   └── test/                        └── tests/
│       └── java/                        ├── test_scoring.py
│           └── ...Test.java             └── test_rag.py
```

---

## 5. LLM 핵심 파라미터

### 5-1. 생성 파라미터 이해

| 파라미터 | 범위 | 역할 | Java 비유 |
|---------|------|------|----------|
| `temperature` | 0.0~2.0 | 출력 다양성 조절 | Random seed의 범위 |
| `top_p` | 0.0~1.0 | 누적 확률 기반 토큰 선택 | 상위 N% 필터 |
| `top_k` | 1~100 | 상위 K개 토큰만 고려 | TOP-K 쿼리 |
| `max_tokens` | 1~4096+ | 최대 생성 길이 | String.substring(0, max) |
| `stop` | 문자열[] | 생성 중단 토큰 | break 조건 |

### 5-2. temperature(템퍼러처) 이해

```
temperature = 0.0 (결정적)
  "2+3의 답은" → "5" (항상 동일)
  → 평가, 분류에 적합

temperature = 0.7 (적당한 다양성)
  "오늘 날씨가" → "좋다" / "맑다" / "화창하다" (다양한 표현)
  → 대화, 콘텐츠 생성에 적합

temperature = 1.5 (높은 다양성)
  "오늘 날씨가" → "보라색이다" / 예측 불가한 출력
  → 프로덕션에서는 사용하지 않음
```

### 5-3. 태스크별 권장 설정

```python
# 자동 분류/평가 — 일관성이 핵심
SCORING_PARAMS = {
    "temperature": 0.1,    # 거의 결정적
    "top_p": 0.9,
    "max_tokens": 512,     # 평가 의견 충분
    "stop": ["---"]
}

# AI 대화 — 자연스러운 대화
TUTOR_PARAMS = {
    "temperature": 0.7,    # 적당한 다양성
    "top_p": 0.9,
    "max_tokens": 1024,    # 설명이 길 수 있음
}

# 콘텐츠 자동생성 — 창의적 생성
GENERATION_PARAMS = {
    "temperature": 0.8,    # 다양한 콘텐츠 생성
    "top_p": 0.95,
    "max_tokens": 2048,    # 콘텐츠 + 해설
}
```

### 5-4. System / User / Assistant 역할

LLM API 호출 시 **메시지 역할(role)** 구분:

```python
messages = [
    {
        "role": "system",      # 시스템 지시 (평가 기준, 역할 정의)
        "content": """당신은 수학 문제 평가 전문가입니다.
        아래 평가 기준에 따라 답안을 0~4점으로 평가하세요.
        반드시 JSON 형식으로 응답하세요."""
    },
    {
        "role": "user",        # 사용자 입력 (평가할 답안)
        "content": """
        [문항] 삼각형의 넓이를 구하시오. (밑변 6cm, 높이 4cm)
        [답안] 6 곱하기 4는 24이고, 2로 나누면 12입니다.
        [평가 기준] 4점: 공식 적용 + 정답(12cm²), 3점: 과정 맞으나 단위 누락
        """
    },
    {
        "role": "assistant",   # AI 응답 (평가 결과)
        "content": ""          # 모델이 이 부분을 생성
    }
]
```

**Java 비유**: System은 `@Configuration` 클래스, User는 `@RequestBody`, Assistant는 `ResponseEntity.body()`

---

## 6. 프롬프트 엔지니어링 기초

### 6-1. 프롬프트의 구조

```
┌─────────────────────────────────────────┐
│ System Prompt (시스템 지시)              │
│ ├── 역할 정의: "당신은 평가 전문가"      │
│ ├── 규칙: 평가 기준, 출력 형식           │
│ └── 제약: JSON 출력, 점수 범위           │
├─────────────────────────────────────────┤
│ User Prompt (사용자 입력)               │
│ ├── 맥락: 도메인, 카테고리              │
│ ├── 문항: 문제 텍스트                   │
│ ├── 답안: 평가 대상                     │
│ └── 평가 기준: 기준표                   │
├─────────────────────────────────────────┤
│ Assistant (모델 출력)                   │
│ └── {"score": 4, "feedback": "..."}    │
└─────────────────────────────────────────┘
```

### 6-2. 좋은 프롬프트 작성법

**원칙 1: 구체적으로 지시**
```
❌ "답안을 평가해줘"
✅ "아래 평가 기준에 따라 0~4점으로 평가하고,
    JSON 형식 {"score": 정수, "feedback": "근거"}으로 응답하세요"
```

**원칙 2: 출력 형식 명시**
```
❌ "점수를 알려줘"
✅ "반드시 아래 JSON 형식으로만 응답하세요:
    {\"score\": <0-4>, \"feedback\": \"<50자 이내 평가 근거>\"}"
```

**원칙 3: Few-Shot 예시 제공**
```
❌ 규칙만 설명
✅ 규칙 + 예시 2~3개 포함

[예시 1]
문항: 10+5는?
답안: 15
평가: {"score": 4, "feedback": "정확한 덧셈 결과"}

[예시 2]
문항: 10+5는?
답안: 14
평가: {"score": 1, "feedback": "계산 오류, 정답은 15"}
```

### 6-3. 프롬프트 디버깅

```python
# 프롬프트 테스트 반복 패턴
def test_prompt(prompt, test_cases):
    """프롬프트를 여러 테스트 케이스에 적용하고 결과 확인"""
    results = []
    for case in test_cases:
        response = call_llm(prompt, case["input"])
        expected = case["expected_score"]
        actual = parse_score(response)
        match = actual == expected
        results.append({
            "input": case["input"][:50],
            "expected": expected,
            "actual": actual,
            "match": "✅" if match else "❌"
        })
    accuracy = sum(1 for r in results if "✅" in r["match"]) / len(results)
    print(f"정확도: {accuracy:.1%}")
    return results
```

---

## 7. vLLM/Transformers로 첫 실습

### 7-1. vLLM 설치

```bash
# pip로 vLLM 설치
pip install vllm

# 또는 Transformers만으로도 실행 가능
pip install transformers torch accelerate
```

### 7-2. 모델 다운로드 및 서버 시작

```bash
# vLLM으로 Llama 3.2-3B 서버 시작 (모델 자동 다운로드)
vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000
```

> ✅ **기대 출력**:
> ```
> INFO:     Started server process
> INFO:     Uvicorn running on http://0.0.0.0:8000
> ```

```bash
# GPU 확인
nvidia-smi
```

> ✅ **기대 출력**:
> ```
> GPU 정보와 메모리 사용량이 출력됩니다
> ```

```bash
# 바로 대화 테스트 (OpenAI 호환 API)
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.2-3B-Instruct", "messages": [{"role": "user", "content": "안녕하세요!"}], "max_tokens": 100}'
```

> ✅ **기대 출력** (JSON 응답이 나오면 성공):
> ```json
> {"choices":[{"message":{"role":"assistant","content":"안녕하세요! 무엇을 도와드릴까요?"}}]}
> ```

### 7-3. Python에서 LLM 호출

📁 **저장 위치**: `~/Projects/ai-education/practice/first_call.py`

> **이 파일의 역할**: OpenAI 호환 API를 통해 오픈소스 LLM을 처음 호출하고, 간단한 대화/평가/temperature 비교 테스트를 수행하는 입문 실습 스크립트입니다.

```python
"""
OpenAI 호환 API를 통한 오픈소스 LLM 첫 호출
실습 코드 — 복사하여 바로 실행 가능
"""
import requests
import json

import os
LLM_URL = os.getenv("LLM_URL", "http://localhost:8000") + "/v1/chat/completions"
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"

def call_llm(prompt: str, system: str = "", temperature: float = 0.1) -> str:
    """LLM에 프롬프트를 전송하고 응답을 반환"""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.9,
        "max_tokens": 512
    }
    response = requests.post(LLM_URL, json=payload)
    return response.json()["choices"][0]["message"]["content"]

# ── 테스트 1: 간단한 대화 ──
print("=== 대화 테스트 ===")
result = call_llm("대한민국의 수도는 어디인가요?")
print(result)

# ── 테스트 2: 평가 프롬프트 ──
print("\n=== 평가 테스트 ===")
system_prompt = """당신은 수학 문제 평가 전문가입니다.
답안을 0~4점으로 평가하고, JSON으로 응답하세요.
형식: {"score": 정수, "feedback": "평가 근거"}"""

user_prompt = """[문항] 삼각형의 넓이 공식을 쓰시오.
[정답] (밑변 × 높이) ÷ 2
[답안] 밑변 곱하기 높이를 2로 나눕니다
[평가 기준] 4점: 공식 정확, 3점: 의미 맞으나 기호 미사용, 2점: 부분 정답"""

result = call_llm(user_prompt, system=system_prompt)
print(result)

# ── 테스트 3: temperature 비교 ──
print("\n=== Temperature 비교 ===")
for temp in [0.0, 0.5, 1.0]:
    result = call_llm(
        "분수를 쉽게 설명해주세요. 한 문장으로.",
        temperature=temp
    )
    print(f"temp={temp}: {result.strip()[:80]}")
```

```bash
# 실행 명령어
cd ~/Projects/ai-education/practice
source venv/bin/activate
python first_call.py
```

> **Windows PowerShell**: `cd C:\Projects\ai-education\practice && venv\Scripts\activate && python first_call.py`

> ✅ **기대 출력** (내용은 매번 다를 수 있으나 아래 구조로 출력되면 성공):
> ```
> === 대화 테스트 ===
> 대한민국의 수도는 서울입니다.
>
> === 평가 테스트 ===
> 점수: 3
> 근거: 공식의 의미를 정확히 서술했으나 수학 기호(×, ÷) 미사용
> 피드백: 좋은 답변이에요! 수학 기호를 사용하면 더 정확해집니다.
>
> === Temperature 비교 ===
> temp=0.0: 분수는 전체를 똑같이 나눈 것 중 일부를 나타내는 수입니다.
> temp=0.5: 분수란 하나를 여러 조각으로 나눈 것 중 몇 개를 말하는 거예요.
> temp=1.0: 피자를 잘라서 한 조각을 먹으면 그게 바로 분수랍니다!
> ```

### 7-4. Chat API (대화 이력 유지)

📁 **저장 위치**: `~/Projects/ai-education/practice/chat_api.py`

> **이 파일의 역할**: OpenAI 호환 Chat API를 사용하여 대화 이력을 유지하면서 멀티턴 대화를 수행하는 실습 스크립트입니다.

```bash
# 실행 명령어
cd ~/Projects/ai-education/practice
source venv/bin/activate
python chat_api.py
```

> **Windows PowerShell**: `cd C:\Projects\ai-education\practice && venv\Scripts\activate && python chat_api.py`

```python
"""
OpenAI 호환 Chat API — 대화 이력을 유지하는 방식
"""
import os
import requests

LLM_URL = os.getenv("LLM_URL", "http://localhost:8000") + "/v1/chat/completions"
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"

def chat_with_llm(messages: list, temperature: float = 0.7) -> str:
    """대화 이력을 포함하여 LLM과 대화"""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
    }
    response = requests.post(LLM_URL, json=payload)
    return response.json()["choices"][0]["message"]["content"]

# 대화 세션 시뮬레이션
conversation = [
    {"role": "system", "content": "당신은 친절한 수학 도우미입니다. 쉬운 눈높이로 설명하세요."},
    {"role": "user", "content": "분수가 뭐예요?"}
]

# 1턴
reply1 = chat_with_llm(conversation)
print(f"AI: {reply1}")
conversation.append({"role": "assistant", "content": reply1})

# 2턴 (이전 대화를 기억)
conversation.append({"role": "user", "content": "그럼 1/2 + 1/3은 어떻게 계산해요?"})
reply2 = chat_with_llm(conversation)
print(f"AI: {reply2}")
```

---

## 8. 실습 과제

### 과제 1: LLM 평가 프롬프트 실행

```
목표: Section 7의 코드를 실행하고 평가 결과 확인
제출: 평가 결과 스크린샷 + 본인 소감 (1~2줄)

1. vLLM 또는 Transformers 설치 + 모델 준비
2. Python 환경 설정 (venv 생성)
3. 위 Section 7-3 코드 실행
4. 다른 도메인의 평가 프롬프트로 변경하여 재실행
```

### 과제 2: temperature 비교 실험

```
목표: temperature 값에 따른 출력 변화를 체감
제출: 각 temperature별 결과 3회씩 기록

실험 조건:
- temperature: 0.0, 0.3, 0.7, 1.0
- 프롬프트: "수학 문제를 하나 만들어주세요"
- 각 설정으로 3회 반복 실행
- 결과의 일관성/다양성을 표로 정리
```

### 과제 3: 다양한 도메인 프롬프트 설계

```
목표: 다양한 도메인별 평가 시스템 프롬프트 초안 작성
제출: 3개 이상 도메인별 system prompt (각 10줄 이내)

각 도메인 프롬프트에 포함할 내용:
1. 역할 정의 ("당신은 ○○ 도메인 평가 전문가입니다")
2. 평가 기준 (0~4점)
3. 출력 형식 (JSON)
4. 해당 도메인 특성 반영
```

### 과제 4: 코드 대응 실습

```
목표: Java Spring Boot 경험을 Python FastAPI로 전환
제출: 간단한 FastAPI 평가 API 1개

요구사항:
1. POST /api/scoring/grade 엔드포인트
2. Request: domain, question, answer, criteria
3. Response: score, feedback
4. 내부적으로 LLM API 호출
5. Swagger UI (/docs)에서 테스트 확인 스크린샷
```

---

## 부록: 용어집

| AI 용어 | 설명 | 개발자 세계 비유 |
|---------|------|---------------|
| 모델(Model) | 학습된 가중치 파일 | .jar 파일 (실행 가능한 결과물) |
| 파인튜닝 | 기존 모델에 추가 학습 | 라이브러리 커스터마이징 |
| LoRA | 적은 파라미터만 추가 학습 | AOP로 횡단 관심사 추가 |
| 프롬프트 | 모델에 보내는 입력 텍스트 | HTTP Request Body |
| 토큰 | 텍스트의 최소 처리 단위 | char 또는 String 토큰 |
| 임베딩 | 텍스트를 숫자 벡터로 변환 | hashCode() (의미 기반) |
| RAG(래그, Retrieval-Augmented Generation) | 검색 후 생성하는 패턴 | DB 조회 → 응답 조합 |
| vLLM(브이엘엘엠) | 고성능 LLM 서빙 서버 | Tomcat / Netty |
| QWK | 평가 일치도 지표 | JUnit 테스트 통과율 |
| Hallucination(할루시네이션, 환각) | 모델이 사실과 다른 내용 생성 | NullPointerException (예기치 않은 동작) |

---

---

## 트러블슈팅

| # | 증상 | 원인 | 해결 방법 |
|---|------|------|----------|
| 1 | `vllm` 설치 실패 | CUDA 버전 불일치 | `pip install vllm` 재시도, CUDA 12.x 확인 |
| 2 | `Connection refused` (서버 접근) | LLM 서버가 실행 중이 아님 | `vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000` 실행 |
| 3 | 모델 다운로드 중 멈춤 | 네트워크 불안정 또는 용량 부족 | 디스크 10GB 여유 확인, VPN 해제 후 재시도 |
| 4 | `python --version` 오류 | Python 미설치 | [python.org](https://python.org)에서 3.10+ 설치, "Add to PATH" 체크 |
| 5 | `ModuleNotFoundError: No module named 'requests'` | 가상환경에서 패키지 미설치 | `pip install requests openai` 재실행 (venv 활성화 확인) |
| 6 | `ConnectionError: Connection refused` (Python 코드) | LLM 서버가 꺼져 있음 | 터미널에서 vLLM 서버를 시작하세요 |
| 7 | 평가 결과에서 점수 파싱 실패 | 소형 모델의 출력 형식 불일치 | `temperature`를 0.0으로 낮추고, 프롬프트에 "반드시 아래 형식으로만" 강조 |
| 8 | 응답이 영어로 나옴 | 프롬프트에 한국어 지시 부족 | system 프롬프트 첫 줄에 "반드시 한국어로 답변하세요" 추가 |
| 9 | `CUDA out of memory` | GPU 메모리 부족 | 더 작은 모델 사용하거나 `--dtype half` 옵션 추가 |
| 10 | 응답이 너무 느림 (30초 이상) | RAM/GPU 부족 또는 다른 프로세스 점유 | 불필요한 프로그램 종료, GPU 사용 확인 (`nvidia-smi`) |

---

> **다음 단계**: Python 환경설정 가이드로 이동하여 실습 환경을 구축합니다.
> **참고**: 이 가이드의 이론은 이후 실습 전체에 걸쳐 반복 참조됩니다.
