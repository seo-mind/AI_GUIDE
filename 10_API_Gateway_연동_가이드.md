# API Gateway <-> AI 서비스 연동 가이드 (Java / Python)

> **목적**: API Gateway에서 Python AI 서비스를 호출하는 패턴 습득 (Java Spring Boot / Python FastAPI 선택)
> **모델**: Llama 3.2-3B-Instruct (vLLM 로컬, GPU 필요) → 프로덕션: Llama 3.1-8B-Instruct

---

## 목차

1. [연동 아키텍처 개요](#1-연동-아키텍처-개요)
2. [RestTemplate / WebClient -> FastAPI](#2-resttemplate--webclient--fastapi)
3. [SSE 스트리밍 연동](#3-sse-스트리밍-연동)
4. [docker-compose 통합 환경](#4-docker-compose-통합-환경)
5. [실전 예제: 분류 API 연동](#5-실전-예제-분류-api-연동)
6. [실습 과제](#6-실습-과제)

---

## 0. 사전 준비

### 필수 소프트웨어 체크

> Java 버전과 Python 버전 중 선택하세요.
> - Java 개발자: Java 17+ / Maven 필요 (아래 확인)
> - Python 개발자: Python 환경만으로 충분 (Java 설치 불필요)

```bash
# 1. Java 17+ 확인
java -version
# 기대 출력: openjdk version "17.0.x" 또는 이상

# 2. Maven 또는 Gradle 확인
mvn -version
# 기대 출력: Apache Maven 3.9.x

# 3. Python 3.10+ 확인
python --version
# 기대 출력: Python 3.10.x 이상

# 4. vLLM 서버 실행 확인
curl http://localhost:11434/v1/models
# 기대 출력: {"data":[...]} (Llama 모델 포함)
```

> vLLM 서버가 실행 중이지 않으면: `vllm serve meta-llama/Llama-3.2-3B-Instruct --port 11434` 명령으로 먼저 시작하세요.

### 프로젝트 폴더 구조 만들기

```bash
mkdir -p ~/projects/ai-service/gateway
cd ~/projects/ai-service/gateway

# Python 가상환경 생성 및 활성화
python -m venv venv
source venv/bin/activate

# FastAPI 패키지 설치
pip install fastapi uvicorn requests pydantic httpx scikit-learn
```

### Spring Boot 프로젝트 생성

```
1. 브라우저에서 https://start.spring.io/ 접속
2. 설정:
   - Project: Maven
   - Language: Java
   - Spring Boot: 3.2.x 이상
   - Group: com.example
   - Artifact: ai-gateway
   - Configuration: Yaml
   - Dependencies: Spring Web, Spring Reactive Web, Lombok
3. "GENERATE" 클릭 -> ZIP 파일 다운로드
4. 압축 해제 -> ~/projects/ai-service/gateway/ai-gateway/
5. IntelliJ IDEA 또는 VS Code로 열기
```

#### Python Gateway 선택 시

```bash
mkdir -p ~/projects/ai-service/gateway/api-gateway
cd ~/projects/ai-service/gateway/api-gateway
pip install fastapi uvicorn httpx tenacity
```

**Python 버전 폴더 구조**:
```
~/projects/ai-service/gateway/
  ├── api-gateway/               <- FastAPI Gateway (Python 버전)
  │   ├── main.py                # API 라우팅 + 인증
  │   ├── routers/
  │   │   ├── __init__.py        # 패키지 초기화
  │   │   ├── classification.py  # 분류 프록시
  │   │   └── chatbot.py         # 챗봇 SSE 프록시
  │   ├── requirements.txt
  │   └── Dockerfile
  ├── classification-service/    <- FastAPI 분류 서비스 (공통)
  │   ├── main.py
  │   ├── requirements.txt
  │   └── Dockerfile
  ├── chatbot-service/           <- FastAPI 대화 서비스 (공통)
  │   ├── main.py
  │   ├── requirements.txt
  │   └── Dockerfile
  └── docker-compose.yml
```

**최종 폴더 구조** (Java Gateway 선택 시):
```
~/projects/ai-service/gateway/
  ├── ai-gateway/              <- Spring Boot 프로젝트
  │   ├── src/main/java/com/example/aigateway/
  │   │   ├── ClassificationController.java
  │   │   ├── ChatbotController.java
  │   │   └── dto/
  │   │       ├── ClassificationRequestDto.java
  │   │       └── ClassificationResponseDto.java
  │   └── src/main/resources/application.yml
  ├── classification-service/   <- FastAPI 분류 서비스
  │   ├── main.py
  │   ├── requirements.txt
  │   └── Dockerfile
  ├── chatbot-service/          <- FastAPI 대화 서비스
  │   ├── main.py
  │   ├── requirements.txt
  │   └── Dockerfile
  └── docker-compose.yml
```

---

## 1. 연동 아키텍처 개요

### 1-1. 전체 시스템 구조

```
┌─────────────────────────────────────────────────────────┐
│  브라우저 (React/Vue)                                    │
│  사용자 UI                                               │
└──────────────┬──────────────────────────────────────────┘
               │ HTTP / SSE
┌──────────────▼──────────────────────────────────────────┐
│  Spring Boot API Gateway (:8080)                        │
│  ├── AuthController         인증/인가 (기존 Java 코드)   │
│  ├── ClassificationController -> FastAPI 분류 서비스 호출 │
│  ├── ChatbotController      -> FastAPI 대화 서비스 (SSE) │
│  └── DashboardController    관리자 대시보드 (기존 Java)   │
└────────┬───────────┬──────────────────────────────────────┘
         │           │
    REST │      SSE  │
         │           │
┌────────▼───┐ ┌─────▼────┐
│ FastAPI    │ │ FastAPI  │
│ Classify   │ │ Chatbot  │
│ (:8001)    │ │ (:8002)  │
└────────┬───┘ └─────┬───┘
         │           │
         └─────┬─────┘
               │ vLLM API
┌──────────────▼──────────────────────────────────────────┐
│  vLLM Server (:11434)                                   │
│  Llama 3.2-3B (연습) -> 프로덕션: Llama 3.1-8B          │
└─────────────────────────────────────────────────────────┘
```

#### Python Gateway 아키텍처

```
┌─────────────────────────────────────────────────────────┐
│  브라우저 (React/Vue)                                    │
│  사용자 UI                                               │
└──────────────┬──────────────────────────────────────────┘
               │ HTTP / SSE
┌──────────────▼──────────────────────────────────────────┐
│  FastAPI API Gateway (:8080)                             │
│  ├── /auth/*              인증/인가 (JWT)                │
│  ├── /api/classify/*      -> 분류 서비스 프록시           │
│  ├── /api/chatbot/*       -> 대화 서비스 프록시 (SSE)     │
│  └── /dashboard/*         관리자 대시보드                 │
└────────┬───────────┬──────────────────────────────────────┘
         │           │
    REST │      SSE  │
         │           │
┌────────▼───┐ ┌─────▼────┐
│ FastAPI    │ │ FastAPI  │
│ Classify   │ │ Chatbot  │
│ (:8001)    │ │ (:8002)  │
└────────┬───┘ └─────┬───┘
         │           │
         └─────┬─────┘
               │ vLLM API
┌──────────────▼──────────────────────────────────────────┐
│  vLLM Server (:11434)                                   │
│  Llama 3.2-3B (연습) -> 프로덕션: Llama 3.1-8B          │
└─────────────────────────────────────────────────────────┘
```

### 1-2. 왜 Python AI 서비스를 분리하는가

| 관점 | Spring Boot 단일 서비스 | 분리 (Spring + FastAPI) |
|------|----------------------|----------------------|
| GPU(지피유, Graphics Processing Unit) 리소스 | Java에서 GPU 제어 어려움 | Python이 GPU 네이티브 |
| 모델 로딩 | JVM 메모리 관리 복잡 | Python에서 직접 관리 |
| 스케일링 | AI + 웹 함께 스케일 | AI만 독립 스케일 |
| 라이브러리 | transformers 등 Java 미지원 | Python 생태계 활용 |
| 팀 역할 | 모두 Java | Java팀 + AI팀 분업 |
| 팀 구성 (Python) | 모두 Python | Python Gateway + AI 서비스 통합 |

> Python Gateway의 장점: 전체 스택이 Python이므로 팀원 모두 하나의 언어로 개발/디버깅 가능

---

## 2. RestTemplate / WebClient -> FastAPI

> 이 섹션의 코드는 **패턴 설명용**입니다. 실제 파일 작성은 [섹션 6 실습 과제](#6-실습-과제)에서 진행합니다.

### 2-1. FastAPI 분류 서비스 (Python 측)

```python
"""classification_service/main.py -- FastAPI 분류 서비스"""
from fastapi import FastAPI
from pydantic import BaseModel, Field
import requests
import json
import os

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:11434")

app = FastAPI(title="AI 분류 서비스", version="1.0.0")

@app.get("/health")
async def health():
    return {"status": "UP", "service": "classification-service"}

class ClassificationRequest(BaseModel):
    domain: str = Field(..., examples=["IT"])
    question: str
    user_input: str
    rubric: str
    category: str = Field(default="general", description="카테고리")

class ClassificationResponse(BaseModel):
    score: int = Field(..., ge=0, le=4)
    feedback: str
    model: str = "meta-llama/Llama-3.2-3B-Instruct"

@app.post("/api/classify/evaluate", response_model=ClassificationResponse)
async def evaluate(req: ClassificationRequest) -> ClassificationResponse:
    system_prompt = f"""당신은 {req.domain} 도메인의 텍스트 평가 전문가입니다.
아래 평가 기준에 따라 0~4점으로 평가하세요.
반드시 JSON만 출력: {{"score": 0~4, "feedback": "근거"}}"""

    user_prompt = f"[질문] {req.question}\n[사용자 입력] {req.user_input}\n[평가 기준] {req.rubric}"

    resp = requests.post(f"{VLLM_URL}/v1/chat/completions", json={
        "model": "meta-llama/Llama-3.2-3B-Instruct",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "max_tokens": 256,
        "temperature": 0.1
    })
    raw = resp.json()["choices"][0]["message"]["content"]

    try:
        parsed = json.loads(raw)
        return ClassificationResponse(score=parsed["score"], feedback=parsed["feedback"])
    except Exception:
        return ClassificationResponse(score=0, feedback=f"파싱 실패: {raw[:100]}")
```

```bash
# 실행
uvicorn classification_service.main:app --port 8001
```

> 섹션 2~3의 코드는 **패턴 설명용 참고 코드**입니다. 실제 파일 생성은 [섹션 6. 실습 과제](#6-실습-과제)에서 진행합니다.

### 2-2. Spring Boot에서 RestTemplate 호출 (동기)

```java
// ClassificationDto.java
public record ClassificationRequestDto(
    String domain,
    String question,
    String userInput,  // -> Python의 user_input로 자동 매핑
    String rubric,
    String category
) {}

public record ClassificationResponseDto(
    int score,
    String feedback,
    String model
) {}
```

```java
// ClassificationController.java
@RestController
@RequestMapping("/api/classify")
public class ClassificationController {

    private final RestTemplate restTemplate;
    private static final String AI_CLASSIFY_URL = "http://localhost:8001/api/classify/evaluate";

    public ClassificationController(RestTemplateBuilder builder) {
        this.restTemplate = builder
            .setConnectTimeout(Duration.ofSeconds(10))
            .setReadTimeout(Duration.ofSeconds(60))  // LLM 응답은 느릴 수 있음
            .build();
    }

    @PostMapping("/evaluate")
    public ResponseEntity<ClassificationResponseDto> evaluate(@RequestBody ClassificationRequestDto request) {
        // FastAPI 분류 서비스 호출
        ClassificationResponseDto result = restTemplate.postForObject(
            AI_CLASSIFY_URL,
            request,
            ClassificationResponseDto.class
        );
        return ResponseEntity.ok(result);
    }
}
```

#### Python Gateway 버전 (httpx 동기 호출)

> **이 파일의 역할**: Gateway에서 FastAPI 분류 서비스(8001)로 요청을 프록시하는 라우터로, httpx 비동기 클라이언트를 사용합니다.

```python
"""api-gateway/routers/classification.py -- 분류 프록시 (Python Gateway)"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import httpx
import os

router = APIRouter(prefix="/api/classify", tags=["분류"])

AI_CLASSIFY_URL = os.getenv("AI_CLASSIFY_URL", "http://localhost:8001") + "/api/classify/evaluate"

class ClassificationRequest(BaseModel):
    domain: str
    question: str
    user_input: str
    rubric: str
    category: str = "general"

class ClassificationResponse(BaseModel):
    score: int
    feedback: str
    model: str = ""

@router.post("/evaluate", response_model=ClassificationResponse)
async def evaluate(request: ClassificationRequest):
    """FastAPI 분류 서비스로 프록시"""
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(AI_CLASSIFY_URL, json=request.model_dump())
        if resp.status_code != 200:
            raise HTTPException(status_code=resp.status_code, detail="분류 서비스 오류")
        return ClassificationResponse(**resp.json())
```

### 2-3. WebClient 비동기 호출 (Spring WebFlux)

```java
// AsyncClassificationController.java -- WebClient 방식 (권장)
@RestController
@RequestMapping("/api/async-classify")
public class AsyncClassificationController {

    private final WebClient webClient;

    public AsyncClassificationController(WebClient.Builder builder) {
        this.webClient = builder
            .baseUrl("http://localhost:8001")
            .build();
    }

    @PostMapping("/evaluate")
    public Mono<ClassificationResponseDto> evaluate(@RequestBody ClassificationRequestDto request) {
        return webClient.post()
            .uri("/api/classify/evaluate")
            .bodyValue(request)
            .retrieve()
            .bodyToMono(ClassificationResponseDto.class)
            .timeout(Duration.ofSeconds(60));
    }

    // 다건 동시 분류 (여러 도메인 동시 실행)
    @PostMapping("/batch")
    public Flux<ClassificationResponseDto> batchEvaluate(
            @RequestBody List<ClassificationRequestDto> requests) {
        return Flux.fromIterable(requests)
            .flatMap(this::evaluate, 5)  // 최대 5건 동시
            .timeout(Duration.ofSeconds(120));
    }
}
```

#### Python Gateway 버전 (async 배치 호출)

> **이 파일의 역할**: 분류 라우터에 asyncio.gather 기반 배치 엔드포인트를 추가하여 다건 동시 분류를 지원합니다.

```python
"""api-gateway/routers/classification.py -- 배치 분류 추가"""
import asyncio

@router.post("/batch", response_model=list[ClassificationResponse])
async def batch_evaluate(requests: list[ClassificationRequest]):
    """다건 동시 분류 (최대 5건 병렬)"""
    semaphore = asyncio.Semaphore(5)

    async def classify_one(req: ClassificationRequest) -> ClassificationResponse:
        async with semaphore:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(AI_CLASSIFY_URL, json=req.model_dump())
                return ClassificationResponse(**resp.json())

    results = await asyncio.gather(*[classify_one(r) for r in requests])
    return list(results)
```

> Python에서는 `asyncio.gather`로 간단히 동시 실행. Spring WebFlux의 `Flux.flatMap`에 대응합니다.

### 2-4. JSON 필드명 매핑 (camelCase <-> snake_case)

```java
// Spring Boot application.yml
spring:
  jackson:
    property-naming-strategy: SNAKE_CASE
    # Java: userInput -> JSON: user_input -> Python: user_input
```

또는 개별 필드에 지정:
```java
public record ClassificationRequestDto(
    String domain,
    String question,
    @JsonProperty("user_input") String userInput,
    String rubric,
    String category
) {}
```

#### Python Gateway에서는?

> Python은 양쪽 모두 `snake_case`를 사용하므로 **필드명 매핑이 필요 없습니다**.
> Gateway도 FastAPI, AI 서비스도 FastAPI이면 DTO를 그대로 전달하면 됩니다.

### 2-5. 에러 핸들링 (Resilience4j CircuitBreaker)

```java
// AI 서비스 장애 시 CircuitBreaker로 보호
@Service
public class ClassificationService {

    private final WebClient webClient;

    @CircuitBreaker(name = "aiClassify", fallbackMethod = "classifyFallback")
    @Retry(name = "aiClassify", fallbackMethod = "classifyFallback")
    public Mono<ClassificationResponseDto> evaluate(ClassificationRequestDto request) {
        return webClient.post()
            .uri("/api/classify/evaluate")
            .bodyValue(request)
            .retrieve()
            .bodyToMono(ClassificationResponseDto.class);
    }

    // AI 서비스 장애 시 대체 응답
    private Mono<ClassificationResponseDto> classifyFallback(
            ClassificationRequestDto request, Throwable t) {
        return Mono.just(new ClassificationResponseDto(
            -1,
            "AI 분류 서비스 일시 장애. 수동 평가가 필요합니다.",
            "fallback"
        ));
    }
}
```

#### Python Gateway 버전 (tenacity 재시도 + fallback)

> **이 파일의 역할**: 분류 라우터에 tenacity 재시도(최대 3회, 지수 백오프)와 fallback 응답을 추가하여 AI 서비스 장애에 대응합니다.

```python
"""api-gateway/routers/classification.py -- 장애 대응 추가"""
from tenacity import retry, stop_after_attempt, wait_exponential
from fastapi import HTTPException

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, max=10))
async def call_classification_service(request: ClassificationRequest) -> ClassificationResponse:
    """AI 서비스 호출 (최대 3회 재시도, 지수 백오프)"""
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(AI_CLASSIFY_URL, json=request.model_dump())
        resp.raise_for_status()
        return ClassificationResponse(**resp.json())

@router.post("/evaluate-safe", response_model=ClassificationResponse)
async def evaluate_safe(request: ClassificationRequest):
    """장애 시 fallback 응답 제공"""
    try:
        return await call_classification_service(request)
    except Exception:
        return ClassificationResponse(
            score=-1,
            feedback="AI 분류 서비스 일시 장애. 수동 평가가 필요합니다.",
            model="fallback"
        )
```

> Spring의 Resilience4j `@CircuitBreaker` + `@Retry` 대응. Python에서는 `tenacity` 라이브러리가 같은 역할을 합니다.

---

## 3. SSE(에스에스이, Server-Sent Events) 스트리밍 연동

> 이 섹션의 코드는 **패턴 설명용**입니다. 실제 파일 작성은 [섹션 6 실습 과제](#6-실습-과제)에서 진행합니다.

### 3-1. 왜 스트리밍인가

```
일반 REST:  [요청] --- 10초 대기 ---- [전체 응답 한번에]
   -> 사용자가 10초간 빈 화면을 봄

SSE 스트리밍: [요청] - 토 - 큰 - 단 - 위 - 로 - 실 - 시 - 간 - 전 - 송 -
   -> ChatGPT처럼 글자가 하나씩 나타남 -> AI 챗봇에 적합
```

### 3-2. FastAPI 스트리밍 응답 (Python 측)

```python
"""chatbot_service/main.py -- AI 챗봇 SSE 스트리밍"""
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import requests
import json
import os

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:11434")

app = FastAPI(title="AI 챗봇 서비스")

@app.get("/health")
async def health():
    return {"status": "UP", "service": "chatbot-service"}

class ChatRequest(BaseModel):
    domain: str
    question: str
    conversation_history: list[dict] = []

@app.post("/api/chatbot/chat")
async def chat_stream(req: ChatRequest):
    """SSE 스트리밍으로 AI 챗봇 응답 전송"""

    def generate():
        messages = [
            {"role": "system", "content": f"당신은 친절한 {req.domain} 도메인 전문 챗봇입니다."},
            *req.conversation_history,
            {"role": "user", "content": req.question}
        ]

        resp = requests.post(
            f"{VLLM_URL}/v1/chat/completions",
            json={
                "model": "meta-llama/Llama-3.2-3B-Instruct",
                "messages": messages,
                "stream": True,
                "max_tokens": 1024
            },
            stream=True
        )

        for line in resp.iter_lines():
            if line:
                line_str = line.decode("utf-8")
                if line_str.startswith("data: ") and line_str != "data: [DONE]":
                    data = json.loads(line_str[6:])
                    token = data.get("choices", [{}])[0].get("delta", {}).get("content", "")
                    if token:
                        yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"

                if line_str == "data: [DONE]":
                    yield f"data: {json.dumps({'done': True})}\n\n"
                    break

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
```

### 3-3. Spring Boot SseEmitter (Java 측)

```java
// ChatbotController.java
@RestController
@RequestMapping("/api/chatbot")
public class ChatbotController {

    private final WebClient webClient;

    public ChatbotController(WebClient.Builder builder) {
        this.webClient = builder.baseUrl("http://localhost:8002").build();
    }

    @PostMapping("/chat")
    public SseEmitter chat(@RequestBody ChatRequestDto request) {
        SseEmitter emitter = new SseEmitter(120_000L); // 2분 타임아웃

        // FastAPI SSE -> Spring SseEmitter 브릿지
        webClient.post()
            .uri("/api/chatbot/chat")
            .bodyValue(request)
            .retrieve()
            .bodyToFlux(String.class)
            .subscribe(
                data -> {
                    try {
                        emitter.send(SseEmitter.event().data(data));
                    } catch (IOException e) {
                        emitter.completeWithError(e);
                    }
                },
                emitter::completeWithError,
                emitter::complete
            );

        return emitter;
    }
}
```

#### Python Gateway 버전 (SSE 프록시)

> **이 파일의 역할**: Gateway에서 챗봇 서비스(8002)의 SSE 스트리밍을 httpx로 수신하여 브라우저에 그대로 프록시하는 FastAPI 라우터입니다.

```python
"""api-gateway/routers/chatbot.py -- SSE 스트리밍 프록시 (Python Gateway)"""
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import httpx
import os

router = APIRouter(prefix="/api/chatbot", tags=["챗봇"])

AI_CHATBOT_URL = os.getenv("AI_CHATBOT_URL", "http://localhost:8002") + "/api/chatbot/chat"

class ChatRequest(BaseModel):
    domain: str
    question: str
    conversation_history: list[dict] = []

@router.post("/chat")
async def chat_proxy(request: ChatRequest):
    """FastAPI 챗봇 서비스의 SSE를 그대로 프록시"""
    async def stream_proxy():
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST", AI_CHATBOT_URL, json=request.model_dump()
            ) as resp:
                async for line in resp.aiter_lines():
                    if line:
                        yield f"{line}\n\n"

    return StreamingResponse(
        stream_proxy(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )
```

> Spring의 `SseEmitter` 브릿지 패턴 대응. Python에서는 `httpx.stream` + `StreamingResponse`로 간결하게 구현합니다.

### 3-4. 프론트엔드 수신 (JavaScript)

> 프론트엔드 참고 코드 -- 브라우저에서 SSE를 수신하는 예시입니다.

```javascript
// AI 챗봇 SSE 수신 (브라우저)
async function chatWithBot(question, domain) {
    const response = await fetch('/api/chatbot/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ domain, question, conversation_history: [] })
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    const outputDiv = document.getElementById('chatbot-response');
    outputDiv.textContent = '';

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const text = decoder.decode(value);
        const lines = text.split('\n');
        for (const line of lines) {
            if (line.startsWith('data: ')) {
                const data = JSON.parse(line.slice(6));
                if (data.token) {
                    outputDiv.textContent += data.token;  // 실시간 토큰 표시
                }
                if (data.done) {
                    console.log('응답 완료');
                }
            }
        }
    }
}
```

---

## 4. docker-compose 통합 환경

### 4-1. docker-compose.yml

```yaml
version: '3.8'

services:
  # Spring Boot API Gateway
  spring-gateway:
    build: ./ai-gateway
    ports:
      - "8080:8080"
    environment:
      - AI_CLASSIFY_URL=http://classification-service:8001
      - AI_CHATBOT_URL=http://chatbot-service:8002
    depends_on:
      classification-service:
        condition: service_healthy
    networks:
      - ai-network

  # FastAPI 분류 서비스
  classification-service:
    build: ./classification-service
    ports:
      - "8001:8001"
    environment:
      - VLLM_URL=http://vllm-server:11434
      - MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
    depends_on:
      - vllm-server
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')"]
      interval: 10s
      timeout: 5s
      retries: 5
    networks:
      - ai-network

  # FastAPI 대화 서비스
  chatbot-service:
    build: ./chatbot-service
    ports:
      - "8002:8002"
    environment:
      - VLLM_URL=http://vllm-server:11434
      - MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
    depends_on:
      - vllm-server
    networks:
      - ai-network

  # vLLM 서버 (GPU 필요)
  vllm-server:
    image: vllm/vllm-openai:latest
    ports:
      - "11434:11434"
    command: ["--model", "meta-llama/Llama-3.2-3B-Instruct", "--port", "11434"]
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    networks:
      - ai-network

networks:
  ai-network:
    driver: bridge
```

#### Python Gateway용 docker-compose.yml

```yaml
version: '3.8'

services:
  # FastAPI API Gateway (Python 버전)
  api-gateway:
    build: ./api-gateway
    ports:
      - "8080:8080"
    environment:
      - AI_CLASSIFY_URL=http://classification-service:8001
      - AI_CHATBOT_URL=http://chatbot-service:8002
    depends_on:
      classification-service:
        condition: service_healthy
    networks:
      - ai-network

  # FastAPI 분류 서비스 (공통)
  classification-service:
    build: ./classification-service
    ports:
      - "8001:8001"
    environment:
      - VLLM_URL=http://vllm-server:11434
      - MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
    depends_on:
      - vllm-server
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')"]
      interval: 10s
      timeout: 5s
      retries: 5
    networks:
      - ai-network

  # FastAPI 대화 서비스 (공통)
  chatbot-service:
    build: ./chatbot-service
    ports:
      - "8002:8002"
    environment:
      - VLLM_URL=http://vllm-server:11434
      - MODEL_NAME=meta-llama/Llama-3.2-3B-Instruct
    depends_on:
      - vllm-server
    networks:
      - ai-network

  # vLLM 서버 (GPU 필요)
  vllm-server:
    image: vllm/vllm-openai:latest
    ports:
      - "11434:11434"
    command: ["--model", "meta-llama/Llama-3.2-3B-Instruct", "--port", "11434"]
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    networks:
      - ai-network

networks:
  ai-network:
    driver: bridge
```

### 4-2. requirements.txt 및 Dockerfile

각 서비스 폴더에 `requirements.txt`를 먼저 생성합니다.

**classification-service/requirements.txt**:

> **이 파일의 역할**: AI 분류 서비스의 패키지 의존성(FastAPI, httpx, requests 등)을 정의하는 파일입니다.

```
fastapi>=0.110
uvicorn>=0.29
httpx>=0.27
requests>=2.31
pydantic>=2.0
```

**chatbot-service/requirements.txt**:

> **이 파일의 역할**: AI 챗봇 서비스의 패키지 의존성(FastAPI, httpx, requests 등)을 정의하는 파일입니다.

```
fastapi>=0.110
uvicorn>=0.29
httpx>=0.27
requests>=2.31
pydantic>=2.0
```

**api-gateway/requirements.txt**:

> **이 파일의 역할**: Python Gateway 서비스의 패키지 의존성(FastAPI, httpx, tenacity 등)을 정의하는 파일입니다.

```
fastapi>=0.110
uvicorn>=0.29
httpx>=0.27
tenacity>=8.2
pydantic>=2.0
```

그 다음, 각 서비스 폴더에 `Dockerfile`을 생성합니다.

```dockerfile
# classification-service/Dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 8001
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
```

```dockerfile
# chatbot-service/Dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 8002
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]
```

#### Python Gateway routers/__init__.py

```python
"""api-gateway/routers/__init__.py -- Routers 패키지 초기화"""
```

#### Python Gateway main.py

```python
"""api-gateway/main.py -- FastAPI API Gateway"""
from fastapi import FastAPI
from routers import classification, chatbot

app = FastAPI(title="AI API Gateway", version="1.0.0")

# 라우터 등록
app.include_router(classification.router)
app.include_router(chatbot.router)

@app.get("/health")
async def health():
    return {"status": "UP", "gateway": "FastAPI"}
```

```dockerfile
# api-gateway/Dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8080
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
```

### 4-3. 실행 및 테스트

```bash
# 전체 서비스 기동
docker-compose up -d

# 분류 API 테스트
curl -X POST http://localhost:8080/api/classify/evaluate \
    -H "Content-Type: application/json" \
    -d '{"domain":"IT","question":"HTTP 200의 의미는?","user_input":"요청 성공","rubric":"4: 정답, 0: 오답","category":"general"}'

# 로그 확인
docker-compose logs -f classification-service
```

---

## 5. 실전 예제: 분류 API(에이피아이, Application Programming Interface) 연동

### 5-1. 전체 흐름 시퀀스

```
사용자 브라우저               Spring Boot              FastAPI Classify         vLLM
    |                          |                          |                    |
    | POST /api/classify/eval  |                          |                    |
    |------------------------->|                          |                    |
    |                          | POST /api/classify/eval  |                    |
    |                          |------------------------->|                    |
    |                          |                          | POST /v1/chat/comp |
    |                          |                          |------------------>|
    |                          |                          |                    |
    |                          |                          |  {"choices":...}  |
    |                          |                          |<------------------|
    |                          | {"score":4,"feedback":…} |                    |
    |                          |<-------------------------|                    |
    | {"score":4,"feedback":…} |                          |                    |
    |<-------------------------|                          |                    |
```

#### Python Gateway 시퀀스

```
사용자 브라우저               FastAPI Gateway           FastAPI Classify         vLLM
    |                          |                          |                    |
    | POST /api/classify/eval  |                          |                    |
    |------------------------->|                          |                    |
    |                          | POST /api/classify/eval  |                    |
    |                          |------------------------->|                    |
    |                          |                          | POST /v1/chat/comp |
    |                          |                          |------------------>|
    |                          |                          |                    |
    |                          |                          |  {"choices":...}  |
    |                          |                          |<------------------|
    |                          | {"score":4,"feedback":…} |                    |
    |                          |<-------------------------|                    |
    | {"score":4,"feedback":…} |                          |                    |
    |<-------------------------|                          |                    |
```

### 5-2. 다건 일괄 분류 예제

> **사전 조건**: classification-service(8001)가 실행 중이어야 합니다.

**선택 실습**: `batch_classify_test.py`로 저장 -> `python batch_classify_test.py`

> **이 파일의 역할**: 여러 도메인의 분류 요청을 비동기로 동시 전송하여 분류 API의 병렬 처리를 테스트하는 스크립트입니다.

```python
"""batch_classify_test.py -- 다건 동시 분류 테스트"""
import httpx
import asyncio
import time
import os

# classification-service 직접 호출 (Gateway 없이 테스트 가능)
API_URL = os.getenv("CLASSIFY_URL", "http://localhost:8001") + "/api/classify/evaluate"

test_cases = [
    {"domain": "IT", "question": "HTTP 200 상태 코드의 의미는?",
     "user_input": "요청이 성공적으로 처리됨",
     "rubric": "4: 정확, 3: 부분적, 2: 모호함, 1: 부정확, 0: 무응답", "category": "general"},
    {"domain": "비즈니스", "question": "수요와 공급이 만나는 점을 무엇이라 하는가?",
     "user_input": "균형 가격",
     "rubric": "4: 정확, 3: 부분적, 2: 모호함, 1: 부정확, 0: 무응답", "category": "general"},
    {"domain": "과학", "question": "광합성에 필요한 물질을 쓰시오",
     "user_input": "물과 이산화탄소와 빛",
     "rubric": "4: 3가지 모두, 3: 2가지, 2: 1가지, 1: 부정확, 0: 무응답", "category": "general"},
]

async def classify_one(client, case):
    try:
        resp = await client.post(API_URL, json=case)
        resp.raise_for_status()
        return {"도메인": case["domain"], **resp.json()}
    except httpx.ConnectError:
        return {"도메인": case["domain"], "score": -1, "feedback": "연결 실패 -- 서버가 실행 중인지 확인하세요"}
    except Exception as e:
        return {"도메인": case["domain"], "score": -1, "feedback": f"오류: {e}"}

async def main():
    start = time.time()
    async with httpx.AsyncClient(timeout=60.0) as client:
        results = await asyncio.gather(*[classify_one(client, c) for c in test_cases])

    elapsed = time.time() - start
    print(f"\n다건 분류 완료 ({elapsed:.1f}초)")
    print(f"대상 서버: {API_URL}")
    print("-" * 60)
    for r in results:
        print(f"  {r['도메인']}: {r.get('score', '?')}점 -- {r.get('feedback', 'N/A')[:40]}")

asyncio.run(main())
```

---

## 6. 실습 과제

### 과제 1: API Gateway -> FastAPI 분류 API 연동 (Java 또는 Python 선택)

**Step 1**: FastAPI 분류 서비스 파일을 생성합니다.

```bash
mkdir -p ~/projects/ai-service/gateway/classification-service
cd ~/projects/ai-service/gateway/classification-service
```

위 2-1 코드를 `main.py`에 저장합니다.

**Step 2**: FastAPI 서비스를 실행합니다.

```bash
cd ~/projects/ai-service/gateway/classification-service
uvicorn main:app --port 8001 --reload
```

> **기대 출력**:
> ```
> INFO:     Uvicorn running on http://0.0.0.0:8001 (Press CTRL+C to quit)
> INFO:     Started reloader process
> ```

**Step 3**: FastAPI 서비스가 동작하는지 단독 테스트합니다.

```bash
# 새 터미널에서 실행
curl -X POST http://localhost:8001/api/classify/evaluate \
    -H "Content-Type: application/json" \
    -d '{"domain":"IT","question":"HTTP 200?","user_input":"성공","rubric":"4:정답 0:오답","category":"general"}'
```

> **기대 출력**: `{"score":4,"feedback":"정답입니다","model":"meta-llama/Llama-3.2-3B-Instruct"}`

> ConnectionRefusedError 발생 시: vLLM이 실행 중인지 확인

**Step 4**: Spring Boot에서 DTO 파일을 생성합니다.

위 2-2의 DTO 코드를 저장합니다.

**Step 5**: ClassificationController를 생성하고 Spring Boot를 실행합니다.

```bash
cd ~/projects/ai-service/gateway/ai-gateway
./mvnw spring-boot:run
```

> **기대 출력**:
> ```
> Started AiGatewayApplication in 2.xxx seconds
> ```

**Step 6**: Spring Boot를 통한 분류 API 테스트

```bash
curl -X POST http://localhost:8080/api/classify/evaluate \
    -H "Content-Type: application/json" \
    -d '{"domain":"IT","question":"HTTP 200?","user_input":"성공","rubric":"4:정답 0:오답","category":"general"}'
```

> **성공 기준**: Spring Boot(8080) -> FastAPI(8001) -> vLLM(11434) 전체 체인으로 응답이 돌아옴

#### Python Gateway로 실습하는 경우

**Step 4~6 대체**: Python Gateway 파일 3개를 생성합니다.

```bash
# 폴더 구조 생성
mkdir -p ~/projects/ai-service/gateway/api-gateway/routers
```

**파일 1**: `api-gateway/routers/__init__.py`

> **이 파일의 역할**: routers 폴더를 Python 패키지로 인식시키는 초기화 파일로, 이 파일이 없으면 모듈 임포트가 실패합니다.

```python
"""api-gateway/routers/__init__.py -- Routers 패키지 초기화"""
```

**파일 2**: `api-gateway/routers/classification.py`

> **이 파일의 역할**: Gateway에서 분류 서비스(8001)로 요청을 프록시하는 FastAPI 라우터로, 단건/배치/장애 대응 엔드포인트를 포함합니다.

위 섹션 2-2의 "Python Gateway 버전" 코드를 저장합니다.

**파일 3**: `api-gateway/main.py`

> **이 파일의 역할**: FastAPI Gateway의 진입점으로, 분류/챗봇 라우터를 등록하고 헬스체크 엔드포인트를 제공합니다.

위 섹션 4-2의 "Python Gateway main.py" 코드를 저장합니다.

```bash
cd ~/projects/ai-service/gateway/api-gateway
uvicorn main:app --port 8080 --reload
```

> **기대 출력**:
> ```
> INFO:     Uvicorn running on http://0.0.0.0:8080 (Press CTRL+C to quit)
> ```

테스트:
```bash
curl -X POST http://localhost:8080/api/classify/evaluate \
    -H "Content-Type: application/json" \
    -d '{"domain":"IT","question":"HTTP 200?","user_input":"성공","rubric":"4:정답 0:오답","category":"general"}'
```

> **성공 기준**: FastAPI Gateway(8080) -> FastAPI Classify(8001) -> vLLM(11434) 전체 체인으로 응답이 돌아옴

---

### 과제 2: SSE 스트리밍 AI 챗봇 연동

**Step 1**: FastAPI 챗봇 서비스를 생성합니다.

위 3-2 코드를 저장하고 실행합니다.

```bash
cd ~/projects/ai-service/gateway/chatbot-service
uvicorn main:app --port 8002 --reload
```

**Step 2**: SSE 스트리밍이 동작하는지 curl로 테스트합니다.

```bash
curl -N -X POST http://localhost:8002/api/chatbot/chat \
    -H "Content-Type: application/json" \
    -d '{"domain":"IT","question":"REST API란 무엇인가요?"}'
```

> **기대 출력** (토큰이 하나씩 나타남):
> ```
> data: {"token": "REST"}
> data: {"token": " API"}
> data: {"token": "는"}
> ...
> data: {"done": true}
> ```

> `curl -N` 옵션은 버퍼링을 끄는 옵션입니다. 이것이 없으면 응답이 한꺼번에 나타납니다.

---

### 과제 3: docker-compose 전체 서비스 기동

**Step 1**: docker-compose.yml 파일을 생성합니다.

위 4-1의 docker-compose.yml을 저장합니다.

**Step 2**: 각 서비스 폴더에 Dockerfile을 생성합니다.

위 4-2의 Dockerfile 3개를 각각 저장합니다.

**Step 3**: docker-compose로 전체 서비스를 실행합니다.

```bash
cd ~/projects/ai-service/gateway
docker-compose up -d
```

> **기대 출력**:
> ```
> Creating network "gateway_ai-network" with driver "bridge"
> Creating gateway_vllm-server_1 ... done
> Creating gateway_classification-service_1 ... done
> Creating gateway_chatbot-service_1 ... done
> Creating gateway_spring-gateway_1 ... done
> ```

**Step 4**: 서비스 상태를 확인합니다.

```bash
docker-compose ps
```

> **기대 출력** (모든 서비스가 Up 상태):
> ```
> Name                              State     Ports
> gateway_vllm-server_1             Up        0.0.0.0:11434->11434/tcp
> gateway_classification-service_1  Up        0.0.0.0:8001->8001/tcp
> gateway_spring-gateway_1          Up        0.0.0.0:8080->8080/tcp
> ```

---

## 7. 트러블슈팅

| 문제 | 원인 | 해결 방법 |
|------|------|----------|
| `Connection refused` (8001 포트) | FastAPI 서비스가 실행되지 않음 | `uvicorn main:app --port 8001` 로 FastAPI 먼저 실행 |
| `Connection refused` (11434 포트) | vLLM 서버가 실행되지 않음 | `vllm serve meta-llama/Llama-3.2-3B-Instruct --port 11434` 명령으로 시작 |
| Spring Boot에서 `userInput` -> Python에서 `null` | camelCase <-> snake_case 불일치 | `application.yml`에 `spring.jackson.property-naming-strategy: SNAKE_CASE` 추가 |
| SSE 응답이 한꺼번에 나옴 | Nginx 또는 프록시 버퍼링 | 응답 헤더에 `X-Accel-Buffering: no` 추가 |
| `TimeoutException` | LLM(엘엘엠, Large Language Model) 응답이 60초 이상 걸림 | `setReadTimeout(Duration.ofSeconds(120))` 으로 타임아웃 증가 |
| docker-compose에서 호스트 인식 불가 | Docker(도커) 네트워크 설정 누락 | 모든 서비스가 동일한 `ai-network`에 있는지 확인 |
| Spring Boot 빌드 실패 | Java 17 미설치 | `java -version` 확인 후 JDK 17+ 설치 |
| FastAPI에서 `ModuleNotFoundError: fastapi` | 가상환경 미활성화 | `source venv/bin/activate` 후 `pip install fastapi` 재실행 |
| Python Gateway에서 `httpx.ConnectError` | AI 서비스가 실행되지 않음 | `uvicorn main:app --port 8001` 로 분류 서비스 먼저 실행 |
| Python Gateway SSE 프록시가 끊김 | httpx 타임아웃 | `httpx.AsyncClient(timeout=120.0)` 으로 타임아웃 증가 |
| Gateway 재시작 후에도 `Internal Server Error` (로그 없음) | 이전 프로세스가 포트를 점유 중 | 아래 **포트 충돌 해결** 참고 |

### 포트 충돌 해결 (자주 발생!)

uvicorn을 여러 번 실행/종료하면 **이전 프로세스가 포트를 점유**한 채 남아있을 수 있습니다.

```bash
# 1) 포트 점유 프로세스 확인
lsof -i :8080
# 또는 (Windows의 경우)
# netstat -ano | findstr :8080

# 2) 구 프로세스 강제 종료 (PID를 확인 후 실행)
kill -9 <PID>
# Windows의 경우: taskkill /PID <PID> /F

# 3) 정리 후 재시작
uvicorn main:app --port 8080 --reload
```

---

> **프로덕션 전환 시 변경사항**:
> - Llama 3.2-3B -> Llama 3.1-8B-Instruct (H200 GPU)
> - docker-compose -> Kubernetes
> - 타임아웃 60초 -> 부하 테스트 기반 조정
