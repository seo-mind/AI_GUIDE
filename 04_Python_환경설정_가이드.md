# Python 환경설정 가이드

> **목적**: AI 실습을 위한 Python 환경을 30분 내에 구축
> **환경**: vLLM + Llama 3.1-8B-Instruct (로컬 GPU, RTX 3090/4090 권장)

---

## 목차

1. [Python 설치 및 가상환경](#1-python-설치-및-가상환경)
2. [vLLM 설치 및 Llama 모델 설정](#2-vllm-설치-및-llama-모델-설정)
3. [FastAPI 기초](#3-fastapi패스트에이피아이-기초)
4. [핵심 Python 라이브러리](#4-핵심-python-라이브러리)
5. [환경 설정 체크리스트](#5-환경-설정-체크리스트)

---

## 1. Python 설치 및 가상환경

### 1-1. Python 설치

```bash
# Python 3.10+ 공식 설치 (https://www.python.org/downloads/)
# 설치 시 반드시 "Add Python to PATH" 체크! (Windows의 경우)

# 설치 확인
python --version
```

> ✅ **기대 출력**: `Python 3.10.11` (3.10 이상이면 OK)

```bash
pip --version
```

> ✅ **기대 출력**: `pip 24.0 from .../pip (python 3.10)`

> PowerShell 사용 시: 동일한 명령어를 사용합니다. `python --version`, `pip --version`

**Mac:**
```bash
brew install python@3.11
python3 --version
```

### 1-2. 가상환경

```bash
# Python은 가상환경으로 프로젝트별 의존성을 격리합니다

# 프로젝트 폴더 생성
mkdir -p ~/projects/ai_service
cd ~/projects/ai_service

# 가상환경 생성
python -m venv .venv

# 활성화
source .venv/bin/activate

# 활성화 확인 (앞에 (.venv) 표시)
(.venv) $ pip list
# Package    Version
# ---------- -------
# pip        23.x
# setuptools 68.x
```

> PowerShell 사용 시: 활성화 명령은 `.venv\Scripts\activate`를 사용하세요.

> **Java 개발자 참고: Maven vs pip 비교**
```
[Java/Maven]                          [Python/pip]
pom.xml                               requirements.txt
<dependency>                           패키지명==버전
  <groupId>...</groupId>
  <artifactId>...</artifactId>
  <version>...</version>
</dependency>
mvn install                            pip install -r requirements.txt
mvn dependency:tree                    pip list
target/                                .venv/
```

### 1-3. 프로젝트 구조 생성

```bash
# AI 프로젝트 구조
mkdir -p src/{scoring,chatbot,rag,common}
mkdir -p tests config data

# 파일 생성
touch src/__init__.py
touch src/main.py              # FastAPI 진입점
touch src/scoring/__init__.py
touch src/scoring/engine.py    # 평가 엔진
touch src/scoring/models.py    # 데이터 모델
touch config/settings.py       # 설정 파일
touch requirements.txt
```

> PowerShell 사용 시: `mkdir -p` 대신 `mkdir -Force`를, `touch` 대신 `New-Item -Force`를 사용하세요.

**requirements.txt 작성:**
```
# === AI 프로젝트 필수 패키지 ===
# Web Framework
fastapi>=0.115
uvicorn[standard]>=0.34

# HTTP Client
requests>=2.32
httpx>=0.28

# Data Validation
pydantic>=2.10

# AI/ML 기본
numpy>=2.1
pandas>=2.2

# 평가 지표
scikit-learn>=1.6

# 환경변수 관리
python-dotenv>=1.0
pyyaml>=6.0
```

> ⚠️ **Python 버전별 참고**: Python 3.13+ 사용 시 `numpy>=2.1` 이상이 필요합니다.
> `numpy==1.26.x`는 Python 3.12까지만 지원하므로, 반드시 `>=` 방식으로 설치하세요.

```bash
# 의존성 설치 (mvn install 대응)
pip install -r requirements.txt
```

> ✅ **기대 출력** (모든 패키지가 설치되면):
> ```
> Successfully installed fastapi-0.115.6 uvicorn-0.34.0 requests-2.32.3 httpx-0.28.1 ...
> ```

### 1-4. IDE 설정 (IntelliJ → VS Code 전환)

```
VS Code 필수 확장:
1. Python (Microsoft) — 기본 Python 지원
2. Pylance — 타입 체크 (IntelliJ의 코드 인스펙션 대응)
3. Python Debugger — 디버깅 (IntelliJ 디버거 대응)
4. REST Client — API 테스트 (Postman 대응)

IntelliJ 단축키 → VS Code 매핑:
  Shift+Shift (Search)     → Ctrl+P (Quick Open)
  Ctrl+Shift+F (Find)      → Ctrl+Shift+F (동일)
  Alt+Enter (Quick Fix)    → Ctrl+. (Quick Fix)
  Ctrl+B (Go to Def)       → F12 (Go to Definition)
  Shift+F6 (Rename)        → F2 (Rename Symbol)
```

---

## 2. vLLM 설치 및 Llama 모델 설정

### 2-1. GPU 환경 확인

```bash
# GPU 상태 확인 (NVIDIA GPU 필요)
nvidia-smi
```

> ✅ **기대 출력**: NVIDIA GPU 정보 (RTX 3090/4090 또는 A100 등)와 CUDA 버전이 표시되어야 합니다.

### 2-2. vLLM 설치

```bash
# vLLM 설치 (GPU 필요)
pip install vllm>=0.7.3

# HuggingFace Hub 설치
pip install huggingface_hub
```

### 2-3. Llama 모델 다운로드

```bash
# HuggingFace 로그인 (Llama 모델 접근을 위해 필요)
huggingface-cli login

# Llama 3.2-3B-Instruct 다운로드 (로컬 개발/테스트용, ~6GB)
huggingface-cli download meta-llama/Llama-3.2-3B-Instruct \
  --local-dir ~/models/Llama-3.2-3B-Instruct

# 또는 Llama 3.1-8B-Instruct 다운로드 (프로덕션용, ~16GB)
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct \
  --local-dir ~/models/Llama-3.1-8B-Instruct
```

> ✅ 다운로드 완료 후 모델 디렉토리에 `config.json`, `*.safetensors` 파일이 있으면 성공

### 2-4. vLLM 추론 서버 시작

```bash
# vLLM 서버 시작 (Llama 3.2-3B-Instruct — 로컬 개발용)
vllm serve ~/models/Llama-3.2-3B-Instruct \
  --served-model-name meta-llama/Llama-3.2-3B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9
```

> ✅ **기대 출력**: `INFO:     Uvicorn running on http://0.0.0.0:8000`

### 2-5. vLLM REST API(에이피아이, Application Programming Interface) 호출

> REST(REST, Representational State Transfer)는 웹 API의 표준 통신 방식입니다.

```bash
# API 직접 호출 (curl) — Java의 Postman 테스트처럼

# 단일 요청 (OpenAI 호환 API)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.2-3B-Instruct",
    "messages": [{"role": "user", "content": "3+5의 답은?"}],
    "temperature": 0.1,
    "max_tokens": 256
  }'
```

> PowerShell 사용 시: `curl` 대신 `curl.exe` 또는 `Invoke-RestMethod`를 사용하세요.

### 2-6. Python에서 vLLM 호출

> 📁 **파일 위치**: `~/projects/ai_service/vllm_test.py`
> **이 파일의 역할**: vLLM OpenAI 호환 API를 Python에서 호출하여 LLM 모델의 정상 동작을 검증하는 테스트 스크립트

```python
"""vllm_test.py — vLLM API 첫 호출"""
import os
import requests

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")

def call_llm(prompt: str, system: str = "") -> str:
    """vLLM OpenAI 호환 API로 Llama 호출"""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = requests.post(
        f"{VLLM_URL}/v1/chat/completions",
        json={
            "model": "meta-llama/Llama-3.2-3B-Instruct",
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 256
        }
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]

# 테스트 실행
if __name__ == "__main__":
    # 1. 기본 대화
    print(call_llm("파이썬으로 Hello World를 출력하는 코드를 알려주세요"))

    # 2. 분류 시뮬레이션
    result = call_llm(
        prompt='다음 텍스트를 긍정/부정/중립으로 분류하세요: "배송이 빠르고 품질도 좋아요"',
        system='텍스트 분류 전문가. {"label":"분류결과","confidence":0.0~1.0,"reason":"근거"} 형식으로 응답'
    )
    print(f"\n분류 결과: {result}")
```

```bash
# 실행
python vllm_test.py
```

> ✅ **기대 출력**:
> ```
> print("Hello, World!")
>
> 분류 결과: {"label": "긍정", "confidence": 0.95, "reason": "배송과 품질 모두 긍정적 평가"}
> ```

### 2-7. 서버 관리 명령어

```bash
# GPU 상태 모니터링
nvidia-smi

# GPU 사용량 실시간 모니터링
watch -n 1 nvidia-smi

# vLLM 서버 프로세스 확인
ps aux | grep vllm

# vLLM 서버 중지
# Ctrl+C (포그라운드 실행 시)
# 또는
kill $(pgrep -f "vllm serve")
```

> PowerShell 사용 시: `ps aux | grep vllm` 대신 `Get-Process | Where-Object {$_.ProcessName -like "*vllm*"}`를 사용하세요.

---

## 3. FastAPI(패스트에이피아이) 기초

### 3-1. Hello World API

> 📁 **파일 위치**: `~/projects/ai_service/src/main.py`
> **이 파일의 역할**: FastAPI 애플리케이션의 진입점으로, 서버 실행과 라우터 등록을 담당 (Spring의 Application.java 대응)

```python
"""src/main.py — FastAPI 진입점 (Application.java 대응)"""
from fastapi import FastAPI

app = FastAPI(
    title="AI 서비스 API",               # Swagger 제목
    description="LLM 기반 텍스트 평가/분류/생성 API",
    version="0.1.0"
)

# GET / 엔드포인트
@app.get("/")
async def root():
    return {"message": "AI 서비스 서버 실행 중", "model": "Llama 3.2-3B-Instruct"}

# GET /health 헬스체크
@app.get("/health")
async def health():
    return {"status": "UP"}  # 헬스체크 응답
```

```bash
# 실행
uvicorn src.main:app --reload --port 8080
```

> ✅ **기대 출력**:
> ```
> INFO:     Uvicorn running on http://127.0.0.1:8080 (Press CTRL+C to quit)
> INFO:     Started reloader process [12345] using StatReload
> ```
> → 브라우저에서 `http://localhost:8080/docs` 열면 Swagger UI 확인
> → `http://localhost:8080/redoc` 에서 ReDoc (대안) 확인

### 3-2. 텍스트 평가 API 엔드포인트

> 📁 **파일 위치**: `~/projects/ai_service/src/scoring/models.py`
> **이 파일의 역할**: 평가 요청/응답의 데이터 구조를 정의하는 Pydantic 모델 (Java DTO 대응)

```python
"""src/scoring/models.py — Pydantic 모델 (DTO 대응)"""
from pydantic import BaseModel, Field

class ScoringRequest(BaseModel):
    """평가 요청 DTO"""
    category: str = Field(..., description="카테고리", examples=["기술"])
    input_text: str = Field(..., description="평가 대상 텍스트")
    user_input: str = Field(..., description="사용자 입력 텍스트")
    rubric: str = Field(..., description="평가 기준")

    # Java의 @Valid 검증 대응 — Pydantic이 자동으로 타입 검증
    # @NotNull, @Size 등이 Field의 파라미터로 대응

class ScoringResponse(BaseModel):
    """평가 응답 DTO"""
    score: int = Field(..., ge=0, le=4, description="점수 (0~4)")
    feedback: str = Field(..., description="평가 근거")
    model: str = Field(default="meta-llama/Llama-3.2-3B-Instruct", description="사용 모델")
```

> 📁 **파일 위치**: `~/projects/ai_service/src/scoring/router.py`
> **이 파일의 역할**: 평가 API 엔드포인트를 정의하는 라우터 (Spring의 Controller 대응)

```python
"""src/scoring/router.py — 평가 라우터 (Controller 대응)"""
import os
from fastapi import APIRouter
import requests
from src.scoring.models import ScoringRequest, ScoringResponse

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")

router = APIRouter(prefix="/api/scoring", tags=["평가"])

@router.post("/grade", response_model=ScoringResponse)
async def grade(request: ScoringRequest) -> ScoringResponse:
    """사용자 입력 텍스트를 평가합니다"""

    system_prompt = f"""당신은 {request.category} 평가 전문가입니다.
아래 평가 기준에 따라 0~4점으로 평가하세요.
반드시 JSON 형식으로 응답: {{"score": 정수, "feedback": "근거"}}"""

    user_prompt = f"""[평가 대상] {request.input_text}
[사용자 입력] {request.user_input}
[평가 기준] {request.rubric}"""

    # vLLM API 호출 (OpenAI 호환)
    response = requests.post(
        f"{VLLM_URL}/v1/chat/completions",
        json={
            "model": "meta-llama/Llama-3.2-3B-Instruct",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1
        }
    )
    result = response.json()["choices"][0]["message"]["content"]

    # JSON 파싱 (실제로는 더 robust한 파싱 필요)
    import json
    try:
        parsed = json.loads(result)
        return ScoringResponse(
            score=parsed["score"],
            feedback=parsed["feedback"]
        )
    except (json.JSONDecodeError, KeyError):
        return ScoringResponse(score=0, feedback=f"파싱 실패: {result[:100]}")
```

📁 **참고**: `src/main.py`에 라우터를 등록하는 예시입니다.

```python
"""src/main.py에 라우터 등록 추가"""
from fastapi import FastAPI
from src.scoring.router import router as scoring_router

app = FastAPI(title="AI 서비스 API")

app.include_router(scoring_router)  # 라우터 등록
```

### 3-3. 의존성 주입 (Depends) — 참고 패턴

> ⚠️ 아래는 **프로젝트가 커질 때 적용할 수 있는 설계 패턴 예시**입니다.
> 기존 `router.py`를 당장 수정할 필요는 없습니다. "이런 방식도 있다" 정도로 읽어주세요.

📁 **예시 파일 1**: `src/common/dependencies.py`

```python
"""src/common/dependencies.py — DI 패턴"""
import os
from functools import lru_cache
import requests

class LLMClient:
    """vLLM 연결 클라이언트"""
    def __init__(self, base_url: str = os.getenv("VLLM_URL", "http://localhost:8000")):
        self.base_url = base_url

    def generate(self, model: str, prompt: str, **kwargs) -> str:
        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                **kwargs
            }
        )
        return resp.json()["choices"][0]["message"]["content"]

@lru_cache  # 싱글톤 패턴 — 인스턴스를 한 번만 생성
def get_llm_client() -> LLMClient:
    return LLMClient()
```

📁 **예시 파일 2**: `src/scoring/router.py` (위 클라이언트를 사용하는 쪽)

```python
"""src/scoring/router.py — 평가 라우터"""
from fastapi import APIRouter, Depends
from src.common.dependencies import LLMClient, get_llm_client
from src.scoring.models import ScoringRequest

router = APIRouter(prefix="/api/scoring", tags=["평가"])

@router.post("/grade")
async def grade(
    request: ScoringRequest,
    client: LLMClient = Depends(get_llm_client)  # 의존성 주입
):
    result = client.generate(
        "meta-llama/Llama-3.2-3B-Instruct",
        prompt=f"[평가 대상] {request.input_text}\n[사용자 입력] {request.user_input}"
    )
    ...
```

> `dependencies.py`에서 클라이언트를 **정의**하고, `router.py`에서 `Depends()`로 **주입**받는 구조입니다.

---

## 4. 핵심 Python 라이브러리

### 4-1. Java 대응 라이브러리 목록

| 용도 | Java | Python | 설치 |
|------|------|--------|------|
| HTTP 클라이언트 | RestTemplate | `requests` | `pip install requests` |
| 비동기 HTTP | WebClient | `httpx` | `pip install httpx` |
| JSON 처리 | Jackson | `json` (내장) | 설치 불필요 |
| 데이터 검증 | Jakarta Validation | `pydantic` | `pip install pydantic` |
| 날짜/시간 | java.time | `datetime` (내장) | 설치 불필요 |
| 로깅 | SLF4J/Logback | `logging` (내장) | 설치 불필요 |
| 테스트 | JUnit | `pytest` | `pip install pytest` |
| 배열/행렬 | - | `numpy` | `pip install numpy` |
| 표 데이터 | - | `pandas` | `pip install pandas` |
| ML 평가 | - | `scikit-learn` | `pip install scikit-learn` |

### 4-2. 평가 지표 측정 코드 (scikit-learn) — 선택 실습

> 아래 코드를 **직접 실행해보고 싶다면** 파일로 저장 후 실행하세요. 지금은 읽기만 해도 됩니다.

📁 **실행해보려면**: `test_metrics.py`로 저장 → `python test_metrics.py`
⚠️ **사전 조건**: `pip install -r requirements.txt`를 먼저 실행하세요. 또는 개별 설치: `pip install scikit-learn`

```python
"""test_metrics.py — 평가 지표 계산 맛보기"""
from sklearn.metrics import cohen_kappa_score, f1_score, accuracy_score

# 전문가 평가 결과
expert_labels  = [4, 3, 2, 4, 1, 3, 4, 2, 3, 4]
# AI 평가 결과
ai_labels      = [4, 3, 2, 4, 1, 3, 4, 3, 3, 4]

# Cohen's Kappa (가중)
kappa = cohen_kappa_score(expert_labels, ai_labels, weights="quadratic")
print(f"Cohen's Kappa (Quadratic Weighted): {kappa:.4f}")

# Accuracy
accuracy = accuracy_score(expert_labels, ai_labels)
print(f"Accuracy: {accuracy:.4f}")

# F1 Score (Weighted)
f1 = f1_score(expert_labels, ai_labels, average="weighted")
print(f"F1 Score (Weighted): {f1:.4f}")
```

✅ **기대 출력**: 각 지표의 수치가 출력됩니다 (1.0에 가까울수록 전문가와 일치)

### 4-3. 비동기 HTTP (httpx) — 선택 실습

> 배치 처리에 활용할 수 있습니다. **vLLM 서버가 실행 중일 때만** 테스트 가능합니다.

📁 **실행해보려면**: `test_httpx.py`로 저장 → `python test_httpx.py` (vLLM 서버 실행 필요)
⚠️ **사전 조건**: `pip install -r requirements.txt`를 먼저 실행하세요. 또는 개별 설치: `pip install httpx`

```python
"""test_httpx.py — 비동기 vLLM 호출 맛보기"""
import os
import httpx
import asyncio

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")

async def classify_async(text: str) -> str:
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{VLLM_URL}/v1/chat/completions",
            json={
                "model": "meta-llama/Llama-3.2-3B-Instruct",
                "messages": [{"role": "user", "content": f"다음 텍스트를 분류하세요: {text}"}],
                "temperature": 0.1,
                "max_tokens": 256
            }
        )
        return response.json()["choices"][0]["message"]["content"]

# 5건 동시 분류
async def batch_classify():
    texts = [f"샘플 텍스트 {i}: 이 제품은 정말 {'좋습니다' if i % 2 == 0 else '별로입니다'}" for i in range(5)]
    results = await asyncio.gather(*[classify_async(t) for t in texts])
    for i, r in enumerate(results):
        print(f"텍스트 {i}: {r[:80]}")

asyncio.run(batch_classify())
```

✅ **기대 출력**: 5건의 분류 결과가 출력 (각 텍스트별 AI 응답)

---

## 5. 환경 설정 체크리스트

### 체크리스트

```
□ 1. Python 3.10+ 설치 확인
     python --version → 3.10 이상

□ 2. 가상환경 생성 및 활성화
     python -m venv .venv
     source .venv/bin/activate

□ 3. requirements.txt 작성 및 설치
     pip install -r requirements.txt

□ 4. GPU 환경 확인
     nvidia-smi → GPU 정보 출력

□ 5. vLLM 설치 및 Llama 모델 다운로드
     pip install vllm
     huggingface-cli download meta-llama/Llama-3.2-3B-Instruct

□ 6. vLLM 서버 시작 확인
     vllm serve ~/models/Llama-3.2-3B-Instruct --port 8000
     curl http://localhost:8000/health → 정상 응답

□ 7. Python에서 vLLM 호출 성공
     python vllm_test.py → 응답 출력

□ 8. FastAPI 서버 실행
     uvicorn src.main:app --reload --port 8080
     http://localhost:8080/docs → Swagger UI 확인

□ 9. 평가 API 테스트
     Swagger UI에서 POST /api/scoring/grade 실행 → 응답 확인
```

### Troubleshooting

**Q: `python` 명령이 안 됩니다**
```bash
# python3 시도
python3 --version
# 안 되면: PATH에 Python 경로 추가
# Windows: 시스템 환경변수 → PATH에 Python 경로 추가
# Linux/Mac: ~/.bashrc 또는 ~/.zshrc에 export PATH 추가
```

**Q: `nvidia-smi`가 안 됩니다**
```bash
# NVIDIA 드라이버가 설치되어 있는지 확인
# 설치 안 되어 있으면: https://www.nvidia.com/drivers 에서 다운로드
# CUDA Toolkit도 필요: https://developer.nvidia.com/cuda-toolkit
```

**Q: vLLM이 `CUDA out of memory`**
```bash
# GPU 메모리 부족 — 더 작은 모델 사용 또는 gpu-memory-utilization 조정
vllm serve ~/models/Llama-3.2-3B-Instruct \
  --gpu-memory-utilization 0.8 \
  --max-model-len 2048

# 또는 다른 GPU 프로세스 종료 후 재시도
nvidia-smi  # GPU 사용 중인 프로세스 확인
```

**Q: `pip install`에서 에러**
```bash
# Visual C++ Build Tools 필요 시 (Windows)
# https://visualstudio.microsoft.com/visual-cpp-build-tools/

# SSL 에러 시
pip install --trusted-host pypi.org --trusted-host pypi.python.org <패키지>
```

**Q: FastAPI 실행 시 `ModuleNotFoundError`**
```bash
# 가상환경이 활성화되어 있는지 확인
# (.venv) 표시가 없으면:
source .venv/bin/activate

# 패키지 재설치
pip install -r requirements.txt
```

> PowerShell 사용 시 가상환경 활성화: `.venv\Scripts\activate`

---
