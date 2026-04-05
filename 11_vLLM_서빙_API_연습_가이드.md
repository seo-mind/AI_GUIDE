# vLLM 서빙 API(에이피아이, Application Programming Interface) 연습 가이드
 
> vLLM(브이엘엘엠)은 LLM을 고속으로 서빙하는 오픈소스 서버입니다. 프로덕션 환경에서 대규모 모델을 서빙하는 데 사용됩니다.

> **연습 환경**: 로컬 PC (GPU 불필요) + Python 3.10+ + vLLM(브이엘엘엠)/Transformers(트랜스포머) + FastAPI(패스트에이피아이)
> **필요 사양**: RAM 8GB 이상, 디스크 3GB 여유
 
---
 
## 0. 전체 구조 미리보기
 
```
[클라이언트 요청]
     │
     ▼
┌──────────────────────────────┐
│  API Gateway (FastAPI)       │
│  - 인증 (API Key)            │
│  - 레이트 리밋               │
│  - 토큰 카운팅               │
│  - 프롬프트 캐싱             │
│  - 서킷 브레이커             │
└──────────┬───────────────────┘
           │ 라우팅
     ┌─────┼─────┬─────┬─────┐
     ▼     ▼     ▼     ▼     ▼
   분류  생성   대화  추천  검색
   서비스 서비스 서비스 서비스 서비스
     │     │     │     │     │
     └─────┼─────┴─────┴─────┘
           ▼
┌──────────────────────────────┐
│  LLM 백엔드                  │
│  연습: vLLM (Llama 3.2-3B)   │
│  프로덕션: vLLM (Llama 32B+) │
│  - LoRA 어댑터 스왑           │
│  - 모델 핫스왑               │
└──────────────────────────────┘
```
 
### 학습 진행 순서
 
```
Step 1: 환경 설정 + LLM 서버 확인             → 서버 없이 테스트
Step 2: config.py 작성                       → 설정 파일
Step 3: services.py 작성                     → 서비스 정의
Step 4: token_manager.py 작성                → 토큰 관리
Step 5: cache_manager.py 작성                → 캐시 관리
Step 6: circuit_breaker.py 작성              → 장애 대응
Step 7: health.py 작성                       → 헬스체크
Step 8: gateway.py 작성 (완성본)             → 메인 서버 ★
Step 9: 서버 실행 + test_client.py           → 종합 테스트
```
 
> 💡 각 Step마다 **파일 저장 → 확인** 절차가 있습니다. 한꺼번에 하지 말고 Step별로 진행하세요.
 
---
 
## 1. 목표
 
LLM(엘엘엠, Large Language Model) 서빙 인프라의 핵심 패턴을 로컬에서 연습한다.

### 요구사항 체크리스트

| # | 요구사항 | 연습 대상 |
|---|------------|----------|
| 1 | Kubernetes(쿠버네티스) 기반 LLM 서비스 분리 | ✅ 서비스별 엔드포인트 분리 |
| 2 | API 호출량 관리 | ✅ 레이트 리밋 + 토큰 카운팅 |
| 3 | 캐시 최적화 | ✅ 프롬프트 캐싱 |
| 4 | 프롬프트 최적화 | ✅ 서비스별 시스템 프롬프트 |
| 5 | LLM 모델 쉽게 변경 가능한 환경 | ✅ 모델 핫스왑 |
| 6 | LLM 기반 서비스 5개 이상 | ✅ 분류/생성/대화/추천/검색/피드백 |
| 7 | LoRA 어댑터 관리 | ✅ 어댑터 스왑 시뮬레이션 |
| 8 | 안정적 서비스 운영 | ✅ 헬스체크 + 서킷 브레이커 |
| 9 | 동시접속 처리 | ✅ asyncio 큐잉 |
 
---
 
## 2. 환경 설정
 
### 2-1. 프로젝트 폴더 및 가상환경 생성
 
```bash
# 프로젝트 폴더 생성
mkdir -p ~/projects/vllm-serving-practice
cd ~/projects/vllm-serving-practice

# 가상환경 생성 및 활성화
python -m venv venv
source venv/bin/activate
```
 
> ⚠️ 이후 모든 명령은 **가상환경이 활성화된 상태**에서 실행합니다.
> 프롬프트 앞에 `(venv)`가 보이면 정상입니다.
 
### 2-2. 필수 패키지 설치

```bash
pip install fastapi uvicorn httpx tiktoken cachetools pydantic
```
 
| 패키지 | 용도 |
|--------|------|
| fastapi | API Gateway 서버 |
| uvicorn | ASGI 서버 |
| httpx | 비동기 HTTP 클라이언트 (LLM 호출) |
| tiktoken | OpenAI 호환 토큰 카운팅 |
| cachetools | 프롬프트 캐싱 (TTLCache) |
| pydantic | 데이터 검증 |
 
### 2-3. vLLM 서버 + 모델 실행

```bash
# vLLM 설치 (GPU 환경)
pip install vllm

# vLLM 서버 시작 (OpenAI 호환 API)
vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000

# OpenAI 호환 API 테스트
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"meta-llama/Llama-3.2-3B-Instruct","messages":[{"role":"user","content":"안녕"}]}'
```

> **핵심 포인트**: vLLM은 `http://localhost:8000/v1/` 경로에서 OpenAI 호환 API를 제공한다.
> 모델만 교체하면 동일한 API 구조로 다양한 모델을 서빙할 수 있다.
 
### 2-4. vLLM 프로덕션 설정 참고

```bash
# 프로덕션 환경에서의 vLLM 실행 예시 (GPU 필요)
# pip install vllm
# python -m vllm.entrypoints.openai.api_server \
#     --model meta-llama/Llama-3.1-8B-Instruct \
#     --tensor-parallel-size 1 \
#     --gpu-memory-utilization 0.9 \
#     --max-model-len 4096 \
#     --port 8000 \
#     --enable-lora \
#     --max-lora-rank 16
```

| 항목 | 연습 환경 | 프로덕션 환경 |
|------|-------------|-------------|
| 모델 | Llama 3.2-3B-Instruct | Llama 3.1-8B-Instruct |
| GPU(지피유, Graphics Processing Unit) | 선택 (CPU 가능) | 필수 |
| API | OpenAI 호환 | OpenAI 호환 |
| LoRA | 시뮬레이션 | `--enable-lora` |
| TP | N/A | `--tensor-parallel-size 1` |
| 포트 | 8000 | 8000 |
 
### 2-5. 환경 설정 확인 (Step-by-Step)
 
**Step 1**: 필수 패키지가 모두 설치되었는지 확인합니다.

```bash
pip install fastapi uvicorn httpx tiktoken cachetools pydantic
```

✅ **기대 출력**: `Successfully installed ...` 또는 `Requirement already satisfied ...`

**Step 2**: vLLM 서버가 실행 중이고 모델이 로드되었는지 확인합니다.

```bash
# vLLM 서버 상태 확인
curl http://localhost:8000/v1/models
```

✅ **기대 출력**: `{"data":[{"id":"meta-llama/Llama-3.2-3B-Instruct",...}]}`

> ❌ **Connection refused**: `vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000` 명령으로 서버를 먼저 시작하세요.

**Step 3**: OpenAI 호환 API가 동작하는지 테스트합니다.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"meta-llama/Llama-3.2-3B-Instruct","messages":[{"role":"user","content":"안녕"}],"max_tokens":50}'
```

✅ **기대 출력**: `{"choices":[{"message":{"content":"안녕하세요!..."}}]}`
 
### 2-6. 프로젝트 구조 (완성 시)
 
```
vllm-serving-practice/
├── venv/               # 가상환경 (직접 수정하지 않음)
├── config.py            # Step 2: 설정 관리
├── services.py          # Step 3: 도메인별 서비스 정의
├── token_manager.py     # Step 4: 토큰 관리
├── cache_manager.py     # Step 5: 프롬프트 캐싱
├── circuit_breaker.py   # Step 6: 서킷 브레이커
├── health.py            # Step 7: 헬스체크
├── gateway.py           # Step 8: API Gateway (메인) ★
└── test_client.py       # Step 9: 테스트 클라이언트
```
 
> 💡 **파일 만드는 방법**: VS Code에서 폴더를 열고 → 새 파일 → 파일명 입력 → 코드 붙여넣기 → 저장(Ctrl+S)
 
---
 
## 3. Step 2: 설정 관리 (`config.py`)
 
> 💡 **이 파일의 역할**: 모델 정보, API 키, 레이트 리밋 설정 등을 한곳에서 관리합니다.
 
아래 코드를 **`config.py`** 파일로 저장하세요.
 
```python
"""config.py - API Gateway 설정 관리"""
import os
from pydantic import BaseModel
from typing import Dict, Optional
 
 
class ModelConfig(BaseModel):
    """LLM 모델 설정"""
    name: str
    base_url: str
    api_key: str = "none"  # 로컬 서버는 키 불필요
    max_tokens: int = 1024
    temperature: float = 0.3
 
 
class ServiceConfig(BaseModel):
    """서비스별 설정"""
    name: str
    model: str
    system_prompt: str
    max_tokens: int = 1024
    temperature: float = 0.3
    lora_adapter: Optional[str] = None  # LoRA 어댑터 경로
 
 
class GatewayConfig(BaseModel):
    """게이트웨이 전체 설정"""
    # 모델 레지스트리: 쉽게 변경 가능한 구조
    models: Dict[str, ModelConfig] = {
        "default": ModelConfig(
            name="meta-llama/Llama-3.2-3B-Instruct",
            base_url=os.getenv("LLM_URL", "http://localhost:8000") + "/v1",
        ),
        "backup": ModelConfig(
            name="meta-llama/Llama-3.2-3B-Instruct",
            base_url=os.getenv("LLM_URL", "http://localhost:8000") + "/v1",
            temperature=0.1,
        ),
    }
    # 현재 활성 모델
    active_model: str = "default"
    # API 키 목록 (인증용)
    api_keys: Dict[str, str] = {
        "test-key-001": "팀A",
        "test-key-002": "팀B",
        "admin-key": "관리자",
    }
    # 레이트 리밋 (분당 요청 수)
    rate_limit_per_minute: int = 30
    # 토큰 한도 (일당)
    daily_token_limit: int = 100000
 
 
config = GatewayConfig()
```
 
**✅ 저장 확인**: `config.py` 파일이 프로젝트 폴더에 생성되었는지 확인합니다.
 
```bash
python -c "from config import config; print('✅ config.py 로드 성공:', config.active_model)"
```
 
---
 
## 4. Step 3: 도메인별 서비스 정의 (`services.py`)

> 💡 **이 파일의 역할**: 분류·생성·대화 등 6개 서비스의 프롬프트와 설정을 정의합니다.

아래 코드를 **`services.py`** 파일로 저장하세요.

```python
"""services.py - 도메인별 LLM 서비스 정의 (6개 이상)"""
from config import ServiceConfig
 
 
# ============================================================
# 서비스별 시스템 프롬프트 + LoRA 어댑터 매핑
# ============================================================
SERVICES = {
    "scoring": ServiceConfig(
        name="자동분류",
        model="default",
        system_prompt=(
            "당신은 텍스트 자동분류 전문가입니다.\n"
            "평가 기준에 따라 입력 텍스트를 0~4점으로 분류하고,\n"
            "반드시 JSON 형식으로 응답하세요:\n"
            '{"score": 점수, "reasoning": "분류근거", "feedback": "피드백"}'
        ),
        temperature=0.1,
        max_tokens=512,
        lora_adapter="lora/scoring-adapter",  # 프로덕션 LoRA 경로
    ),
    "generation": ServiceConfig(
        name="콘텐츠생성",
        model="default",
        system_prompt=(
            "당신은 콘텐츠 생성 전문가입니다.\n"
            "기준에 맞는 텍스트를 생성하세요.\n"
            "형식: 서술형, 선택형, 단답형 중 지정된 형식으로 생성하세요."
        ),
        temperature=0.7,
        max_tokens=1024,
        lora_adapter="lora/generation-adapter",
    ),
    "tutor": ServiceConfig(
        name="AI대화",
        model="default",
        system_prompt=(
            "당신은 친절한 AI 대화 도우미입니다.\n"
            "사용자의 수준에 맞춰 쉽게 설명하고,\n"
            "적절한 안내를 제공하세요.\n"
            "직접 답을 알려주지 말고 힌트를 통해 스스로 찾도록 유도하세요."
        ),
        temperature=0.5,
        max_tokens=1024,
        lora_adapter="lora/tutor-adapter",
    ),
    "recommend": ServiceConfig(
        name="콘텐츠추천",
        model="default",
        system_prompt=(
            "당신은 콘텐츠 추천 전문가입니다.\n"
            "사용자의 분석 결과와 이력을 기반으로\n"
            "적합한 콘텐츠를 추천하세요.\n"
            'JSON 형식으로 응답: [{"title": ..., "reason": ...}]'
        ),
        temperature=0.3,
        max_tokens=512,
        lora_adapter=None,
    ),
    "search": ServiceConfig(
        name="통합검색",
        model="default",
        system_prompt=(
            "당신은 콘텐츠 검색 도우미입니다.\n"
            "사용자 질문을 분석하여 검색 의도를 파악하고,\n"
            "관련 정보를 정리하여 제공하세요."
        ),
        temperature=0.2,
        max_tokens=512,
        lora_adapter=None,
    ),
    "feedback": ServiceConfig(
        name="분류피드백",
        model="default",
        system_prompt=(
            "당신은 사용자 맞춤형 피드백 전문가입니다.\n"
            "분류 결과를 바탕으로 구체적이고 유용한 피드백을 작성하세요.\n"
            "부족한 부분에 대한 보완 방향을 제시하세요."
        ),
        temperature=0.4,
        max_tokens=768,
        lora_adapter="lora/feedback-adapter",
    ),
}

# 도메인별 추가 프롬프트
SUBJECT_PROMPTS = {
    "텍스트": "도메인: 텍스트. 문법, 독해, 작문 영역을 다룹니다.",
    "번역": "도메인: 번역. 어휘, 문법, 독해 영역을 다룹니다.",
    "수리": "도메인: 수리. 수와 연산, 논리, 패턴 영역을 다룹니다.",
    "분석": "도메인: 분석. 데이터, 통계, 트렌드 영역을 다룹니다.",
    "과학": "도메인: 과학. 물질, 에너지, 생명, 지구 영역을 다룹니다.",
}
 
 
def get_service_config(service_name: str, subject: str = None) -> dict:
    """서비스 설정 + 도메인별 프롬프트 조합"""
    if service_name not in SERVICES:
        raise ValueError(f"알 수 없는 서비스: {service_name}")
 
    svc = SERVICES[service_name]
    system_prompt = svc.system_prompt
 
    if subject and subject in SUBJECT_PROMPTS:
        system_prompt = f"{SUBJECT_PROMPTS[subject]}\n\n{system_prompt}"
 
    return {
        "name": svc.name,
        "system_prompt": system_prompt,
        "model": svc.model,
        "max_tokens": svc.max_tokens,
        "temperature": svc.temperature,
        "lora_adapter": svc.lora_adapter,
    }
```
 
**✅ 저장 확인**:
 
```bash
python -c "from services import SERVICES; print('✅ services.py 로드 성공:', list(SERVICES.keys()))"
```
 
기대 출력: `✅ services.py 로드 성공: ['scoring', 'generation', 'tutor', 'recommend', 'search', 'feedback']`
 
---
 
## 5. Step 4: 토큰 관리 (`token_manager.py`)
 
> 💡 **이 파일의 역할**: API 호출마다 토큰 사용량을 기록하고, 일일 한도를 관리합니다.
 
아래 코드를 **`token_manager.py`** 파일로 저장하세요.
 
```python
"""token_manager.py - 토큰 카운팅 및 비용 추적"""
from datetime import date, datetime
from typing import Dict, List, Optional
from collections import defaultdict
from pydantic import BaseModel
 
 
class TokenUsageRecord(BaseModel):
    """토큰 사용 기록"""
    timestamp: str
    api_key: str
    service: str
    subject: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost: float  # 원 단위
 
 
class TokenManager:
    """토큰 사용량 관리"""
 
    # 토큰당 추정 비용 (원) — 프로덕션 기준 참고용
    COST_PER_INPUT_TOKEN = 0.02    # 입력 토큰
    COST_PER_OUTPUT_TOKEN = 0.06   # 출력 토큰 (3배)
 
    def __init__(self, daily_limit: int = 100000):
        self.daily_limit = daily_limit
        # {api_key: {date_str: {"input": n, "output": n}}}
        self.usage: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(
            lambda: defaultdict(lambda: {"input": 0, "output": 0})
        )
        self.records: List[TokenUsageRecord] = []
 
    def count_tokens_korean(self, text: str) -> int:
        """한국어 텍스트 토큰 수 추정"""
        if not text:
            return 0
        # 한국어: 글자당 약 1.5~2 토큰 (BPE 기준)
        # 영어: 단어당 약 1.3 토큰
        korean_chars = sum(1 for c in text if '\uac00' <= c <= '\ud7af')
        other_chars = len(text) - korean_chars
        return int(korean_chars * 1.8 + other_chars * 0.4)
 
    def record_usage(
        self,
        api_key: str,
        service: str,
        subject: Optional[str],
        input_tokens: int,
        output_tokens: int,
    ):
        """토큰 사용량 기록"""
        today = date.today().isoformat()
        total = input_tokens + output_tokens
        cost = (
            input_tokens * self.COST_PER_INPUT_TOKEN
            + output_tokens * self.COST_PER_OUTPUT_TOKEN
        )
 
        self.usage[api_key][today]["input"] += input_tokens
        self.usage[api_key][today]["output"] += output_tokens
 
        record = TokenUsageRecord(
            timestamp=datetime.now().isoformat(),
            api_key=api_key,
            service=service,
            subject=subject or "공통",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total,
            estimated_cost=round(cost, 2),
        )
        self.records.append(record)
 
    def get_daily_usage(self, api_key: str) -> dict:
        """일일 사용량 조회"""
        today = date.today().isoformat()
        usage = self.usage[api_key][today]
        total = usage["input"] + usage["output"]
        return {
            "date": today,
            "input_tokens": usage["input"],
            "output_tokens": usage["output"],
            "total_tokens": total,
            "daily_limit": self.daily_limit,
            "remaining": max(0, self.daily_limit - total),
            "usage_percent": round(total / self.daily_limit * 100, 1),
        }
 
    def get_cost_summary(self, api_key: str = None) -> dict:
        """비용 요약"""
        records = self.records
        if api_key:
            records = [r for r in records if r.api_key == api_key]
 
        total_cost = sum(r.estimated_cost for r in records)
        by_service = defaultdict(float)
        for r in records:
            by_service[r.service] += r.estimated_cost
 
        return {
            "total_cost_krw": round(total_cost, 2),
            "total_requests": len(records),
            "by_service": dict(by_service),
        }
 
    def is_within_limit(self, api_key: str, estimated_tokens: int) -> bool:
        """한도 내인지 확인"""
        today = date.today().isoformat()
        usage = self.usage[api_key][today]
        current = usage["input"] + usage["output"]
        return (current + estimated_tokens) <= self.daily_limit
 
 
# 전역 인스턴스
token_manager = TokenManager(daily_limit=100000)
```
 
**✅ 저장 확인**:
 
```bash
python -c "from token_manager import token_manager; print('✅ token_manager.py 로드 성공')"
```
 
---
 
## 6. Step 5: 프롬프트 캐싱 (`cache_manager.py`)
 
> 💡 **이 파일의 역할**: 동일한 질문이 반복되면 LLM을 다시 호출하지 않고 캐시에서 바로 응답합니다.
 
아래 코드를 **`cache_manager.py`** 파일로 저장하세요.
 
```python
"""cache_manager.py - 프롬프트 캐싱으로 응답시간 최적화"""
import hashlib
import json
import time
from typing import Optional, Dict, Any
from cachetools import TTLCache
 
 
class PromptCacheManager:
    """프롬프트 캐싱 관리"""
 
    def __init__(self, maxsize: int = 200, ttl: int = 300):
        """
        Args:
            maxsize: 최대 캐시 항목 수
            ttl: 캐시 유효 시간 (초), 기본 5분
        """
        self.cache = TTLCache(maxsize=maxsize, ttl=ttl)
        self.stats = {
            "hits": 0,
            "misses": 0,
        }
 
    def _make_key(self, service: str, subject: str, messages: list) -> str:
        """캐시 키 생성 (메시지 내용 해시)"""
        payload = json.dumps({
            "service": service,
            "subject": subject or "",
            "messages": messages,
        }, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()
 
    def get(self, service: str, subject: str, messages: list) -> Optional[Dict[str, Any]]:
        """캐시에서 응답 조회"""
        key = self._make_key(service, subject, messages)
        result = self.cache.get(key)
        if result is not None:
            self.stats["hits"] += 1
            # 원본 보호를 위해 복사본 반환
            return dict(result)
        self.stats["misses"] += 1
        return None
 
    def put(self, service: str, subject: str, messages: list, response: Dict[str, Any]):
        """캐시에 응답 저장"""
        key = self._make_key(service, subject, messages)
        self.cache[key] = {
            **response,
            "cached_at": time.time(),
        }
 
    def invalidate(self, service: str = None):
        """캐시 무효화 (서비스별 또는 전체)"""
        if service is None:
            self.cache.clear()
            return
        keys_to_delete = []
        for key, value in self.cache.items():
            if value.get("service") == service:
                keys_to_delete.append(key)
        for key in keys_to_delete:
            del self.cache[key]
 
    def get_stats(self) -> dict:
        """캐시 통계"""
        total = self.stats["hits"] + self.stats["misses"]
        hit_rate = (self.stats["hits"] / total * 100) if total > 0 else 0.0
        return {
            "total_requests": total,
            "hits": self.stats["hits"],
            "misses": self.stats["misses"],
            "hit_rate_percent": round(hit_rate, 1),
            "cache_size": len(self.cache),
            "max_size": self.cache.maxsize,
            "ttl_seconds": int(self.cache.ttl),
        }
 
 
# 전역 인스턴스
cache_manager = PromptCacheManager(maxsize=200, ttl=300)
```
 
**✅ 저장 확인**:
 
```bash
python -c "from cache_manager import cache_manager; print('✅ cache_manager.py 로드 성공')"
```
 
---
 
## 7. Step 6: 서킷 브레이커 (`circuit_breaker.py`)
 
> 💡 **이 파일의 역할**: LLM 백엔드에 장애가 발생하면 자동으로 요청을 차단하고, 복구되면 다시 통과시킵니다.
 
아래 코드를 **`circuit_breaker.py`** 파일로 저장하세요.
 
```python
"""circuit_breaker.py - 서킷 브레이커 패턴 구현"""
import time
from enum import Enum
from typing import Optional
 
 
class CircuitState(str, Enum):
    CLOSED = "CLOSED"        # 정상 — 요청 통과
    OPEN = "OPEN"            # 차단 — 요청 거부
    HALF_OPEN = "HALF_OPEN"  # 복구 시도 — 제한적 통과
 
 
class CircuitBreaker:
    """
    서킷 브레이커 패턴
    - CLOSED: 정상 상태, 모든 요청 통과
    - OPEN: 장애 감지, 모든 요청 차단 (폴백 응답 반환)
    - HALF_OPEN: 복구 시도, 일부 요청만 통과
    """
 
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 30,
        half_open_max_calls: int = 3,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
 
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: Optional[float] = None
        self.half_open_calls = 0
 
        # 통계
        self.stats = {
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "rejected_calls": 0,
            "state_transitions": [],
        }
 
    def can_execute(self) -> bool:
        """요청 실행 가능 여부 판단"""
        self.stats["total_calls"] += 1
 
        if self.state == CircuitState.CLOSED:
            return True
 
        if self.state == CircuitState.OPEN:
            if self._should_attempt_recovery():
                self._transition_to(CircuitState.HALF_OPEN)
                return True
            self.stats["rejected_calls"] += 1
            return False
 
        if self.state == CircuitState.HALF_OPEN:
            if self.half_open_calls < self.half_open_max_calls:
                self.half_open_calls += 1
                return True
            self.stats["rejected_calls"] += 1
            return False
 
        return False
 
    def record_success(self):
        """성공 기록"""
        self.stats["successful_calls"] += 1
        self.success_count += 1
 
        if self.state == CircuitState.HALF_OPEN:
            if self.success_count >= self.half_open_max_calls:
                self._transition_to(CircuitState.CLOSED)
 
        self.failure_count = 0
 
    def record_failure(self):
        """실패 기록"""
        self.stats["failed_calls"] += 1
        self.failure_count += 1
        self.last_failure_time = time.time()
        self.success_count = 0
 
        if self.failure_count >= self.failure_threshold:
            self._transition_to(CircuitState.OPEN)
 
    def _should_attempt_recovery(self) -> bool:
        """복구 시도 시점인지 확인"""
        if self.last_failure_time is None:
            return True
        elapsed = time.time() - self.last_failure_time
        return elapsed >= self.recovery_timeout
 
    def _transition_to(self, new_state: CircuitState):
        """상태 전이"""
        old_state = self.state
        self.state = new_state
        self.stats["state_transitions"].append({
            "from": old_state.value,
            "to": new_state.value,
            "time": time.time(),
        })
 
        if new_state == CircuitState.CLOSED:
            self.failure_count = 0
            self.half_open_calls = 0
        elif new_state == CircuitState.HALF_OPEN:
            self.half_open_calls = 0
            self.success_count = 0
 
    def get_fallback_response(self, service: str) -> dict:
        """폴백 응답 생성 (서킷 OPEN 시)"""
        fallbacks = {
            "scoring": {
                "content": '{"score": -1, "reasoning": "서비스 일시 중단", "feedback": "잠시 후 다시 시도해주세요."}',
            },
            "tutor": {
                "content": "죄송합니다. AI 튜터가 잠시 쉬고 있어요. 조금만 기다려주세요!",
            },
            "generation": {
                "content": "문항 생성 서비스가 일시적으로 중단되었습니다. 잠시 후 다시 시도해주세요.",
            },
        }
        return fallbacks.get(service, {
            "content": "서비스가 일시적으로 중단되었습니다. 잠시 후 다시 시도해주세요.",
        })
 
    def get_status(self) -> dict:
        """서킷 브레이커 상태 조회"""
        return {
            "state": self.state.value,
            "failure_count": self.failure_count,
            "failure_threshold": self.failure_threshold,
            "recovery_timeout_seconds": self.recovery_timeout,
            "last_failure": self.last_failure_time,
            "stats": self.stats,
        }
 
 
# 전역 인스턴스
circuit = CircuitBreaker(failure_threshold=5, recovery_timeout=30)
```
 
### 서킷 브레이커 상태 전이 다이어그램
 
```
                    성공률 정상
        ┌────────────────────────────┐
        │                            │
        ▼                            │
   ┌─────────┐   연속 실패 ≥ 5   ┌───┴────┐
   │ CLOSED  │ ───────────────→ │  OPEN  │
   │ (정상)   │                   │ (차단)  │
   └─────────┘                   └───┬────┘
        ▲                            │
        │     복구 성공 ≥ 3          │ recovery_timeout 경과
        │                            │
   ┌────┴──────┐                     │
   │ HALF_OPEN │ ←───────────────────┘
   │ (복구시도)  │
   └───────────┘
        │
        │ 복구 실패
        ▼
   ┌─────────┐
   │  OPEN   │ (다시 차단)
   └─────────┘
```
 
**✅ 저장 확인**:
 
```bash
python -c "from circuit_breaker import circuit; print('✅ circuit_breaker.py 로드 성공:', circuit.state)"
```
 
---
 
## 8. Step 7: 헬스체크 (`health.py`)
 
> 💡 **이 파일의 역할**: 서버가 살아있는지, LLM 백엔드가 정상인지 확인하는 엔드포인트입니다.
 
아래 코드를 **`health.py`** 파일로 저장하세요.
 
```python
"""health.py - 헬스체크, 레디니스, 시스템 리소스 확인"""
import os
import platform
 
import httpx
 
from config import config
 
 
async def check_llm_backend() -> dict:
    """LLM 백엔드(vLLM) 상태 확인"""
    model_config = config.models.get(config.active_model)
    if not model_config:
        return {"status": "error", "detail": "활성 모델 없음"}
 
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            # vLLM의 /v1/models로 모델 목록 확인
            base = model_config.base_url
            response = await client.get(f"{base}/models")
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                return {
                    "status": "healthy",
                    "available_models": model_names,
                    "active_model": model_config.name,
                }
            return {"status": "degraded", "detail": f"HTTP {response.status_code}"}
    except Exception as e:
        return {"status": "unhealthy", "detail": str(e)}
 
 
async def check_system_resources() -> dict:
    """시스템 리소스 상태 확인 (간이)"""
    return {
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
```
 
**✅ 저장 확인**:
 
```bash
python -c "from health import check_llm_backend; print('✅ health.py 로드 성공')"
```
 
---
 
## 9. Step 8: API Gateway 메인 (`gateway.py`) ★
 
> ⚠️ **핵심 파일입니다.** 위에서 만든 6개 모듈을 모두 import하여 사용합니다.
> 반드시 **Step 2~7의 파일이 모두 저장**된 상태에서 진행하세요.
 
아래 코드를 **`gateway.py`** 파일로 저장하세요.
 
```python
"""gateway.py - FastAPI 기반 API Gateway (완성본)"""
import time
import asyncio
import json
from datetime import datetime
from typing import Dict, Optional, List
from collections import defaultdict
 
from fastapi import FastAPI, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
 
# ── 모듈 import ──────────────────────────────────
from config import config, ModelConfig
from services import get_service_config, SERVICES
from token_manager import token_manager
from cache_manager import cache_manager
from circuit_breaker import circuit, CircuitState
from health import check_llm_backend, check_system_resources
 
 
# ============================================================
# FastAPI 앱 생성
# ============================================================
app = FastAPI(
    title="AI LLM Gateway",
    description="LLM 모델 서빙 - API Gateway",
    version="1.0.0",
)
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
 
START_TIME = time.time()
 
 
# ============================================================
# 상태 저장소 (메모리 기반, 프로덕션에서는 Redis)
# ============================================================
# 레이트 리밋 추적: {api_key: [timestamp, ...]}
rate_limit_tracker: Dict[str, list] = defaultdict(list)
 
# 요청 메트릭스
metrics = {
    "total_requests": 0,
    "successful_requests": 0,
    "failed_requests": 0,
    "total_tokens_used": 0,
}
 
# 동시 LLM 호출 제한 (세마포어)
MAX_CONCURRENT_LLM_CALLS = 5
llm_semaphore = asyncio.Semaphore(MAX_CONCURRENT_LLM_CALLS)
 
# 큐 상태
queue_status = {
    "active_requests": 0,
    "max_concurrent": MAX_CONCURRENT_LLM_CALLS,
    "queued_requests": 0,
    "total_processed": 0,
}
 
# LoRA 어댑터 목록 (시뮬레이션)
loaded_adapters: Dict[str, dict] = {}
 
 
# ============================================================
# 요청/응답 모델
# ============================================================
class ChatMessage(BaseModel):
    role: str
    content: str
 
class ChatRequest(BaseModel):
    service: str  # scoring, generation, tutor, recommend, search, feedback
    subject: Optional[str] = None  # 도메인/카테고리
    messages: List[ChatMessage]
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    use_cache: bool = True
 
class ChatResponse(BaseModel):
    service: str
    model: str
    content: str
    tokens_used: int
    cached: bool
    latency_ms: float
    lora_adapter: Optional[str] = None
 
class ModelRegistration(BaseModel):
    model_id: str
    name: str
    base_url: str
    api_key: str = "ollama"
    max_tokens: int = 1024
    temperature: float = 0.3
 
class ModelSwapRequest(BaseModel):
    model_id: str
 
class LoRAAdapterInfo(BaseModel):
    adapter_id: str
    service: str
    rank: int = 8
    alpha: int = 16
    path: str
 
class BatchRequest(BaseModel):
    requests: List[ChatRequest]
 
class BatchResponse(BaseModel):
    results: List[dict]
    total_latency_ms: float
    successful: int
    failed: int
 
 
# ============================================================
# 공통 함수
# ============================================================
def verify_api_key(api_key: str) -> str:
    """API 키 검증, 팀 이름 반환"""
    if api_key not in config.api_keys:
        raise HTTPException(status_code=401, detail="유효하지 않은 API 키입니다.")
    return config.api_keys[api_key]
 
 
def check_rate_limit(api_key: str):
    """분당 요청 수 제한 확인"""
    now = time.time()
    window = 60  # 1분
    rate_limit_tracker[api_key] = [
        t for t in rate_limit_tracker[api_key] if now - t < window
    ]
    if len(rate_limit_tracker[api_key]) >= config.rate_limit_per_minute:
        raise HTTPException(
            status_code=429,
            detail=f"레이트 리밋 초과: 분당 {config.rate_limit_per_minute}회 제한",
        )
    rate_limit_tracker[api_key].append(now)
 
 
def count_tokens(text: str) -> int:
    """한국어 텍스트 토큰 수 추정 (간이 방식)"""
    return max(1, int(len(text) * 1.5))
 
 
async def call_llm(
    model_config: ModelConfig,
    messages: list,
    max_tokens: int,
    temperature: float,
    retries: int = 3,
) -> tuple:
    """LLM API 호출 (재시도 로직 포함)"""
    for attempt in range(retries):
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    f"{model_config.base_url}/chat/completions",
                    json={
                        "model": model_config.name,
                        "messages": messages,
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                    },
                    headers={"Authorization": f"Bearer {model_config.api_key}"},
                )
                response.raise_for_status()
                data = response.json()
 
                content = data["choices"][0]["message"]["content"]
                tokens_used = data.get("usage", {}).get("total_tokens", count_tokens(content))
                return content, tokens_used
        except (httpx.HTTPError, KeyError) as e:
            if attempt < retries - 1:
                wait_time = 2 ** attempt  # 지수 백오프
                await asyncio.sleep(wait_time)
                continue
            raise e
 
 
async def call_llm_with_concurrency(
    model_config: ModelConfig,
    messages: list,
    max_tokens: int,
    temperature: float,
) -> tuple:
    """세마포어로 동시 호출 수 제한"""
    queue_status["queued_requests"] += 1
    try:
        async with llm_semaphore:
            queue_status["queued_requests"] -= 1
            queue_status["active_requests"] += 1
            try:
                result = await call_llm(
                    model_config=model_config,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                queue_status["total_processed"] += 1
                return result
            finally:
                queue_status["active_requests"] -= 1
    except Exception:
        queue_status["queued_requests"] = max(0, queue_status["queued_requests"] - 1)
        raise
 
 
# ============================================================
# 메인 엔드포인트: /v1/chat
# ============================================================
@app.post("/v1/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    x_api_key: str = Header(..., alias="X-API-Key"),
):
    """통합 채팅 엔드포인트 - 서비스별 라우팅"""
    start_time = time.time()
    metrics["total_requests"] += 1
 
    # 1. 인증
    team = verify_api_key(x_api_key)
 
    # 2. 레이트 리밋
    check_rate_limit(x_api_key)
 
    # 3. 서비스 설정 로드
    try:
        svc_config = get_service_config(request.service, request.subject)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
 
    # 4. 토큰 추정 및 한도 확인
    input_text = " ".join([m.content for m in request.messages])
    estimated_tokens = count_tokens(input_text) + (request.max_tokens or svc_config["max_tokens"])
    if not token_manager.is_within_limit(x_api_key, estimated_tokens):
        raise HTTPException(
            status_code=429,
            detail="일일 토큰 한도를 초과했습니다.",
        )
 
    # 5. 캐시 확인
    if request.use_cache:
        msg_dicts = [{"role": m.role, "content": m.content} for m in request.messages]
        cached = cache_manager.get(request.service, request.subject, msg_dicts)
        if cached:
            cached["cached"] = True
            cached["latency_ms"] = round((time.time() - start_time) * 1000, 2)
            return ChatResponse(**cached)
 
    # 6. 서킷 브레이커 확인
    if not circuit.can_execute():
        fallback = circuit.get_fallback_response(request.service)
        raise HTTPException(
            status_code=503,
            detail=fallback["content"],
        )
 
    # 7. LLM 호출 (동시접속 제한 적용)
    model_config = config.models[config.active_model]
    messages = [{"role": "system", "content": svc_config["system_prompt"]}]
    messages += [{"role": m.role, "content": m.content} for m in request.messages]
 
    try:
        content, tokens_used = await call_llm_with_concurrency(
            model_config=model_config,
            messages=messages,
            max_tokens=request.max_tokens or svc_config["max_tokens"],
            temperature=request.temperature or svc_config["temperature"],
        )
        circuit.record_success()
    except Exception as e:
        circuit.record_failure()
        metrics["failed_requests"] += 1
        raise HTTPException(status_code=502, detail=f"LLM 호출 실패: {str(e)}")
 
    # 8. 토큰 사용량 기록
    input_tokens = count_tokens(input_text)
    output_tokens = count_tokens(content)
    token_manager.record_usage(x_api_key, request.service, request.subject, input_tokens, output_tokens)
    metrics["total_tokens_used"] += tokens_used
 
    # 9. 응답 구성
    latency_ms = round((time.time() - start_time) * 1000, 2)
    response_data = {
        "service": request.service,
        "model": model_config.name,
        "content": content,
        "tokens_used": tokens_used,
        "cached": False,
        "latency_ms": latency_ms,
        "lora_adapter": svc_config["lora_adapter"],
    }
 
    # 10. 캐시 저장
    if request.use_cache:
        msg_dicts = [{"role": m.role, "content": m.content} for m in request.messages]
        cache_manager.put(request.service, request.subject, msg_dicts, response_data)
 
    metrics["successful_requests"] += 1
    return ChatResponse(**response_data)
 
 
# ============================================================
# 배치 요청 엔드포인트
# ============================================================
@app.post("/v1/chat/batch", response_model=BatchResponse)
async def batch_chat_endpoint(
    batch: BatchRequest,
    x_api_key: str = Header(..., alias="X-API-Key"),
):
    """여러 서비스 요청을 동시에 처리 (다중 도메인 동시 분류 등)"""
    start_time = time.time()
    verify_api_key(x_api_key)
    check_rate_limit(x_api_key)
 
    async def process_one(req: ChatRequest) -> dict:
        svc_config = get_service_config(req.service, req.subject)
        model_config = config.models[config.active_model]
        msgs = [{"role": "system", "content": svc_config["system_prompt"]}]
        msgs += [{"role": m.role, "content": m.content} for m in req.messages]
        content, tokens_used = await call_llm_with_concurrency(
            model_config=model_config,
            messages=msgs,
            max_tokens=req.max_tokens or svc_config["max_tokens"],
            temperature=req.temperature or svc_config["temperature"],
        )
        return {"content": content, "tokens_used": tokens_used, "model": model_config.name}
 
    results_raw = await asyncio.gather(
        *[process_one(req) for req in batch.requests],
        return_exceptions=True,
    )
 
    processed = []
    successful = failed = 0
    for i, result in enumerate(results_raw):
        if isinstance(result, Exception):
            processed.append({"index": i, "service": batch.requests[i].service, "error": str(result), "status": "failed"})
            failed += 1
        else:
            processed.append({"index": i, "service": batch.requests[i].service, "status": "success", **result})
            successful += 1
 
    return BatchResponse(
        results=processed,
        total_latency_ms=round((time.time() - start_time) * 1000, 2),
        successful=successful,
        failed=failed,
    )
 
 
# ============================================================
# 토큰 관리 엔드포인트
# ============================================================
@app.get("/v1/tokens/usage")
async def get_token_usage(x_api_key: str = Header(..., alias="X-API-Key")):
    """토큰 사용량 조회"""
    verify_api_key(x_api_key)
    return token_manager.get_daily_usage(x_api_key)
 
@app.get("/v1/tokens/cost")
async def get_cost_summary(x_api_key: str = Header(..., alias="X-API-Key")):
    """비용 요약 조회"""
    verify_api_key(x_api_key)
    return token_manager.get_cost_summary(x_api_key)
 
 
# ============================================================
# 캐시 관리 엔드포인트
# ============================================================
@app.get("/v1/cache/stats")
async def get_cache_stats(x_api_key: str = Header(..., alias="X-API-Key")):
    """캐시 통계 조회"""
    verify_api_key(x_api_key)
    return cache_manager.get_stats()
 
@app.post("/v1/cache/invalidate")
async def invalidate_cache(
    service: str = None,
    x_api_key: str = Header(..., alias="X-API-Key"),
):
    """캐시 무효화"""
    if config.api_keys.get(x_api_key) != "관리자":
        raise HTTPException(status_code=403, detail="관리자만 캐시를 무효화할 수 있습니다.")
    cache_manager.invalidate(service)
    return {"message": f"캐시 무효화 완료 (service={service or '전체'})"}
 
 
# ============================================================
# 모델 핫스왑 엔드포인트
# ============================================================
@app.get("/v1/models")
async def list_models(x_api_key: str = Header(..., alias="X-API-Key")):
    """등록된 모델 목록 조회"""
    verify_api_key(x_api_key)
    return {
        "active_model": config.active_model,
        "models": {
            k: {"name": v.name, "base_url": v.base_url}
            for k, v in config.models.items()
        },
    }
 
@app.post("/v1/models/register")
async def register_model(
    reg: ModelRegistration,
    x_api_key: str = Header(..., alias="X-API-Key"),
):
    """새 모델 등록"""
    if config.api_keys.get(x_api_key) != "관리자":
        raise HTTPException(status_code=403, detail="관리자만 모델을 등록할 수 있습니다.")
    config.models[reg.model_id] = ModelConfig(
        name=reg.name, base_url=reg.base_url, api_key=reg.api_key,
        max_tokens=reg.max_tokens, temperature=reg.temperature,
    )
    return {"message": f"모델 '{reg.model_id}' 등록 완료"}
 
@app.post("/v1/models/swap")
async def swap_model(
    swap: ModelSwapRequest,
    x_api_key: str = Header(..., alias="X-API-Key"),
):
    """활성 모델 교체 (무중단 핫스왑)"""
    if config.api_keys.get(x_api_key) != "관리자":
        raise HTTPException(status_code=403, detail="관리자만 모델을 교체할 수 있습니다.")
    if swap.model_id not in config.models:
        raise HTTPException(status_code=404, detail=f"모델 '{swap.model_id}'이 등록되지 않았습니다.")
    old_model = config.active_model
    config.active_model = swap.model_id
    cache_manager.invalidate()
    return {"message": "모델 핫스왑 완료", "previous_model": old_model, "current_model": swap.model_id}
 
 
# ============================================================
# LoRA 어댑터 관리 (시뮬레이션)
# ============================================================
@app.get("/v1/lora/adapters")
async def list_lora_adapters(x_api_key: str = Header(..., alias="X-API-Key")):
    """로드된 LoRA 어댑터 목록"""
    verify_api_key(x_api_key)
    return {
        "loaded_adapters": loaded_adapters,
        "available_services": list(SERVICES.keys()),
        "note": "연습 환경에서는 시뮬레이션입니다. 프로덕션에서 vLLM --enable-lora 사용.",
    }
 
@app.post("/v1/lora/load")
async def load_lora_adapter(
    info: LoRAAdapterInfo,
    x_api_key: str = Header(..., alias="X-API-Key"),
):
    """LoRA 어댑터 로드 (시뮬레이션)"""
    verify_api_key(x_api_key)
    loaded_adapters[info.adapter_id] = {
        "service": info.service, "rank": info.rank,
        "alpha": info.alpha, "path": info.path,
        "loaded_at": datetime.now().isoformat(),
    }
    return {"message": f"LoRA 어댑터 '{info.adapter_id}' 로드 완료 (시뮬레이션)"}
 
 
# ============================================================
# 서킷 브레이커 엔드포인트
# ============================================================
@app.get("/v1/circuit/status")
async def get_circuit_status(x_api_key: str = Header(..., alias="X-API-Key")):
    """서킷 브레이커 상태 조회"""
    verify_api_key(x_api_key)
    return circuit.get_status()
 
@app.post("/v1/circuit/reset")
async def reset_circuit(x_api_key: str = Header(..., alias="X-API-Key")):
    """서킷 브레이커 수동 리셋 (관리자 전용)"""
    if config.api_keys.get(x_api_key) != "관리자":
        raise HTTPException(status_code=403, detail="관리자만 서킷 브레이커를 리셋할 수 있습니다.")
    circuit._transition_to(CircuitState.CLOSED)
    return {"message": "서킷 브레이커 리셋 완료", "state": circuit.state.value}
 
 
# ============================================================
# 동시접속 큐 상태
# ============================================================
@app.get("/v1/queue/status")
async def get_queue_status(x_api_key: str = Header(..., alias="X-API-Key")):
    """요청 큐 상태 조회"""
    verify_api_key(x_api_key)
    return queue_status
 
 
# ============================================================
# 헬스체크 엔드포인트
# ============================================================
@app.get("/health")
async def health_check():
    """기본 헬스체크 — 로드밸런서/Kubernetes liveness probe용"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "uptime_seconds": round(time.time() - START_TIME, 1),
    }
 
@app.get("/ready")
async def readiness_check():
    """레디니스 체크 — Kubernetes readiness probe용"""
    llm_status = await check_llm_backend()
    return {
        "ready": llm_status["status"] == "healthy",
        "timestamp": datetime.now().isoformat(),
        "llm_backend": llm_status,
        "active_model": config.active_model,
        "circuit_breaker": circuit.state.value,
    }
 
@app.get("/metrics")
async def get_metrics(x_api_key: str = Header(None, alias="X-API-Key")):
    """메트릭스 엔드포인트 — 모니터링 대시보드용"""
    system = await check_system_resources()
    uptime = round(time.time() - START_TIME, 1)
    rps = metrics["total_requests"] / max(uptime, 1)
    return {
        "uptime_seconds": uptime,
        "requests_per_second": round(rps, 3),
        "requests": {
            "total": metrics["total_requests"],
            "successful": metrics["successful_requests"],
            "failed": metrics["failed_requests"],
        },
        "cache": cache_manager.get_stats(),
        "tokens": {"total_used": metrics["total_tokens_used"]},
        "queue": queue_status,
        "circuit_breaker": circuit.state.value,
        "model": {"active": config.active_model, "name": config.models[config.active_model].name},
        "system": system,
    }
```
 
**✅ 저장 후 문법 확인**:
 
```bash
python -c "from gateway import app; print('✅ gateway.py 로드 성공! 엔드포인트:', len(app.routes), '개')"
```
 
이 명령이 성공하면 서버 실행 준비 완료입니다.
 
---
 
## 10. Step 9: 서버 실행 및 테스트
 
### 10-1. 서버 실행
 
**터미널 1**: Gateway 서버 시작
 
```bash
cd ~/projects/vllm-serving-practice
source venv/bin/activate
uvicorn gateway:app --host 0.0.0.0 --port 8080 --reload
```
 
✅ **기대 출력**:
```
INFO:     Uvicorn running on http://0.0.0.0:8080 (Press CTRL+C to quit)
INFO:     Started reloader process
```
 
> ❌ **ImportError**: 누락된 파일이 있습니다. Step 2~8에서 만든 파일이 모두 같은 폴더에 있는지 확인하세요.
> ❌ **Address already in use**: 이미 8080 포트를 사용 중입니다. `netstat -ano | findstr :8080`으로 확인 후 종료하거나, `--port 8081`로 변경하세요.
 
### 10-2. 빠른 확인 (터미널 2)
 
**터미널 2**를 새로 열어서 아래 명령을 실행합니다:
 
```bash
# 헬스체크
curl http://localhost:8080/health
 
# 레디니스 (Ollama 연결 상태 포함)
curl http://localhost:8080/ready
 
# Swagger UI (브라우저에서 열기)
# http://localhost:8080/docs
```
 
> 💡 **Swagger UI**: 브라우저에서 `http://localhost:8080/docs`를 열면 모든 API를 웹에서 테스트할 수 있습니다!
 
### 10-3. 종합 테스트 클라이언트 (`test_client.py`)
 
아래 코드를 **`test_client.py`** 파일로 저장하세요.
 
```python
"""test_client.py - API Gateway 종합 테스트"""
import asyncio
import httpx
 
BASE_URL = "http://localhost:8080"
API_KEY = "test-key-001"
ADMIN_KEY = "admin-key"
HEADERS = {"X-API-Key": API_KEY, "Content-Type": "application/json"}
ADMIN_HEADERS = {"X-API-Key": ADMIN_KEY, "Content-Type": "application/json"}
 
 
async def test_health():
    """1. 헬스체크 테스트"""
    print("=" * 60)
    print("[테스트 1] 헬스체크")
    print("=" * 60)
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{BASE_URL}/health")
        print(f"  /health → {r.status_code}: {r.json()}")
        r = await client.get(f"{BASE_URL}/ready")
        print(f"  /ready  → {r.status_code}: ready={r.json().get('ready')}")
    print()
 
 
async def test_auth():
    """2. 인증 테스트"""
    print("=" * 60)
    print("[테스트 2] API 인증")
    print("=" * 60)
    async with httpx.AsyncClient() as client:
        r = await client.post(
            f"{BASE_URL}/v1/chat", headers=HEADERS,
            json={"service": "tutor", "messages": [{"role": "user", "content": "안녕하세요"}]},
        )
        print(f"  유효한 키 → {r.status_code}")
 
        r = await client.post(
            f"{BASE_URL}/v1/chat",
            headers={"X-API-Key": "invalid-key", "Content-Type": "application/json"},
            json={"service": "tutor", "messages": [{"role": "user", "content": "안녕하세요"}]},
        )
        print(f"  무효한 키 → {r.status_code}: {r.json().get('detail')}")
    print()
 
 
async def test_services():
    """3. 서비스별 라우팅 테스트"""
    print("=" * 60)
    print("[테스트 3] 서비스별 라우팅")
    print("=" * 60)
 
    test_cases = [
        {"service": "scoring", "subject": "국어",
         "messages": [{"role": "user", "content": "텍스트: '주어는 문장에서 동작을 하는 주체입니다.' 기준: 정의를 정확히 서술하면 4점."}]},
        {"service": "generation", "subject": "수리",
         "messages": [{"role": "user", "content": "분수 덧셈 서술형 텍스트 1개를 생성하세요."}]},
        {"service": "tutor", "subject": "과학",
         "messages": [{"role": "user", "content": "광합성이 뭐예요?"}]},
    ]
 
    async with httpx.AsyncClient(timeout=60.0) as client:
        for tc in test_cases:
            r = await client.post(f"{BASE_URL}/v1/chat", headers=HEADERS, json=tc)
            if r.status_code == 200:
                data = r.json()
                print(f"  [{tc['service']}:{tc.get('subject','')}] "
                      f"tokens={data['tokens_used']}, latency={data['latency_ms']}ms")
                print(f"    응답: {data['content'][:80]}...")
            else:
                print(f"  [{tc['service']}] 실패: {r.status_code}")
    print()
 
 
async def test_cache():
    """4. 캐싱 테스트"""
    print("=" * 60)
    print("[테스트 4] 프롬프트 캐싱")
    print("=" * 60)
 
    body = {
        "service": "scoring", "subject": "국어",
        "messages": [{"role": "user", "content": "학생 답안: '하늘은 파랗다'"}],
        "use_cache": True,
    }
 
    async with httpx.AsyncClient(timeout=60.0) as client:
        r1 = await client.post(f"{BASE_URL}/v1/chat", headers=HEADERS, json=body)
        d1 = r1.json()
        print(f"  1차 요청: cached={d1['cached']}, latency={d1['latency_ms']}ms")
 
        r2 = await client.post(f"{BASE_URL}/v1/chat", headers=HEADERS, json=body)
        d2 = r2.json()
        print(f"  2차 요청: cached={d2['cached']}, latency={d2['latency_ms']}ms")
 
        speedup = d1["latency_ms"] / max(d2["latency_ms"], 0.01)
        print(f"  캐시 속도 향상: {speedup:.1f}배")
 
        r = await client.get(f"{BASE_URL}/v1/cache/stats", headers=HEADERS)
        print(f"  캐시 통계: {r.json()}")
    print()
 
 
async def test_batch():
    """5. 다중 도메인 동시 분류 테스트"""
    print("=" * 60)
    print("[테스트 5] 다중 도메인 동시 분류 (배치)")
    print("=" * 60)

    subjects = ["텍스트", "번역", "수리", "분석", "과학"]
    batch_body = {
        "requests": [
            {"service": "scoring", "subject": subj, "use_cache": False,
             "messages": [{"role": "user", "content": f"{subj} 시험 답안: 예시 답안입니다."}]}
            for subj in subjects
        ]
    }
 
    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(f"{BASE_URL}/v1/chat/batch", headers=HEADERS, json=batch_body)
        data = r.json()
        print(f"  총 소요시간: {data['total_latency_ms']}ms")
        print(f"  성공: {data['successful']}, 실패: {data['failed']}")
    print()
 
 
async def test_model_swap():
    """6. 모델 핫스왑 테스트"""
    print("=" * 60)
    print("[테스트 6] 모델 핫스왑")
    print("=" * 60)
 
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.get(f"{BASE_URL}/v1/models", headers=ADMIN_HEADERS)
        print(f"  현재 모델: {r.json()['active_model']}")
 
        r = await client.post(f"{BASE_URL}/v1/models/swap", headers=ADMIN_HEADERS, json={"model_id": "backup"})
        print(f"  핫스왑: {r.json()['message']}")
 
        r = await client.post(f"{BASE_URL}/v1/models/swap", headers=ADMIN_HEADERS, json={"model_id": "default"})
        print(f"  복구: {r.json()['message']}")
    print()
 
 
async def test_token_usage():
    """7. 토큰 사용량 테스트"""
    print("=" * 60)
    print("[테스트 7] 토큰 사용량")
    print("=" * 60)
 
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{BASE_URL}/v1/tokens/usage", headers=HEADERS)
        print(f"  사용량: {r.json()}")
        r = await client.get(f"{BASE_URL}/v1/tokens/cost", headers=HEADERS)
        print(f"  비용: {r.json()}")
    print()
 
 
async def test_metrics():
    """8. 메트릭스 테스트"""
    print("=" * 60)
    print("[테스트 8] 메트릭스")
    print("=" * 60)
 
    async with httpx.AsyncClient() as client:
        r = await client.get(f"{BASE_URL}/metrics", headers=HEADERS)
        data = r.json()
        print(f"  업타임: {data['uptime_seconds']}초")
        print(f"  RPS: {data['requests_per_second']}")
        print(f"  요청: {data['requests']}")
        print(f"  캐시: {data['cache']}")
        print(f"  총 토큰: {data['tokens']['total_used']}")
    print()
 
 
async def main():
    """전체 테스트 실행"""
    print("\n" + "=" * 60)
    print("  AI LLM Gateway 종합 테스트")
    print("=" * 60 + "\n")
 
    await test_health()
    await test_auth()
    await test_services()
    await test_cache()
    await test_batch()
    await test_model_swap()
    await test_token_usage()
    await test_metrics()
 
    print("=" * 60)
    print("  전체 테스트 완료!")
    print("=" * 60)
 
 
if __name__ == "__main__":
    asyncio.run(main())
```
 
### 10-4. 테스트 실행
 
```bash
# 터미널 2에서 (서버가 이미 실행 중인 상태)
cd ~/projects/vllm-serving-practice
source venv/bin/activate
python test_client.py
```
 
**✅ 기대 출력**:
 
```
============================================================
  AI LLM Gateway 종합 테스트
============================================================
 
============================================================
[테스트 1] 헬스체크
============================================================
  /health → 200: {'status': 'healthy', ...}
  /ready  → 200: ready=True
 
============================================================
[테스트 2] API 인증
============================================================
  유효한 키 → 200
  무효한 키 → 401: 유효하지 않은 API 키입니다.
 
============================================================
[테스트 3] 서비스별 라우팅
============================================================
  [scoring:국어] tokens=85, latency=1523.45ms
    응답: {"score": 3, "reasoning": "주어의 정의를 대체로 정확히 서술하였으나..."}...
  ...
 
============================================================
[테스트 4] 프롬프트 캐싱
============================================================
  1차 요청: cached=False, latency=1456.78ms
  2차 요청: cached=True, latency=2.34ms
  캐시 속도 향상: 622.6배
 
============================================================
  전체 테스트 완료!
============================================================
```
 
---
 
## 11. 프로덕션 확장 비교표

### 연습 환경 vs 프로덕션 비교

| 항목 | 연습 (이 가이드) | 프로덕션 (GPU + vLLM) |
|------|----------------|---------------------|
| **LLM 엔진** | vLLM (로컬) | vLLM (클러스터) |
| **모델** | Llama 3.2-3B-Instruct | Llama 3.1-8B-Instruct |
| **GPU** | 선택 (CPU 추론 가능) | NVIDIA GPU |
| **Tensor Parallel** | N/A | TP=1 |
| **LoRA** | 시뮬레이션 | vLLM `--enable-lora` |
| **API Gateway** | FastAPI 단일 프로세스 | FastAPI + Kubernetes Ingress |
| **레이트 리밋** | 메모리 딕셔너리 | Redis + 분산 카운터 |
| **캐시** | cachetools TTLCache | Redis Cluster |
| **토큰 관리** | 메모리 기반 | PostgreSQL + Redis |
| **동시접속** | asyncio 세마포어 | K8s(K8s, Kubernetes 약어) HPA + 다중 Pod |
| **서킷 브레이커** | Python 인메모리 | Istio/Envoy 서비스 메시 |
| **헬스체크** | FastAPI 엔드포인트 | K8s liveness/readiness probe |
| **모니터링** | /metrics JSON | Prometheus + Grafana |
| **모델 핫스왑** | config 변수 교체 | K8s Rolling Update / Blue-Green |
| **서비스 분리** | 엔드포인트 분리 (모놀리식) | K8s 마이크로서비스 (Pod 분리) |
| **성능** | 연습용 (낮음) | 프로덕션 수준 |
| **LoRA 어댑터** | 경로 시뮬레이션 | 실제 어댑터 파일 로드 |
| **배포** | 로컬 uvicorn | Helm Chart + ArgoCD |
| **로그** | stdout | EFK Stack (Elasticsearch + Fluentd + Kibana) |
 
### 프로덕션 전환 시 주요 변경점

```
연습 → 프로덕션 전환 체크리스트:

1. [LLM 엔진] 로컬 vLLM → 클러스터 vLLM
   - base_url: localhost:8000 → vllm-service:8000
   - LoRA 시뮬레이션 → 실제 어댑터 로드
 
2. [인프라] 단일 프로세스 → K8s 마이크로서비스
   - Docker 컨테이너화
   - Helm Chart 작성
   - HPA (Horizontal Pod Autoscaler) 설정
 
3. [상태 관리] 메모리 → 분산 저장소
   - 레이트 리밋: dict → Redis
   - 캐시: TTLCache → Redis Cluster
   - 토큰 사용량: dict → PostgreSQL
 
4. [서비스 메시] 직접 구현 → Istio
   - 서킷 브레이커: Python → Envoy
   - 로드 밸런싱: 단일 → 다중 Pod
   - mTLS: 미적용 → Istio auto mTLS
 
5. [모니터링] JSON 메트릭스 → Prometheus + Grafana
   - /metrics → Prometheus Exporter
   - 알림: 미구현 → AlertManager
```
 
### vLLM LoRA 어댑터 스왑 (프로덕션 예시)

> **참고**: 아래 명령어는 GPU가 있는 **Linux/서버 환경 전용**입니다.

```bash
# vLLM 서버 시작 (LoRA 활성화)
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --enable-lora \
    --lora-modules \
        scoring-adapter=./lora/scoring-adapter \
        generation-adapter=./lora/generation-adapter \
        tutor-adapter=./lora/tutor-adapter \
    --max-lora-rank 16
 
# API 호출 시 LoRA 어댑터 지정
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "scoring-adapter",
    "messages": [{"role": "user", "content": "채점 요청..."}]
  }'
```
 
---
 
## 12. 트러블슈팅
 
| 문제 | 원인 | 해결 방법 |
|------|------|----------|
| `ModuleNotFoundError: No module named 'fastapi'` | 패키지 미설치 또는 가상환경 미활성화 | `source venv/bin/activate` 후 `pip install fastapi uvicorn httpx tiktoken cachetools pydantic` |
| `ImportError: cannot import name ...` | Step 2~7의 파일이 누락되었거나 같은 폴더에 없음 | `dir *.py`로 8개 파일(config, services, token_manager, cache_manager, circuit_breaker, health, gateway, test_client) 확인 |
| Gateway 서버 실행 시 `Address already in use` | 포트 8080이 이미 사용 중 | `netstat -ano \| findstr :8080` 으로 확인 후 프로세스 종료, 또는 `--port 8081`로 변경 |
| `Connection refused` (LLM 호출) | LLM 서버가 실행되지 않음 | 새 터미널에서 `vllm serve` 실행 |
| API 키 인증 실패 (`401 Unauthorized`) | 잘못된 API 키 | 요청 헤더에 `X-API-Key: test-key-001` 포함 확인 |
| 레이트 리밋 걸림 (`429 Too Many Requests`) | 분당 30회 초과 | 1분 대기 후 재시도. 또는 `config.py`에서 `rate_limit_per_minute` 값 증가 |
| 캐시 히트가 안 됨 | 요청 내용이 정확히 동일하지 않음 | 동일한 service, subject, messages를 사용하여 테스트 |
| 서킷 브레이커가 OPEN 상태에서 안 돌아옴 | recovery_timeout 미경과 | 기본 30초 대기 후 자동 HALF_OPEN 전환. 또는 `/v1/circuit/reset` 호출 |
| 배치 요청 시 일부만 성공 | 세마포어 제한 또는 Ollama 타임아웃 | gateway.py의 `MAX_CONCURRENT_LLM_CALLS` 값 증가 또는 httpx timeout 확장 |
| `httpx.ConnectError` | LLM URL 설정 오류 | `config.py`의 `base_url`이 `http://localhost:8000/v1`인지 확인 |
 
---
 
## 13. 연습 체크리스트
 
### 요구사항 달성 체크리스트

| # | 체크 | 항목 | 관련 섹션 |
|---|------|------|----------|
| 1 | ☐ | vLLM 설치 및 모델 다운로드 | 2장 |
| 2 | ☐ | config.py 작성 + import 확인 | 3장 |
| 3 | ☐ | services.py 작성 + 6개 서비스 확인 | 4장 |
| 4 | ☐ | token_manager.py 작성 | 5장 |
| 5 | ☐ | cache_manager.py 작성 | 6장 |
| 6 | ☐ | circuit_breaker.py 작성 | 7장 |
| 7 | ☐ | health.py 작성 | 8장 |
| 8 | ☐ | gateway.py 작성 + 로드 확인 | 9장 |
| 9 | ☐ | 서버 실행 (`uvicorn gateway:app --port 8080`) | 10장 |
| 10 | ☐ | /health 엔드포인트 응답 확인 | 10장 |
| 11 | ☐ | /ready — LLM 백엔드 상태 포함 확인 | 10장 |
| 12 | ☐ | API 키 인증 동작 확인 (유효/무효) | 10장 |
| 13 | ☐ | 레이트 리밋 동작 확인 (분당 30회 초과 시 429) | 10장 |
| 14 | ☐ | 6개 서비스 엔드포인트 동작 (분류/생성/대화/추천/검색/피드백) | 10장 |
| 15 | ☐ | 도메인별 프롬프트 라우팅 확인 | 10장 |
| 16 | ☐ | 프롬프트 캐싱 — 동일 요청 시 캐시 히트 확인 | 10장 |
| 17 | ☐ | 모델 핫스왑 — 모델 등록/교체 확인 | 10장 |
| 18 | ☐ | 다중 도메인 동시 분류 배치 요청 확인 | 10장 |
| 19 | ☐ | 서킷 브레이커 상태 확인 | 10장 |
| 20 | ☐ | /metrics — 전체 통계 확인 | 10장 |
| 21 | ☐ | 전체 테스트 클라이언트 통과 | 10장 |
| 22 | ☐ | 프로덕션 확장 비교표 검토 | 11장 |
 
### API 엔드포인트 정리
 
| 메서드 | 경로 | 설명 | 인증 |
|--------|------|------|------|
| GET | `/health` | 기본 헬스체크 | 불필요 |
| GET | `/ready` | 레디니스 체크 | 불필요 |
| GET | `/metrics` | 메트릭스 조회 | 선택 |
| POST | `/v1/chat` | 단일 채팅 요청 | 필수 |
| POST | `/v1/chat/batch` | 배치 채팅 요청 | 필수 |
| GET | `/v1/tokens/usage` | 토큰 사용량 조회 | 필수 |
| GET | `/v1/tokens/cost` | 비용 요약 조회 | 필수 |
| GET | `/v1/cache/stats` | 캐시 통계 | 필수 |
| POST | `/v1/cache/invalidate` | 캐시 무효화 | 관리자 |
| GET | `/v1/models` | 모델 목록 조회 | 필수 |
| POST | `/v1/models/register` | 모델 등록 | 관리자 |
| POST | `/v1/models/swap` | 모델 핫스왑 | 관리자 |
| GET | `/v1/lora/adapters` | LoRA 어댑터 목록 | 필수 |
| POST | `/v1/lora/load` | LoRA 어댑터 로드 | 필수 |
| GET | `/v1/circuit/status` | 서킷 브레이커 상태 | 필수 |
| POST | `/v1/circuit/reset` | 서킷 브레이커 리셋 | 관리자 |
| GET | `/v1/queue/status` | 큐 상태 조회 | 필수 |
 
---
 
## 부록: 주요 개념 정리
 
### vLLM vs Transformers

| 비교 | vLLM | Transformers |
|------|------|--------|
| 목적 | 프로덕션 LLM 서빙 | 로컬 LLM 실험/개발 |
| PagedAttention | ✅ | ✗ |
| Continuous Batching | ✅ | ✗ |
| TP (Tensor Parallel) | ✅ | ✗ (단, accelerate 지원) |
| LoRA 동적 로드 | ✅ | PEFT 라이브러리 |
| 양자화 | AWQ(에이더블유큐, Activation-aware Weight Quantization), GPTQ(지피티큐), FP8 | BitsAndBytes, GPTQ |
| GPU 필수 | ✅ | ✗ (CPU 가능) |
| OpenAI API 호환 | ✅ | ✗ (별도 래퍼 필요) |
 
---
 
> **핵심 학습 포인트**: vLLM 기반 LLM 서빙, OpenAI 호환 API, 서비스별 라우팅, 모델 핫스왑
> - Kubernetes 기반 LLM 서비스 분리 → 서비스별 엔드포인트 분리로 연습
> - API 호출량 관리, 캐시 및 프롬프트 최적화 → 레이트 리밋 + 토큰 관리 + 캐싱 구현
> - LLM 모델 쉽게 변경 가능한 환경 → 모델 레지스트리 + 핫스왑 구현
> - LLM 기반 서비스 6개: 분류 / 생성 / AI대화 / 콘텐츠추천 / 통합검색 / 피드백