# AI/LLM 프로젝트 구조 가이드

> 이 가이드는 LLM 기반 AI 서비스를 처음 구축할 때 프로젝트 전체상을 조망하는 자료입니다.
> 인프라 구축부터 RAG, 파인튜닝, 서비스 배포까지의 구조와 단계별 구현 방법을 설명합니다.

---

## 목차

1. [프로젝트 개요](#프로젝트-개요)
2. [AI 서비스 유형별 요구사항](#ai-서비스-유형별-요구사항)
3. [LLM 모델 선정 및 적합성 분석](#llm-모델-선정-및-적합성-분석)
4. [단계별 구현 가이드](#단계별-구현-가이드)
5. [프로젝트 로드맵 예시](#프로젝트-로드맵-예시)
6. [참고 자료](#참고-자료)

---

## 프로젝트 개요

### LLM 기반 AI 서비스란?

LLM(Large Language Model)을 활용하여 다양한 AI 서비스를 구축하는 프로젝트입니다. 대표적인 서비스 유형은 다음과 같습니다.

| 서비스 유형 | 설명 | 핵심 기술 |
|------------|------|----------|
| **텍스트 평가/분류** | 사용자 입력 텍스트를 기준에 따라 자동 분류·평가 | LLM + 평가 기준/라벨 체계 |
| **콘텐츠 자동 생성** | 조건에 맞는 텍스트·콘텐츠를 자동으로 생성 | LLM + CoT + 검증 프레임워크 |
| **AI 챗봇 / 대화 시스템** | 도메인 특화 질의응답 및 대화 서비스 | LLM + 의도 분류 + 맥락 관리 |
| **추천 시스템** | 사용자 이력 기반 맞춤형 콘텐츠 추천 | LLM + RAG + 개인화 |

### 프로젝트 구성 요소

```
AI/LLM 프로젝트 구성:
├── 인프라 계층
│   ├── GPU 서버 (추론 + 학습)
│   ├── vLLM 추론 서버
│   └── API Gateway
├── 데이터 계층
│   ├── 도메인 데이터셋 구축
│   ├── 라벨링 및 품질 검증
│   └── 벡터 DB (FAISS / Weaviate)
├── 모델 계층
│   ├── 베이스 LLM (Llama 3.1-8B-Instruct 등)
│   ├── LoRA 파인튜닝 어댑터
│   └── 임베딩 모델 (KoSimCSE / BGE)
├── 서비스 계층
│   ├── RAG 파이프라인
│   ├── 텍스트 평가/분류 엔진
│   ├── 콘텐츠 생성 엔진
│   └── AI 챗봇 엔진
└── 운영 계층
    ├── MLOps / LLMOps
    ├── 모니터링 대시보드
    └── 보안 / 윤리
```

---

## AI 서비스 유형별 요구사항

### 텍스트 평가/분류 시스템

**주요 요구사항**
- 평가 기준(라벨 체계) 기반 분류/평가 알고리즘 개발
- 평가 피드백 생성 알고리즘 튜닝
- 평가 결과에 따른 자동 피드백 제공
- 표준 라벨 체계(평가 기준) 개발 및 적용
- MLOps 기반 파이프라인 구축
- 평가 품질관리 체계 (1차 평가 검토, 재평가, 로그/이력 관리)

### 콘텐츠 자동 생성 시스템

**주요 요구사항**
- 프롬프트 최적화 (도메인/카테고리별 템플릿, 유형별 구조 정형화)
- 난이도, 생성 의도, 핵심 개념 등 생성 기준 관리
- LLM 기반 콘텐츠 자동 생성 알고리즘
- 자동생성 콘텐츠 검증 프레임워크 (문법, 정확성, 일관성 검증)
- 학습 데이터 정비 및 Fine-tuning
- 이미지 + CoT 기술 고도화

### AI 챗봇 / 대화 시스템

**주요 요구사항**
- 도메인별 질의응답 프롬프트 설계
- 의도 분류(Classification) 및 맥락(Context) 유지
- 사용자 프로파일 기반 개인화
- 단계별 응답 알고리즘 (힌트 → 예시 → 요약 → 정답)
- 응답 품질 평가 지표 설계

### 추천 시스템

**주요 요구사항**
- 사용자 이력 기반 콘텐츠 매핑
- 추천 우선순위 산정 (효과, 난이도, 반복 노출)
- 개인화 점수 산정 (이력, 선호 콘텐츠)
- RAG 검색 연계, 추천 인터페이스, 효과성 지표 수집

### LLM 모델 도입 공통 요구사항

- 설치형 LLM 구축 (데이터 외부유출 방지)
- RAG 아키텍처 상세 설계 (벡터 DB + 관계형 DB)
- LLM 사용량 및 처리 성능 모니터링
- LLMOps 기능 구축 (데이터 수집/처리, 전처리, 모델 훈련)
- 도메인 특화 데이터셋 구축 및 정제
- LoRA, PEFT 등 파라미터 효율 기반 경량화
- Quantization 적용 (추론 속도 향상, 메모리 최적화)
- Fine-Tuning 및 학습 환경 구성 (MLOps 기반, GPU 서버)
- Kubernetes(쿠버네티스) 컨테이너 기반 서비스 분리
- API(에이피아이, Application Programming Interface) Gateway 토큰 기반 인증, 요청 제한, 로깅

### RAG 기반 통합 검색 시스템

- 콘텐츠 분석 및 메타데이터 표준화
- 임베딩 기반 벡터화 처리 (KoSimCSE, BGE-Ko)
- 벡터 검색 엔진 (FAISS, Weaviate)
- 하이브리드 검색 (메타데이터 + 벡터 유사도)
- RESTful API 개발
- LLM 연계 RAG 설계
- 사용자 인터페이스 (자연어 검색, 필터링, 태그, 요약)
- RBAC 기반 보안 및 접근통제

### AI 보안 및 윤리

- 프롬프트 주입, 탈옥, 데이터 유출 시도 방어
- 비인가 요청 탐지 및 차단, 유해 콘텐츠 필터링
- 보안 모니터링 및 로그 기록 체계
- AI 생성 결과물 출처·생성 여부 고지
- 개인정보 익명화·암호화 처리
- 인간 검증 및 개입 가능 구조 설계

---

## LLM 모델 선정 및 적합성 분석

### 모델 선정 기준

| 기준 | 설명 |
|------|------|
| 한국어 성능 | 한국어 이해·생성 품질 |
| 라이선스 | 상업적 사용 가능 여부 |
| 모델 크기 | GPU 메모리 요구량 |
| 파인튜닝 용이성 | LoRA/PEFT 지원 여부 |
| 커뮤니티/생태계 | 도구, 문서, 사례 풍부 여부 |

### 오픈소스 LLM 모델 비교 예시

| 모델 | 파라미터 | GPU(지피유, Graphics Processing Unit) 메모리 | 특징 |
|------|---------|-----------|------|
| **Llama 3.1-8B-Instruct** | **80억** | **~16GB (bf16)** | 범용 다국어 지원, 활발한 생태계 |
| Llama 3.2-3B-Instruct | 30억 | ~6GB | 경량 모델, 로컬 개발/테스트용 |
| Qwen 2.5-7B-Instruct | 72억 | ~14GB | 다국어, 한국어 성능 우수 |
| Mistral-7B-Instruct | 73억 | ~14GB | 효율적 추론, 영어 중심 |

### 요구사항 대비 적합성 (Llama 3.1-8B-Instruct 예시)

| 요구사항 | 지원 | 비고 |
|---------|------|------|
| 설치형 LLM | **O** | 온프레미스/프라이빗 클라우드 배포 가능 |
| 데이터 외부유출 방지 | **O** | 설치형으로 데이터가 외부로 나가지 않음 |
| 오픈소스 기반 | **O** | Meta 공개, 상업적 사용 가능 |
| LoRA, PEFT, Quantization | **O** | 표준 Transformer(트랜스포머) 기반 적용 가능 |
| Fine-Tuning | **O** | 도메인 특화 Fine-Tuning 가능 |
| RAG 아키텍처 연계 | **O** | API 기반 RAG 구성 가능 |
| Kubernetes 컨테이너 | **O** | 컨테이너화 배포 지원 |

---

## 단계별 구현 가이드

### 1단계: 인프라 환경 구축 및 모델 설치

#### 1-1. GPU 서버 인프라 준비

| 용도 | 권장 사양 | 비고 |
|------|----------|------|
| LLM 추론 서버 | **NVIDIA RTX 4090 24GB** 이상 | Llama 3.1-8B-Instruct 서빙 |
| Fine-Tuning 서버 | **NVIDIA RTX 3090/4090 24GB** | LoRA 학습 (bf16) |
| 임베딩/벡터 서버 | NVIDIA RTX 3090 24GB | 임베딩 모델 + FAISS |
| 프로덕션 서버 | NVIDIA A100 40GB 이상 | 대규모 운영용 |

> GPU 필요 (RTX 3090/4090 권장)

```bash
# 클라우드 환경 기본 구성 (Kubernetes 기반)
# - GPU Node Pool 생성
# - 네임스페이스 분리: llm-inference, llm-training, rag-service, monitoring
```

#### 1-2. 기본 소프트웨어 환경 구성

```bash
# Python 환경
conda create -n llm-project python=3.11
conda activate llm-project

# CUDA 및 핵심 라이브러리
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers>=4.43.0
pip install vllm>=0.7.3
pip install accelerate bitsandbytes
pip install peft  # LoRA/PEFT용
pip install datasets sentencepiece
```

#### 1-3. LLM 모델 다운로드

```bash
# HuggingFace CLI 설치 및 로그인
pip install huggingface_hub
huggingface-cli login

# Llama 3.1-8B-Instruct 다운로드
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct \
  --local-dir ~/models/Llama-3.1-8B-Instruct
```

#### 1-4. vLLM(브이엘엘엠) 기반 추론 서버 구동

```bash
# Llama 3.1-8B-Instruct vLLM 서빙
vllm serve ~/models/Llama-3.1-8B-Instruct \
  --served-model-name meta-llama/Llama-3.1-8B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9
```

#### 1-5. Kubernetes 배포 예시

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-inference
  namespace: llm-inference
spec:
  replicas: 1
  template:
    spec:
      containers:
      - name: vllm-server
        image: vllm/vllm-openai:latest
        args:
        - "--model=meta-llama/Llama-3.1-8B-Instruct"
        - "--tensor-parallel-size=1"
        - "--port=8000"
        resources:
          limits:
            nvidia.com/gpu: 1
```

#### 1-6. API Gateway 구성

- 토큰 기반 인증
- 요청 제한 (Rate Limiting)
- 로깅 및 모니터링

**완료 체크포인트:**
- [ ] GPU 서버 프로비저닝 완료
- [ ] LLM 모델 다운로드 완료
- [ ] vLLM 추론 서버 정상 동작 확인
- [ ] API 호출 테스트 (`curl`로 `/v1/chat/completions` 확인)
- [ ] API Gateway 구성 완료

---

### 2단계: 도메인 데이터셋 구축

#### 2-1. 데이터 수집 대상 정의

```
수집 대상:
├── 도메인 문서
│   ├── 카테고리별 텍스트 데이터
│   ├── 가이드/매뉴얼 문서
│   └── 전문가 작성 자료
├── 평가/분류 데이터
│   ├── 기존 분류 데이터
│   ├── 평가 기준(라벨 체계) 데이터
│   └── 전문가 평가 결과
├── 사용자 이력 데이터
│   ├── 사용자 입력 로그
│   ├── 서비스 이용 기록
│   └── 피드백 데이터
└── 외부 연계 데이터
    └── 공개 데이터셋
```

#### 2-2. 데이터 표준 포맷 (JSON)

```json
{
    "id": "ITEM-001",
    "category": "기술",
    "subcategory": "프로그래밍",
    "item_type": "분류",
    "difficulty": "중",
    "input_text": "...",
    "label": "...",
    "explanation": "...",
    "metadata": {
        "domain": "IT",
        "keywords": ["Python", "FastAPI"],
        "source": "internal"
    }
}
```

#### 2-3. 데이터 라벨링 및 품질 검증

- 카테고리별/유형별/난이도별 라벨링
- 입출력 쌍(pair) 데이터 구축
- 텍스트 평가 데이터: 입력 + 평가 기준 + 점수 + 피드백
- 데이터 품질 기준 정의 및 검증 파이프라인 구축

**완료 체크포인트:**
- [ ] 도메인 데이터 수집 완료
- [ ] JSON 표준 포맷으로 구조화 완료
- [ ] 카테고리별 최소 1,000건 이상 학습 데이터 확보
- [ ] 데이터 품질 검증 통과

---

### 3단계: RAG 시스템 구축

#### 3-1. 임베딩 모델 구축

```python
from sentence_transformers import SentenceTransformer

# 한국어 특화 임베딩 모델
embed_model = SentenceTransformer("BM-K/KoSimCSE-roberta-multitask")
# 또는
embed_model = SentenceTransformer("BAAI/bge-m3")

def vectorize_documents(documents):
    vectors = embed_model.encode(documents, normalize_embeddings=True)
    return vectors
```

#### 3-2. 벡터 DB 구축 (FAISS / Weaviate)

```python
import faiss
import numpy as np

dimension = 768
index = faiss.IndexFlatIP(dimension)

vectors = vectorize_documents(all_documents)
index.add(np.array(vectors).astype('float32'))

faiss.write_index(index, "~/data/vector_db/domain_index.faiss")
```

```bash
# Weaviate (대규모 운영용)
docker run -d \
  --name weaviate \
  -p 8080:8080 \
  -e PERSISTENCE_DATA_PATH='/var/lib/weaviate' \
  -v ~/data/weaviate:/var/lib/weaviate \
  semitechnologies/weaviate:latest
```

#### 3-3. RAG 파이프라인 구현

```python
class DomainRAG:
    def __init__(self, embed_model, vector_db, llm_client, documents):
        self.embed_model = embed_model
        self.vector_db = vector_db
        self.llm = llm_client
        self.documents = documents          # 전체 문서 리스트

    def get_documents(self, indices):
        """인덱스로 문서를 조회하여 반환"""
        return [self.documents[i] for i in indices.flatten() if i < len(self.documents)]

    def retrieve(self, query, top_k=5):
        query_vector = self.embed_model.encode([query])
        scores, indices = self.vector_db.search(query_vector, top_k)
        return self.get_documents(indices)

    def generate(self, query, context_docs):
        context = "\n".join([doc['content'] for doc in context_docs])
        prompt = f"""다음 참고 자료를 바탕으로 질문에 답변하세요.

[참고 자료]
{context}

[질문]
{query}

[답변]"""
        response = self.llm.chat(prompt)
        return response, context_docs
```

#### 3-4. 검색 API 개발 (RESTful)

```python
from fastapi import FastAPI
app = FastAPI()

@app.post("/api/v1/search")
async def search(query: str, filters: dict = None):
    results = rag_pipeline.retrieve(query, filters=filters)
    return {"results": results}

@app.post("/api/v1/ask")
async def ask(query: str):
    docs = rag_pipeline.retrieve(query)
    answer = rag_pipeline.generate(query, docs)
    return {"answer": answer, "sources": docs}
```

**완료 체크포인트:**
- [ ] 임베딩 모델 (KoSimCSE/BGE-Ko) 구동
- [ ] 벡터 DB (FAISS/Weaviate) 인덱싱 완료
- [ ] RAG 파이프라인 검증 (검색 정확도 테스트)
- [ ] RESTful API 엔드포인트 정상 동작
- [ ] 메타데이터 + 벡터 하이브리드 검색 동작 확인

---

### 4단계: Fine-Tuning 및 모델 경량화

#### 4-1. LoRA Fine-Tuning

```python
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct"
)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,              # Rank 8
    lora_alpha=16,     # Alpha 16
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 예상: trainable params: ~6.5M / total: ~8B (0.08%)
```

#### 4-2. 용도별 Fine-Tuning 데이터셋

| 용도 | 데이터 구성 |
|------|-----------|
| 텍스트 평가/분류용 | {사용자 입력 텍스트, 평가 기준, 분류 결과, 피드백} 쌍 |
| 콘텐츠 생성용 | {카테고리, 유형, 난이도} → {콘텐츠, 정답, 해설} |
| AI 챗봇용 | {사용자 질문, 맥락, 수준} → {단계별 응답} |
| 추천 시스템용 | {사용자 이력, 선호} → {추천 콘텐츠 목록} |

#### 4-3. 양자화 (Quantization) 적용

```python
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    quantization_config=quantization_config,
    device_map="auto"
)
# GPU 메모리: ~16GB → ~6GB로 절감
```

#### 4-4. MLOps / LLMOps 파이프라인 구축

| 파이프라인 | 내용 |
|-----------|------|
| 데이터 파이프라인 | 수집 → 전처리 → 검증 → 저장 |
| 학습 파이프라인 | 데이터로드 → LoRA 학습 → 평가 → 체크포인트 |
| 배포 파이프라인 | 모델 레지스트리 → 양자화 → vLLM 배포 → 헬스체크 |
| 모니터링 | 추론 시간, 실패율, 토큰 사용량, 비용 |
| 버전 관리 | 모델 버전, 데이터셋 버전, 프롬프트 버전 |

**완료 체크포인트:**
- [ ] LoRA Fine-Tuning 완료 (용도별 어댑터 생성)
- [ ] 양자화 모델 추론 속도/품질 벤치마크 통과
- [ ] MLOps 파이프라인 자동화 구축
- [ ] 모델 버전 관리 체계 수립

---

### 5단계: 텍스트 평가/분류 시스템 구축

#### 5-1. 평가 알고리즘 개발

```python
SCORING_PROMPT = """
당신은 텍스트 평가 전문가입니다. 다음 기준에 따라 사용자의 입력을 평가하세요.

[평가 대상]
{input_text}

[평가 기준 (라벨 체계)]
{rubric}

[사용자 입력 텍스트]
{user_input}

다음 형식으로 응답하세요:
- 분류: (카테고리)
- 평가 점수: (0~{max_score})
- 평가 근거: (기준 기반 상세 설명)
- 피드백: (사용자에게 제공할 피드백)
- 보완 필요 영역: (추가로 개선이 필요한 부분)
"""
```

#### 5-2. 평가 품질 관리 체계

```
품질 관리 프로세스:
1. AI 1차 평가 → 전문가 검토용 결과 제공
2. 전문가 수정/승인 → 재평가 기준 수립
3. AI-전문가 평가 일치도 분석 (F1, Accuracy, Cohen's Kappa)
4. 불일치 건 재학습 데이터로 활용
5. 평가 프로세스별 로그 및 이력 관리
```

**완료 체크포인트:**
- [ ] 평가 프롬프트 설계 및 검증 완료
- [ ] 카테고리별 평가 정확도 목표 달성
- [ ] 전문가 검토 UI 및 승인 프로세스 구현
- [ ] 평가 모니터링 대시보드 구현

---

### 6단계: 콘텐츠 자동 생성 시스템 구축

#### 6-1. 콘텐츠 생성 프롬프트 설계

```python
CONTENT_GENERATION_PROMPT = """
다음 조건에 맞는 콘텐츠를 생성하세요.

[생성 조건]
- 도메인: {domain}
- 카테고리: {category}
- 유형: {content_type}
- 난이도: {difficulty}
- 핵심 개념: {key_concepts}

[출력 형식]
1. 콘텐츠 본문
2. 핵심 요약
3. 관련 키워드
4. 해설
5. CoT 추론 과정 (단계별)
"""
```

#### 6-2. 생성 콘텐츠 검증 프레임워크

| 검증 항목 | 설명 |
|----------|------|
| 문법 오류 검사 | 맞춤법, 문장 구조 |
| 정확성 검증 | 생성된 내용이 사실과 일치하는지 |
| 난이도 적합성 | 목표 난이도와 실제 난이도 일치 여부 |
| 기준 부합 | 해당 기준을 실제로 충족하는지 |
| 이미지 정합성 | 이미지-텍스트 일치 여부 (이미지 포함 시) |

**완료 체크포인트:**
- [ ] 도메인별 콘텐츠 생성 프롬프트 설계 완료
- [ ] 자동 검증 프레임워크 구현
- [ ] 콘텐츠 자동 등록 연계 기능 구현

---

### 7단계: AI 챗봇 / 대화 시스템 개발

#### 7-1. 챗봇 엔진 아키텍처

```
AI 챗봇 구조:
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│  사용자 입력  │ →  │  의도 분류    │ →  │  맥락 관리    │
│  (질문)      │    │(Classification)│  │  (Context)    │
└─────────────┘    └──────────────┘    └──────────────┘
                                              │
                          ┌───────────────────┤
                          ▼                   ▼
                   ┌──────────────┐    ┌──────────────┐
                   │ 프로파일 조회 │    │  RAG 검색     │
                   │ (사용자 수준) │    │ (관련 자료)   │
                   └──────────────┘    └──────────────┘
                          │                   │
                          └────────┬──────────┘
                                   ▼
                          ┌──────────────────┐
                          │  LLM 응답 생성     │
                          │  (단계별 알고리즘)  │
                          │ 힌트→예시→요약→정답 │
                          └──────────────────┘
```

#### 7-2. 단계별 응답 알고리즘

| 단계 | 응답 방식 | 설명 |
|------|----------|------|
| Stage 1 | 힌트 제공 | 방향만 제시 |
| Stage 2 | 유사 예시 | 비슷한 사례 제시 |
| Stage 3 | 핵심 요약 | 개념 요약 설명 |
| Stage 4 | 정답 제공 | 정답 및 추론 과정 |

**완료 체크포인트:**
- [ ] 도메인별 프롬프트 설계 완료
- [ ] 의도 분류 모델 구현
- [ ] 대화 히스토리 기반 맥락 유지 기능
- [ ] 단계별 응답 알고리즘 구현 및 검증
- [ ] 응답 품질 평가 지표 정의

---

### 8단계: 추천 시스템 구축

#### 8-1. 추천 파이프라인

```
1. 사용자 이력 분석 (이용 패턴, 선호, 취약 영역)
       ↓
2. 콘텐츠 매핑 (카테고리 ↔ 콘텐츠 매핑 테이블)
       ↓
3. 우선순위 산정 (효과, 난이도, 반복 노출 여부)
       ↓
4. 개인화 점수 반영 (이력, 선호 콘텐츠)
       ↓
5. RAG 기반 유사 콘텐츠 검색
       ↓
6. Top-N 추천 결과 + 추천 사유 제공
```

**완료 체크포인트:**
- [ ] 콘텐츠 매핑 테이블 구성
- [ ] 추천 우선순위 산정 알고리즘 구현
- [ ] RAG 연계 유사 콘텐츠 검색 구현
- [ ] 추천 UI 및 효과성 지표 수집 기능

---

### 9단계: AI 보안/윤리

| 영역 | 구현 내용 |
|------|----------|
| 프롬프트 주입 방어 | 입력 필터링, 시스템 프롬프트 보호 |
| 탈옥 방지 | 가드레일 프롬프트, 출력 필터링 |
| 유해 콘텐츠 필터링 | 부적절 콘텐츠 차단 |
| 데이터 유출 방지 | 설치형 운영, PII 마스킹 |
| AI 생성물 고지 | AI 생성 여부 워터마크/태그 |
| 감사 로그 | 모든 AI 요청/응답 로그 기록 |
| 개인정보 보호 | 익명화, 암호화 처리 |
| 인간 개입 구조 | 전문가 검증 및 승인 프로세스 |

**완료 체크포인트:**
- [ ] 프롬프트 주입/탈옥 방어 테스트 통과
- [ ] 유해 콘텐츠 필터 적용
- [ ] PII 마스킹 파이프라인 구현
- [ ] 감사 로그 체계 구축

---

### 10단계: 모니터링 및 대시보드

#### 모니터링 항목

| 카테고리 | 지표 |
|---------|------|
| LLM 성능 | 응답 시간(평균/최대/최소), 실패율, 재시도 횟수 |
| 사용량 | 기간별/일별/시간별 요청수, 토큰 소비량 |
| 평가 | 평가 현황, AI-전문가 일치도, 오류 탐지 |
| 트래픽 | 접속자수, 활성 세션, 질의 건수 |
| 인프라 | GPU 사용률, 메모리, 디스크, 네트워크 |

#### 대시보드 구성

| 대상 | 주요 화면 |
|------|----------|
| 사용자용 | 서비스 이용 현황, 추천 현황 |
| 관리자용 | 시스템 전체 현황, 트래픽, 사용량 |
| 운영자용 | LLM 성능, 장애 알림, GPU 상태, 비용 |

**완료 체크포인트:**
- [ ] LLM 성능 모니터링 구현
- [ ] 사용량/트래픽 집계 기능 구현
- [ ] 역할별 대시보드 구현
- [ ] 실시간 장애 알림 설정

---

## 프로젝트 로드맵 예시

### 단계별 일정 요약

| 단계 | 과업 | 기간 (예시) | 비고 |
|------|------|------------|------|
| 1단계 | 인프라 구축 + 모델 설치 | 4주 | GPU 서버, vLLM, API Gateway |
| 2단계 | 도메인 데이터셋 구축 | 6주 | 1단계 중반부터 병렬 착수 |
| 3단계 | RAG 시스템 구축 | 6주 | 임베딩, 벡터DB, 검색API |
| 4단계 | Fine-Tuning + 경량화 | 6주 | LoRA, Quantization, LLMOps |
| 5단계 | 텍스트 평가/분류 시스템 | 5주 | **5·6단계 병렬 진행** |
| 6단계 | 콘텐츠 자동 생성 시스템 | 5주 | **5·6단계 병렬 진행** |
| 7단계 | AI 챗봇 / 대화 시스템 | 5주 | **7·8단계 병렬 진행** |
| 8단계 | 추천 시스템 | 5주 | **7·8단계 병렬 진행** |
| 9단계 | AI 보안 / 윤리 | 4주 | **9·10단계 병렬 진행** |
| 10단계 | 모니터링 + 대시보드 | 4주 | **9·10단계 병렬 진행** |
| 통합테스트 | 단위/통합 테스트 + 시범운영 | 3주 | |
| 안정화 | 시범운영 + 검수 | 3주 | |

### 병렬 트랙 운영 (예시)

```
트랙 A (AI 모델팀)      : 1 → 2 → 4 → 5(평가) → 7(챗봇) → 9(보안)
트랙 B (플랫폼팀)       : 1 → 3(RAG) → 6(생성) → 8(추천) → 10(모니터링)
트랙 C (데이터/인프라팀) : 1 → 2(데이터) → 4(MLOps) → 10(대시보드) → 통합테스트
```

---

## 실습: LLM 첫 대화

### 실습 1: LLM과 첫 대화 (15분)

**목표**: vLLM으로 LLM 모델을 직접 사용해보고, AI 모델의 응답을 체험합니다.

**Step 1**: 터미널을 열고 vLLM 서버 상태를 확인합니다.

```bash
# GPU 상태 확인
nvidia-smi

# vLLM 서버 헬스체크
curl http://localhost:8000/health
```

**Step 2**: LLM에 질문을 보냅니다.

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [
      {"role": "user", "content": "Python으로 Hello World를 출력하는 코드를 알려주세요"}
    ],
    "temperature": 0.1
  }'
```

> PowerShell 사용 시: `curl` 대신 `Invoke-RestMethod` 또는 `curl.exe`를 사용하세요.

**Step 3**: 아래 3가지 질문을 순서대로 해봅니다.

```
질문 1: "상품 리뷰 텍스트를 긍정/부정/중립으로 분류하는 프롬프트를 작성해줘"
질문 2: "'배송은 빨랐지만 포장이 좀 아쉬웠어요'라는 리뷰를 분류해줘"
질문 3: "이 사용자에게 적절한 자동 응답을 작성해줘"
```

**Step 4**: 응답을 관찰하고 아래 체크리스트를 채웁니다.

```
관찰 체크리스트:
  - 분류 결과가 적절한가? (질문 2)
  - 자동 응답이 자연스러운가? (질문 3)
  - 응답 시간은 대략 몇 초인가?
  - 한국어 품질은 어떠한가?
```

---

### 실습 2: 프로젝트 폴더 구조 만들기 (10분)

**목표**: 프로젝트 개발에 사용할 폴더를 생성합니다.

```bash
# 프로젝트 루트 폴더 생성
mkdir -p ~/projects/ai-service

# 모듈별 폴더
mkdir -p ~/projects/ai-service/src/{scoring,chatbot,rag,recommender,common}
mkdir -p ~/projects/ai-service/{tests,config,data}

# 파일 생성
touch ~/projects/ai-service/src/__init__.py
touch ~/projects/ai-service/src/main.py
touch ~/projects/ai-service/requirements.txt

# 생성 확인
ls ~/projects/ai-service/
```

> PowerShell 사용 시: `mkdir -p` 대신 `mkdir -Force`를, `touch` 대신 `New-Item -Force`를 사용하세요.

---

## 참고 자료

- [Llama 3.1 GitHub](https://github.com/meta-llama/llama3)
- [Llama 3.1-8B-Instruct HuggingFace](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- [Llama 3.2-3B-Instruct HuggingFace](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
- [vLLM 공식 문서](https://docs.vllm.ai/)
- [PEFT/LoRA 공식 문서](https://huggingface.co/docs/peft)
- [sLLM 파인튜닝 방법론](https://blog.cslee.co.kr/sllm-finetuning-strategy/)

---

> 작성일: 2026-03-06
