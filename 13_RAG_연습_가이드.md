# RAG 구현 연습 가이드 (오픈소스 LLM)

> ⚡ **AI 초보자를 위한 RAG(래그, Retrieval-Augmented Generation) 개념 설명**
>
> **RAG란?** AI 모델이 답변을 생성할 때, 먼저 관련 문서를 "검색(Retrieval)"한 후 그 내용을 참고하여 "생성(Generation)"하는 방식입니다.
> Java로 비유하면, DB에서 데이터를 SELECT한 후 그 결과를 바탕으로 응답을 조합하는 것과 같습니다. Python으로 비유하면, SQLAlchemy로 쿼리한 결과를 f-string 템플릿에 넣어 응답을 만드는 것과 같습니다.
>
> **왜 RAG가 필요한가?** LLM(엘엘엠, Large Language Model)은 학습 데이터에 없는 내용(예: 최신 도메인 문서)은 정확히 알지 못합니다.
> RAG를 사용하면 도메인 문서를 검색하여 정확한 답변을 생성할 수 있습니다.
>
> **활용 예시**: 사용자가 질문하면 → 도메인 문서를 검색 → 정확한 콘텐츠를 기반으로 답변합니다.

> **목적**: GPU(지피유, Graphics Processing Unit) 없이 일반 PC에서 RAG 파이프라인을 직접 구현해보기
> **모델**: 오픈소스 LLM (vLLM 또는 Transformers로 실행)
> **필요 사양**: RAM 8GB 이상, 디스크 3GB 여유, GPU 불필요(CPU로도 가능)

---

## 0. 전체 구조 미리보기

```
[도메인 문서]                       [사용자 질문]
     │                                  │
     ▼                                  ▼
┌──────────┐                    ┌──────────────┐
│ 텍스트    │                    │ 질문을 벡터로 │
│ 청킹     │                    │ 변환 (임베딩)  │
└────┬─────┘                    └──────┬───────┘
     │                                 │
     ▼                                 ▼
┌──────────┐                    ┌──────────────┐
│ 임베딩    │                    │ 벡터 유사도   │
│ 벡터 변환 │                    │ 검색 (FAISS)  │
└────┬─────┘                    └──────┬───────┘
     │                                 │
     ▼                                 ▼
┌──────────┐                    ┌──────────────┐
│ FAISS    │  ←── 검색 ────────  │ Top-K 문서   │
│ 벡터DB   │                    │ 추출          │
└──────────┘                    └──────┬───────┘
                                       │
                                       ▼
                                ┌──────────────┐
                                │ 프롬프트 조립  │
                                │ (질문+검색결과) │
                                └──────┬───────┘
                                       │
                                       ▼
                                ┌──────────────┐
                                │ 오픈소스 LLM  │
                                │ LLM 응답생성  │
                                └──────┬───────┘
                                       │
                                       ▼
                                   [최종 답변]
```

---

## 1. 환경 준비

### 1-1. 프로젝트 폴더 생성

```bash
mkdir -p ~/Projects/rag-practice
cd ~/Projects/rag-practice
```

> **Windows PowerShell**: `mkdir -Force C:\Projects\rag-practice && cd C:\Projects\rag-practice`

### 1-2. Python 가상환경 생성

```bash
python -m venv venv
source venv/bin/activate
```

> **Windows PowerShell**: `python -m venv venv && venv\Scripts\activate`

### 1-3. 패키지 설치

```bash
pip install sentence-transformers faiss-cpu openai fastapi uvicorn numpy
```

> ✅ **기대 출력** (최초 설치 시 sentence-transformers 다운로드에 1~2분 소요):
> ```
> Successfully installed sentence-transformers-2.x.x faiss-cpu-1.x.x openai-1.x.x ...
> ```

| 패키지 | 용도 | 크기 |
|--------|------|------|
| sentence-transformers | 한국어 임베딩 모델 | ~500MB |
| faiss-cpu | 벡터 검색 (CPU 버전) | ~30MB |
| openai | LLM API(에이피아이, Application Programming Interface) 호출용 (OpenAI 호환) | ~1MB |
| fastapi + uvicorn | RAG API 서버 | ~5MB |

### 1-4. LLM 서버 실행 (vLLM)

```bash
# vLLM으로 Llama 3.2-3B 서버 시작
pip install vllm
vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000
```

```
실행하면 일어나는 일:
  1. HuggingFace에서 모델 자동 다운로드
  2. vLLM 서버 시작
  3. OpenAI 호환 API 사용 가능

API 서버: http://localhost:8000/v1 에서 OpenAI 호환 API 사용 가능
```

#### 서버 동작 확인

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Llama-3.2-3B-Instruct", "messages": [{"role": "user", "content": "안녕"}], "max_tokens": 100}'
```

> **Windows PowerShell**: `curl.exe -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"meta-llama/Llama-3.2-3B-Instruct\", \"messages\": [{\"role\": \"user\", \"content\": \"안녕\"}], \"max_tokens\": 100}"`

> ✅ **기대 출력** (JSON 응답이 나오면 서버 정상):
> ```json
> {"id":"chatcmpl-xxx","object":"chat.completion","choices":[{"message":{"role":"assistant","content":"안녕하세요! 무엇을 도와드릴까요?"}}],...}
> ```

---

## 2. 교육 데이터 준비

### 2-1. 연습용 샘플 데이터 생성

`rag-practice/data/` 폴더에 연습용 데이터를 만듭니다.
실제 프로젝트에서는 도메인별 데이터를 사용하지만, 연습에서는 샘플을 직접 작성합니다.

```bash
mkdir -p data
```

> **Windows PowerShell**: `mkdir -Force data`

`data/achievement_standards.json` 파일 생성:

```json
[
  {
    "id": "9국01-01",
    "subject": "국어",
    "grade": "중3",
    "domain": "듣기·말하기",
    "standard": "듣기·말하기는 의미 공유의 과정임을 이해하고 상호작용하며 소통한다.",
    "description": "듣기와 말하기가 단순한 정보 전달이 아니라, 화자와 청자가 의미를 함께 만들어가는 과정임을 이해하는 것이 핵심이다. 학생은 상대방의 말을 경청하고, 맥락을 고려하여 적절하게 반응할 수 있어야 한다."
  },
  {
    "id": "9국01-04",
    "subject": "국어",
    "grade": "중3",
    "domain": "듣기·말하기",
    "standard": "토의에서 의견을 교환하여 합리적으로 문제를 해결한다.",
    "description": "토의 과정에서 다양한 의견을 비교·분석하고, 근거를 들어 자신의 의견을 제시하며, 상대의 의견을 존중하면서 합리적 결론에 도달하는 능력을 기른다."
  },
  {
    "id": "9국02-01",
    "subject": "국어",
    "grade": "중3",
    "domain": "읽기",
    "standard": "읽기는 읽기를 통해 서로 영향을 주고받으며 소통하는 사회적 상호작용임을 이해한다.",
    "description": "읽기가 단순히 글을 해독하는 것이 아니라, 필자와 독자 사이의 의사소통 행위임을 이해하고, 다양한 글을 비판적으로 읽는 능력을 기른다."
  },
  {
    "id": "9국02-03",
    "subject": "국어",
    "grade": "중3",
    "domain": "읽기",
    "standard": "읽기 목적에 따라 적절한 방법으로 글을 읽는다.",
    "description": "정보 탐색, 학습, 감상 등 다양한 읽기 목적에 따라 훑어 읽기, 정독, 비판적 읽기 등 적절한 전략을 선택하여 효과적으로 글을 읽는 능력을 기른다."
  },
  {
    "id": "9국02-05",
    "subject": "국어",
    "grade": "중3",
    "domain": "읽기",
    "standard": "글의 전개 과정을 고려하며 읽기의 과정을 점검하고 조정하며 읽는다.",
    "description": "자신의 읽기 과정을 메타인지적으로 점검하면서, 이해가 안 되는 부분을 되돌아 읽거나 배경지식을 활성화하는 등 전략적으로 읽기를 조절한다."
  },
  {
    "id": "9국03-01",
    "subject": "국어",
    "grade": "중3",
    "domain": "쓰기",
    "standard": "쓰기는 의미를 구성하여 소통하는 사회적 행위임을 이해하고 글을 쓴다.",
    "description": "쓰기가 개인적 표현을 넘어 독자와의 소통을 목적으로 하는 사회적 행위임을 인식하고, 독자를 고려하여 목적에 맞는 글을 쓰는 능력을 기른다."
  },
  {
    "id": "9국03-03",
    "subject": "국어",
    "grade": "중3",
    "domain": "쓰기",
    "standard": "관찰, 조사, 실험의 결과를 절차와 결과가 드러나게 보고하는 글을 쓴다.",
    "description": "과학 실험이나 사회 조사 등의 결과를 체계적으로 정리하여, 절차·방법·결과·결론이 명확히 드러나는 보고서 형식의 글을 작성하는 능력을 기른다."
  },
  {
    "id": "9국04-01",
    "subject": "국어",
    "grade": "중3",
    "domain": "문법",
    "standard": "언어의 본질에 대한 이해를 바탕으로 하여 국어생활을 한다.",
    "description": "언어의 기호성, 규칙성, 사회성, 역사성, 창조성 등 언어의 본질적 특성을 이해하고, 이를 바탕으로 올바르고 효과적인 국어 사용 능력을 기른다."
  },
  {
    "id": "9국05-01",
    "subject": "국어",
    "grade": "중3",
    "domain": "문학",
    "standard": "문학은 심미적 체험을 바탕으로 한 다양한 소통 활동임을 이해한다.",
    "description": "문학 작품이 작가의 창작, 독자의 수용, 비평 활동 등 다양한 소통을 통해 의미가 생성되고 확장됨을 이해하며, 문학의 가치를 인식한다."
  },
  {
    "id": "9국05-05",
    "subject": "국어",
    "grade": "중3",
    "domain": "문학",
    "standard": "작품에 드러난 세계와 자신의 세계를 비교하며 작품을 감상한다.",
    "description": "문학 작품 속 인물의 상황, 갈등, 가치관 등을 자신의 경험과 비교하며 공감적으로 감상하고, 작품을 통해 삶의 다양한 모습을 이해하는 능력을 기른다."
  },
  {
    "id": "9영01-01",
    "subject": "영어",
    "grade": "중3",
    "domain": "듣기",
    "standard": "일상생활이나 친숙한 주제에 관한 말이나 대화를 듣고 세부 정보를 파악할 수 있다.",
    "description": "학교생활, 취미, 여행 등 친숙한 주제에 대한 대화를 듣고 시간, 장소, 인물, 사건 등의 세부 정보를 정확하게 파악하는 능력을 기른다."
  },
  {
    "id": "9사01-01",
    "subject": "사회",
    "grade": "중3",
    "domain": "사회·문화",
    "standard": "사회화의 의미와 과정을 이해하고 사회화 기관의 역할을 설명할 수 있다.",
    "description": "사회화가 개인이 사회의 규범, 가치, 행동 양식을 학습하는 과정임을 이해하고, 가정·학교·또래집단·대중매체 등 다양한 사회화 기관의 역할과 영향을 분석한다."
  }
]
```

> **참고**: 실제 프로젝트에서는 도메인별 대규모 데이터셋을 사용합니다.

---

## 3. RAG 파이프라인 구현

### 3-1. 핵심 파일 구조

```
rag-practice/
├── data/
│   └── achievement_standards.json    ← 위에서 만든 교육 데이터
├── rag_engine.py                     ← RAG 핵심 엔진
├── rag_api.py                        ← FastAPI 서버
├── build_index.py                    ← 벡터 인덱스 구축
├── test_rag.py                       ← 테스트 스크립트
└── requirements.txt
```

### 3-2. RAG 엔진 구현 — `rag_engine.py`

> 📁 **파일 위치**: `rag-practice/rag_engine.py`

> **이 파일의 역할**: 문서 로드, 임베딩/FAISS 벡터 검색, LLM 호출, RAG 파이프라인 전체를 하나의 모듈로 통합한 핵심 엔진입니다.

```python
"""
RAG 엔진 — 샘플 데이터 기반 검색증강생성

임베딩 → 벡터DB → 검색 → LLM 응답 파이프라인 학습
프로덕션에서는 대형 모델 + Weaviate 등으로 확장 가능
"""

import os
import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer
from openai import OpenAI


# ============================================================
# 설정
# ============================================================
EMBEDDING_MODEL = "jhgan/ko-sroberta-multitask"   # 한국어 임베딩 (~500MB)
INDEX_PATH = "data/faiss_index.bin"                # 벡터 인덱스 저장 경로
DATA_PATH = "data/achievement_standards.json"      # 교육 데이터

# ── LLM 서버 설정 (vLLM) ──
LLM_BASE_URL = os.getenv("LLM_URL", "http://localhost:8000") + "/v1"
LLM_MODEL = "meta-llama/Llama-3.2-3B-Instruct"


# ============================================================
# 1단계: 문서 로드 및 청킹
# ============================================================
class DocumentLoader:
    """도메인 문서를 로드하고 청크로 분할"""

    def __init__(self, data_path: str = DATA_PATH):
        self.data_path = data_path

    def load(self) -> list[dict]:
        """JSON 파일에서 샘플 데이터 로드"""
        with open(self.data_path, "r", encoding="utf-8") as f:
            standards = json.load(f)

        chunks = []
        for item in standards:
            # 각 성취기준을 하나의 청크로 구성
            # 검색에 사용할 텍스트 = 성취기준 + 상세 설명
            text = (
                f"[{item['id']}] {item['subject']} {item['grade']} "
                f"({item['domain']})\n"
                f"성취기준: {item['standard']}\n"
                f"설명: {item['description']}"
            )
            chunks.append({
                "id": item["id"],
                "text": text,
                "metadata": {
                    "subject": item["subject"],
                    "grade": item["grade"],
                    "domain": item["domain"],
                }
            })

        print(f"[DocumentLoader] {len(chunks)}개 청크 로드 완료")
        return chunks


# ============================================================
# 2단계: 임베딩 및 벡터 인덱스
# ============================================================
class EmbeddingIndex:
    """
    문서 임베딩 및 FAISS 벡터 인덱스 관리

    프로덕션에서는 Weaviate 등 전용 벡터DB로 교체 가능.
    연습에서는 FAISS(인메모리)로 핵심 개념을 학습.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"[EmbeddingIndex] 임베딩 모델 로딩: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.index = None
        self.chunks = []

    def build_index(self, chunks: list[dict]) -> None:
        """청크 목록으로부터 FAISS 인덱스 구축"""
        self.chunks = chunks
        texts = [chunk["text"] for chunk in chunks]

        print(f"[EmbeddingIndex] {len(texts)}개 문서 임베딩 중...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        embeddings = np.array(embeddings, dtype="float32")

        # FAISS 인덱스 생성 (L2 거리 기반)
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings)
        print(f"[EmbeddingIndex] 인덱스 구축 완료 (벡터 수: {self.index.ntotal})")

    def save_index(self, path: str = INDEX_PATH) -> None:
        """인덱스를 파일로 저장"""
        faiss.write_index(self.index, path)
        # 청크 데이터도 함께 저장
        chunks_path = path.replace(".bin", "_chunks.json")
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)
        print(f"[EmbeddingIndex] 인덱스 저장: {path}")

    def load_index(self, path: str = INDEX_PATH) -> None:
        """저장된 인덱스 로드"""
        self.index = faiss.read_index(path)
        chunks_path = path.replace(".bin", "_chunks.json")
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        print(f"[EmbeddingIndex] 인덱스 로드 완료 (벡터 수: {self.index.ntotal})")

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """
        쿼리와 가장 유사한 문서 top_k개 검색

        Returns:
            [{"chunk": {...}, "score": float, "rank": int}, ...]
        """
        # 쿼리를 벡터로 변환
        query_vector = self.model.encode([query])
        query_vector = np.array(query_vector, dtype="float32")

        # FAISS 검색
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx < len(self.chunks):
                results.append({
                    "chunk": self.chunks[idx],
                    "score": float(dist),  # L2 거리 (작을수록 유사)
                    "rank": rank + 1,
                })

        return results


# ============================================================
# 3단계: LLM 응답 생성
# ============================================================
class LLMClient:
    """
    LLM 클라이언트 (OpenAI 호환 API)

    프로덕션에서는 vLLM + 대형 모델로 교체 가능.
    API 호출 방식은 동일 (OpenAI 호환).
    """

    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL,
    ):
        self.client = OpenAI(
            base_url=base_url,
            api_key="not-needed",  # 로컬 서버는 키 불필요
        )
        self.model = model

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.1,  # 한국어는 낮은 temperature 권장
    ) -> str:
        """LLM 응답 생성"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"[LLM 오류] {e}"


# ============================================================
# 4단계: RAG 파이프라인 통합
# ============================================================
class RAGPipeline:
    """
    RAG 전체 파이프라인

    검색(Retrieval) → 프롬프트 조립(Augmentation) → 생성(Generation)
    """

    def __init__(
        self,
        embedding_index: EmbeddingIndex,
        llm_client: LLMClient,
        top_k: int = 3,
    ):
        self.embedding_index = embedding_index
        self.llm_client = llm_client
        self.top_k = top_k

    def query(self, question: str) -> dict:
        """
        RAG 질의 처리

        1. 질문으로 관련 성취기준 검색
        2. 검색 결과를 프롬프트에 삽입
        3. LLM이 검색 결과 기반으로 답변 생성
        """

        # ── Step 1: 검색 ──
        search_results = self.embedding_index.search(question, top_k=self.top_k)

        # ── Step 2: 프롬프트 조립 ──
        context_parts = []
        for result in search_results:
            chunk = result["chunk"]
            context_parts.append(chunk["text"])

        context = "\n\n---\n\n".join(context_parts)

        system_prompt = (
            "당신은 도메인 전문가입니다. "
            "아래 제공된 참고 정보를 바탕으로 질문에 정확하게 답변하세요. "
            "제공된 정보에 없는 내용은 '제공된 정보에서 확인할 수 없습니다'라고 답하세요."
        )

        user_prompt = (
            f"## 참고 자료\n\n"
            f"{context}\n\n"
            f"---\n\n"
            f"## 질문\n\n"
            f"{question}\n\n"
            f"## 답변\n\n"
        )

        # ── Step 3: LLM 생성 ──
        answer = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
        )

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "id": r["chunk"]["id"],
                    "text": r["chunk"]["text"][:100] + "...",
                    "score": r["score"],
                    "rank": r["rank"],
                }
                for r in search_results
            ],
            "top_k": self.top_k,
        }


# ============================================================
# 실행 예시
# ============================================================
if __name__ == "__main__":
    # 1. 문서 로드
    loader = DocumentLoader()
    chunks = loader.load()

    # 2. 임베딩 인덱스 구축
    index = EmbeddingIndex()
    index.build_index(chunks)
    index.save_index()

    # 3. LLM 클라이언트 생성
    llm = LLMClient()

    # 4. RAG 파이프라인 생성
    rag = RAGPipeline(embedding_index=index, llm_client=llm)

    # 5. 질의 테스트
    questions = [
        "읽기 능력을 평가하려면 어떤 기준을 참고해야 하나요?",
        "토의에서 달성해야 할 목표는 무엇인가요?",
        "보고서 쓰기와 관련된 성취기준이 있나요?",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"질문: {q}")
        print(f"{'='*60}")

        result = rag.query(q)

        print(f"\n답변:\n{result['answer']}")
        print(f"\n참조한 성취기준:")
        for src in result["sources"]:
            print(f"  [{src['rank']}] {src['id']} (거리: {src['score']:.4f})")
```

### 3-3. 벡터 인덱스 구축 스크립트 — `build_index.py`

> 📁 **파일 위치**: `rag-practice/build_index.py`

> **이 파일의 역할**: 교육과정 JSON 데이터를 로드하고 임베딩 벡터로 변환하여 FAISS 인덱스 파일을 생성하는 독립 실행 스크립트입니다.

```python
"""벡터 인덱스만 별도로 구축하는 스크립트"""

from rag_engine import DocumentLoader, EmbeddingIndex

if __name__ == "__main__":
    # 문서 로드
    loader = DocumentLoader()
    chunks = loader.load()

    # 인덱스 구축 및 저장
    index = EmbeddingIndex()
    index.build_index(chunks)
    index.save_index()

    # 검색 테스트
    test_queries = [
        "읽기 능력",
        "토의 방법",
        "글쓰기",
        "문학 감상",
        "영어 듣기",
    ]

    print("\n[검색 테스트]")
    for query in test_queries:
        results = index.search(query, top_k=2)
        print(f"\n  쿼리: '{query}'")
        for r in results:
            print(f"    → [{r['rank']}] {r['chunk']['id']} (거리: {r['score']:.4f})")
```

### 3-4. FastAPI(패스트에이피아이) 서버 — `rag_api.py`

> 📁 **파일 위치**: `rag-practice/rag_api.py`

> **이 파일의 역할**: FAISS 인덱스를 로드하고 RAG 질의/벡터 검색 엔드포인트를 제공하는 FastAPI 기반 REST API 서버입니다.

```python
"""
RAG API 서버

프로덕션 RAG 시스템 API 구조를 미리 연습.
"""

from fastapi import FastAPI, Query
from pydantic import BaseModel
from rag_engine import EmbeddingIndex, LLMClient, RAGPipeline

app = FastAPI(
    title="RAG 연습 API",
    description="샘플 데이터 기반 RAG 시스템 (연습용)",
    version="0.1.0",
)

# ── 전역 초기화 ──
index = EmbeddingIndex()
index.load_index()
llm = LLMClient()
rag = RAGPipeline(embedding_index=index, llm_client=llm)


# ── 응답 모델 ──
class Source(BaseModel):
    id: str
    text: str
    score: float
    rank: int

class RAGResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    top_k: int


# ── API 엔드포인트 ──
@app.get("/")
def root():
    return {"status": "ok", "message": "RAG 연습 API 동작 중"}


@app.get("/api/rag/query", response_model=RAGResponse)
def rag_query(question: str, top_k: int = Query(default=3, ge=1, le=10)):
    """
    RAG 질의 엔드포인트

    1. question으로 관련 문서 벡터 검색
    2. 검색 결과를 LLM에 전달
    3. 검색 결과 기반 답변 생성
    """
    rag.top_k = top_k
    result = rag.query(question)
    return RAGResponse(**result)


@app.get("/api/search")
def search_only(query: str, top_k: int = Query(default=3, ge=1, le=10)):
    """LLM 없이 벡터 검색만 수행 (디버깅용)"""
    results = index.search(query, top_k=top_k)
    return {
        "query": query,
        "results": [
            {
                "rank": r["rank"],
                "id": r["chunk"]["id"],
                "text": r["chunk"]["text"],
                "score": r["score"],
                "metadata": r["chunk"]["metadata"],
            }
            for r in results
        ],
    }


# ── 실행 ──
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
```

### 3-5. 테스트 스크립트 — `test_rag.py`

> 📁 **파일 위치**: `rag-practice/test_rag.py`

> **이 파일의 역할**: 문서 로드, 임베딩 검색, LLM 연결, RAG 전체 파이프라인을 4단계로 나누어 순차 검증하는 테스트 스크립트입니다.

```python
"""RAG 파이프라인 단계별 테스트"""

import json
from rag_engine import DocumentLoader, EmbeddingIndex, LLMClient, RAGPipeline


def test_step1_document_loading():
    """1단계: 문서 로드 테스트"""
    print("\n[테스트 1] 문서 로드")
    loader = DocumentLoader()
    chunks = loader.load()

    assert len(chunks) > 0, "청크가 0개입니다"
    assert "text" in chunks[0], "text 필드가 없습니다"
    assert "id" in chunks[0], "id 필드가 없습니다"

    print(f"  ✅ {len(chunks)}개 청크 로드 성공")
    print(f"  예시: {chunks[0]['text'][:80]}...")


def test_step2_embedding_search():
    """2단계: 임베딩 + 검색 테스트"""
    print("\n[테스트 2] 임베딩 & 검색")
    loader = DocumentLoader()
    chunks = loader.load()

    index = EmbeddingIndex()
    index.build_index(chunks)

    # 검색 테스트: "읽기" 관련 쿼리 → 읽기 성취기준이 상위에 와야 함
    results = index.search("읽기 능력을 평가하는 기준", top_k=3)

    assert len(results) == 3, f"검색 결과가 3개가 아닙니다: {len(results)}"

    top_result = results[0]
    print(f"  ✅ 검색 성공")
    print(f"  Top-1: {top_result['chunk']['id']} (거리: {top_result['score']:.4f})")
    print(f"  내용: {top_result['chunk']['text'][:80]}...")

    # 읽기 관련 성취기준이 상위에 있는지 확인
    top_ids = [r["chunk"]["id"] for r in results]
    has_reading = any("국02" in id for id in top_ids)
    if has_reading:
        print(f"  ✅ 읽기(국02) 성취기준이 상위 결과에 포함됨")
    else:
        print(f"  ⚠️ 읽기 성취기준이 상위에 없음: {top_ids}")


def test_step3_llm_connection():
    """3단계: LLM 연결 테스트"""
    print("\n[테스트 3] LLM 연결")
    llm = LLMClient()

    response = llm.generate("안녕하세요. 간단히 답해주세요.")

    if "[LLM 오류]" in response:
        print(f"  ❌ LLM 연결 실패: {response}")
        print(f"  → LLM 서버가 실행 중인지 확인하세요")
        print(f"  → vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000")
        return False
    else:
        print(f"  ✅ LLM 응답 수신")
        print(f"  응답: {response[:100]}...")
        return True


def test_step4_rag_pipeline():
    """4단계: RAG 전체 파이프라인 테스트"""
    print("\n[테스트 4] RAG 전체 파이프라인")

    loader = DocumentLoader()
    chunks = loader.load()

    index = EmbeddingIndex()
    index.build_index(chunks)

    llm = LLMClient()
    rag = RAGPipeline(embedding_index=index, llm_client=llm)

    question = "토의에서 의견을 교환하는 능력을 기르려면 어떤 기준을 참고해야 하나요?"
    result = rag.query(question)

    print(f"  질문: {question}")
    print(f"  답변: {result['answer'][:200]}...")
    print(f"  참조 성취기준:")
    for src in result["sources"]:
        print(f"    [{src['rank']}] {src['id']} (거리: {src['score']:.4f})")

    assert result["answer"], "답변이 비어있습니다"
    assert len(result["sources"]) > 0, "검색 결과가 없습니다"
    print(f"  ✅ RAG 파이프라인 정상 동작")


# ── 실행 ──
if __name__ == "__main__":
    print("=" * 60)
    print("RAG 파이프라인 단계별 테스트")
    print("=" * 60)

    test_step1_document_loading()
    test_step2_embedding_search()

    llm_ok = test_step3_llm_connection()
    if llm_ok:
        test_step4_rag_pipeline()
    else:
        print("\n⚠️ LLM 서버 미연결로 4단계 테스트 건너뜀")
        print("  임베딩·검색까지는 LLM 없이도 동작합니다.")

    print("\n" + "=" * 60)
    print("테스트 완료")
    print("=" * 60)
```

---

## 4. 실행 순서

```
터미널 1: LLM 서버 실행 (vLLM)
─────────────────────────────
# vLLM 서버 시작
vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000

# → http://localhost:8000/v1 에서 API 사용 가능


터미널 2: RAG 구현
─────────────────────────────
cd ~/Projects/rag-practice
source venv/bin/activate

# Step 1: 벡터 인덱스 구축 (최초 1회)
python build_index.py
```

> ✅ **기대 출력** (최초 실행 시 임베딩 모델 다운로드 ~500MB):
> ```
> [EmbeddingIndex] 임베딩 모델 로딩: jhgan/ko-sroberta-multitask
> [DocumentLoader] 12개 청크 로드 완료
> [EmbeddingIndex] 12개 문서 임베딩 중...
> Batches: 100%|██████████| 1/1 [00:01<00:00]
> [EmbeddingIndex] 인덱스 구축 완료 (벡터 수: 12)
> [EmbeddingIndex] 인덱스 저장: data/faiss_index.bin
>
> [검색 테스트]
>   쿼리: '읽기 능력'
>     → [1] 9국02-01 (거리: 0.4523)
>     → [2] 9국02-03 (거리: 0.5128)
> ```

```bash
# Step 2: 단계별 테스트
python test_rag.py
```

> ✅ **기대 출력**:
> ```
> ============================================================
> RAG 파이프라인 단계별 테스트
> ============================================================
>
> [테스트 1] 문서 로드
>   ✅ 12개 청크 로드 성공
>
> [테스트 2] 임베딩 & 검색
>   ✅ 검색 성공
>   Top-1: 9국02-01 (거리: 0.4523)
>   ✅ 읽기(국02) 성취기준이 상위 결과에 포함됨
>
> [테스트 3] LLM 연결
>   ✅ LLM 응답 수신
>
> [테스트 4] RAG 전체 파이프라인
>   ✅ RAG 파이프라인 정상 동작
> ```

```bash
# Step 3: RAG API 서버 실행
python rag_api.py
```

> ✅ **기대 출력**:
> ```
> [EmbeddingIndex] 인덱스 로드 완료 (벡터 수: 12)
> INFO:     Uvicorn running on http://0.0.0.0:8001 (Press CTRL+C to quit)
> ```
> → 브라우저에서 `http://localhost:8001/docs` 열면 Swagger UI 확인

```bash


터미널 3: API 테스트
─────────────────────────────
# 벡터 검색만 테스트 (LLM 없이)
curl "http://localhost:8001/api/search?query=읽기능력&top_k=3"

# RAG 전체 파이프라인 테스트 (브라우저 주소창에서도 가능)
curl "http://localhost:8001/api/rag/query?question=토의수업목표&top_k=3"
```

> **Windows PowerShell**: `curl.exe` 사용 (예: `curl.exe "http://localhost:8001/api/search?query=읽기능력&top_k=3"`)

---

## 5. 프로덕션 확장 시 변경 사항

이 연습 코드에서 프로덕션으로 전환할 때 바뀌는 부분:

| 구분 | 연습 (지금) | 프로덕션 |
|------|-----------|--------|
| **LLM(엘엘엠, Large Language Model)** | Llama 3.2-3B (CPU/GPU) | Llama 3.1-8B+ (vLLM(브이엘엘엠), GPU 서버) |
| **벡터DB** | FAISS (인메모리) | Weaviate (서버, 하이브리드 검색) |
| **임베딩** | ko-sroberta (768차원) | BGE-M3 또는 KoSimCSE (1024차원) |
| **데이터** | 샘플 12개 | 대규모 도메인 데이터셋 |
| **청킹** | 항목 단위 | 문단/문장 단위 + 도메인 특화 청킹 |
| **API 포트** | vLLM localhost:8000 | vLLM 전용 서버 :8000 |

**바뀌지 않는 것** (그대로 가져갈 수 있는 것):

- RAG 파이프라인 구조 (검색 → 프롬프트 조립 → LLM 생성)
- OpenAI 호환 API 호출 방식
- FastAPI 엔드포인트 설계
- 프롬프트 템플릿 구조
- 검색 결과 top_k(탑케이) 선택 로직

---

## 6. 연습 후 심화 과제

| 단계 | 과제 | 핵심 학습 |
|:----:|------|----------|
| 1 | 성취기준 데이터를 50개 이상으로 늘려보기 | 데이터 확장 시 검색 정확도 변화 관찰 |
| 2 | 청킹 단위를 문장별로 세분화해보기 | 청크 크기가 검색 품질에 미치는 영향 |
| 3 | 임베딩 모델을 `BM-K/KoSimCSE-roberta`로 교체 | 모델별 검색 품질 비교 |
| 4 | 하이브리드 검색 구현 (키워드 + 벡터) | BM25 + FAISS 결합 |
| 5 | 평가 프롬프트에 RAG 결합해보기 | 분류/평가 구조와 연동 |
| 6 | Docker(도커) Compose로 전체 묶기 | 프로덕션 배포 구조 연습 |

---

## 트러블슈팅

| # | 증상 | 원인 | 해결 방법 |
|---|------|------|----------|
| 1 | `ModuleNotFoundError: No module named 'sentence_transformers'` | 패키지 미설치 | `pip install sentence-transformers` (하이픈 주의) |
| 2 | 임베딩 모델 다운로드 실패 | HuggingFace 서버 접근 불가 (사내 방화벽) | 프록시 설정 또는 모델 파일을 USB로 전달 후 로컬 경로 지정 |
| 3 | `RuntimeError: FAISS index not initialized` | `build_index.py`를 실행하지 않음 | `python build_index.py`로 인덱스 먼저 구축 |
| 4 | `FileNotFoundError: faiss_index.bin` | 인덱스 파일 경로 불일치 | `data/faiss_index.bin` 파일이 있는지 확인, 없으면 `build_index.py` 재실행 |
| 5 | `ConnectionError` (LLM 호출 시) | LLM 서버 미실행 | 터미널에서 `vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000` 실행 |
| 6 | RAG 검색 결과가 엉뚱함 | 임베딩 모델이 한국어를 잘 처리하지 못함 | `jhgan/ko-sroberta-multitask` 대신 `BM-K/KoSimCSE-roberta` 시도 |
| 7 | `Address already in use: 8001` | 포트 충돌 (이전 서버가 종료 안 됨) | `rag_api.py`에서 포트를 8002로 변경 또는 기존 프로세스 종료 |
| 8 | Swagger UI가 빈 화면 | FastAPI 서버 시작 중 오류 | 터미널에서 에러 메시지 확인, `python rag_api.py` 재실행 |
| 9 | `numpy` 버전 충돌 | sentence-transformers와 numpy 호환성 | `pip install numpy>=2.1` (Python 3.13+는 numpy 2.x 필요) |
| 10 | 검색 결과에 `score`가 매우 큰 값 | FAISS L2 거리 — 값이 작을수록 유사 | score가 0에 가까울수록 좋음. 2.0 이상이면 관련 없는 문서 |
