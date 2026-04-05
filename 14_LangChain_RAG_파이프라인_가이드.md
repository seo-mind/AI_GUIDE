# LangChain RAG(래그, Retrieval-Augmented Generation) 파이프라인 가이드

> LangChain(랭체인)은 LLM 애플리케이션 개발을 위한 프레임워크로, Django/Flask가 Python 웹 개발을 체계화하듯 AI 파이프라인 구축을 체계화합니다.

> **목적**: FAISS(페이스, Facebook AI Similarity Search) 기반 RAG를 LangChain + ChromaDB(크로마디비)로 확장하여 프로덕션 수준의 RAG 파이프라인 구축
> **비교**: FAISS + 수동 구현 vs LangChain + ChromaDB 프레임워크 기반

---

## 목차

1. [G-13 vs G-14 비교](#1-g-13-vs-g-14-비교)
2. [환경 준비](#2-환경-준비)
3. [ChromaDB 벡터 저장소](#3-chromadb-벡터-저장소)
4. [RAG 파이프라인 구축](#4-rag-파이프라인-구축)
5. [임베딩 모델 비교](#5-임베딩-모델-비교)
6. [RAG API 서버](#6-rag-api-서버)
7. [실습 과제](#7-실습-과제)
8. [실행 순서 (Quick Start)](#8-실행-순서-quick-start)
9. [트러블슈팅](#9-트러블슈팅)

---

## 1. G-13 vs G-14 비교

| 항목 | G-13 (FAISS 방식) | G-14 (LangChain 방식) |
|------|-------------------|---------------------|
| 프레임워크 | 직접 구현 | LangChain 추상화 |
| 벡터 DB | FAISS (메모리) | ChromaDB (영속화) |
| 문서 로더 | 수동 파싱 | LangChain DocumentLoader |
| 텍스트 분할 | 수동 chunk | RecursiveCharacterTextSplitter |
| 체이닝 | 수동 함수 연결 | LangChain Chain/LCEL |
| 장점 | 동작 원리 이해 | 빠른 구축, 확장 용이 |
| 학습 순서 | 원리 이해 먼저 | 프레임워크 활용 |

```
학습 흐름:
G-13 (FAISS 수동 구현) → 원리 이해
           ↓
G-14 (LangChain 프레임워크) → 프로덕션 수준
           ↓
G-18 (통합 데모) → 채점+RAG+튜터 연결
```

---

## 2. 환경 준비

### 2-0. 작업 폴더 생성

```bash
mkdir -p ~/Projects/ai-education/langchain_rag
cd ~/Projects/ai-education/langchain_rag
python -m venv venv
source venv/bin/activate
pip install langchain langchain-community langchain-core langchain-text-splitters chromadb sentence-transformers fastapi uvicorn
```

> **Windows PowerShell**: `mkdir -Force C:\Projects\ai-education\langchain_rag && cd C:\Projects\ai-education\langchain_rag && python -m venv venv && venv\Scripts\activate`

> 이후 모든 Python 파일은 `~/Projects/ai-education/langchain_rag/` 폴더에 저장합니다.

### 2-1. 샘플 데이터 생성

> G-14를 바로 실행하려면 먼저 교육과정 샘플 데이터가 필요합니다.
> 아래 코드를 실행하면 `curriculum_data/` 폴더에 다양한 도메인 텍스트 파일이 생성됩니다.

📁 **파일**: `create_sample_data.py`로 저장 후 `python create_sample_data.py` 실행

> **이 파일의 역할**: 다양한 도메인의 샘플 텍스트 파일을 `curriculum_data/` 폴더에 자동 생성하는 데이터 준비 스크립트입니다.

```python
"""샘플 교육과정 데이터 생성 — create_sample_data.py"""
import os

SAMPLE_DATA = {
    "korean_curriculum.txt": """[국어] 중학교 3학년 성취기준
[9국01-01] 다양한 유형의 글을 읽고 중심 내용을 파악한다.
[9국01-02] 글의 구조를 파악하여 내용을 효과적으로 이해한다.
[9국02-01] 목적과 대상을 고려하여 글을 쓴다.
[9국02-02] 다양한 표현 방법을 활용하여 효과적으로 글을 쓴다.
[9국03-01] 문학 작품의 주제를 이해하고 감상한다.""",

    "math_curriculum.txt": """[수학] 중학교 3학년 성취기준
[9수01-01] 제곱근의 뜻을 알고 성질을 이해한다.
[9수01-02] 무리수의 개념을 이해하고 실수를 구분한다.
[9수02-01] 다항식의 곱셈과 인수분해를 할 수 있다.
[9수03-01] 이차방정식을 풀 수 있다.
[9수04-01] 삼각비의 뜻을 알고 값을 구할 수 있다.""",

    "english_curriculum.txt": """[영어] 중학교 3학년 성취기준
[9영01-01] 다양한 주제의 글을 읽고 세부 정보를 파악한다.
[9영02-01] 주어진 주제에 대해 간단한 글을 쓸 수 있다.
[9영03-01] 일상적인 주제에 대해 대화할 수 있다.
[9영04-01] 영어 문장의 기본 구조를 이해하고 활용한다.""",

    "social_curriculum.txt": """[사회] 중학교 3학년 성취기준
[9사01-01] 민주주의의 기본 원리를 이해한다.
[9사02-01] 경제 성장과 국제 무역의 관계를 설명한다.
[9사03-01] 세계 여러 지역의 자연환경과 인문환경을 비교한다.""",

    "science_curriculum.txt": """[과학] 중학교 3학년 성취기준
[9과01-01] 화학 반응에서 질량 보존 법칙을 설명한다.
[9과02-01] 운동 법칙을 이해하고 적용한다.
[9과03-01] 생태계의 구성 요소와 상호 작용을 설명한다.
[9과04-01] 유전의 기본 원리를 이해하고 유전 현상을 설명한다.""",
}

os.makedirs("curriculum_data", exist_ok=True)

for filename, content in SAMPLE_DATA.items():
    filepath = os.path.join("curriculum_data", filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content.strip())

print(f"✅ curriculum_data/ 폴더에 {len(SAMPLE_DATA)}개 파일 생성 완료")
```

### 2-2. LangChain 핵심 개념

```
┌────────────────────────────────────────────────┐
│ LangChain 구성 요소                             │
├────────────────────────────────────────────────┤
│ DocumentLoader  → 문서 로딩 (PDF, TXT, Web)    │
│ TextSplitter    → 청크 분할                     │
│ Embeddings      → 벡터 변환                     │
│ VectorStore     → 벡터 저장/검색 (ChromaDB)     │
│ LLM             → 언어 모델 (오픈소스 LLM)       │
│ Chain/LCEL      → 파이프라인 연결               │
│ Retriever       → 벡터 DB 검색기                │
└────────────────────────────────────────────────┘
```

### 2-4. LLM(엘엘엠, Large Language Model) 연결

📁 **파일**: `test_llm.py`로 저장 후 `python test_llm.py` 실행

> **이 파일의 역할**: LangChain에서 vLLM(브이엘엘엠)을 통해 오픈소스 LLM이 정상 동작하는지 확인하는 연결 테스트 스크립트입니다.

> ⚠️ **사전 조건**: vLLM 서버가 실행 중이어야 합니다. (`vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000` → 별도 터미널에서 실행)

```python
"""LangChain에서 vLLM(오픈소스 LLM) 사용 — test_llm.py"""
import os
from langchain_community.llms import VLLMOpenAI

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")

llm = VLLMOpenAI(
    openai_api_base=LLM_BASE_URL,
    model_name="meta-llama/Llama-3.2-3B-Instruct",
    openai_api_key="not-needed",
    temperature=0.1,
    max_tokens=512,
)

# 기본 호출
response = llm.invoke("수학의 핵심 역량 3가지는?")
print(response)
```

✅ **기대 출력** (LLM 응답은 매번 다를 수 있음):
```
수학의 핵심 역량 3가지는 다음과 같습니다.
1. 문제 해결 - 다양한 수학적 문제를 해결하는 능력
2. 추론 - 수학적 사실을 논리적으로 추론하는 능력
3. 의사소통 - 수학적 아이디어를 표현하고 공유하는 능력
```

---

## 3. ChromaDB 벡터 저장소

### 3-1. ChromaDB vs FAISS

| 항목 | FAISS (G-13) | ChromaDB (G-14) |
|------|-------------|----------------|
| 영속화 | 수동 저장/로드 | 자동 디스크 저장 |
| 메타데이터 | 별도 관리 | 내장 메타데이터 |
| 필터링 | 인덱스만 | 메타데이터 필터 |
| 확장성 | 단일 프로세스 | 클라이언트-서버 모드 |

### 3-2. ChromaDB 기본 사용

📁 **파일**: `test_chromadb.py`로 저장 후 `python test_chromadb.py` 실행

> **이 파일의 역할**: ChromaDB에 수학 교육과정 문서를 저장하고 메타데이터 필터링 검색을 테스트하는 벡터 DB 기초 실습 스크립트입니다.

```python
"""ChromaDB 기초 — 교육과정 문서 저장 및 검색 — test_chromadb.py"""
import chromadb

# 클라이언트 생성 (로컬 영속화)
client = chromadb.PersistentClient(path="./chroma_test_db")

# 컬렉션 생성 (교과별 분리)
collection = client.get_or_create_collection(
    name="curriculum_math",
    metadata={"subject": "수학", "description": "수학 교육과정 문서"}
)

# 문서 추가
collection.add(
    documents=[
        "삼각형의 넓이는 밑변 곱하기 높이 나누기 2이다.",
        "피타고라스 정리: 직각삼각형에서 빗변의 제곱은 나머지 두 변의 제곱의 합과 같다.",
        "분수의 덧셈은 통분하여 분모를 같게 한 후 분자를 더한다.",
    ],
    metadatas=[
        {"grade": 5, "unit": "도형", "topic": "넓이"},
        {"grade": 6, "unit": "도형", "topic": "피타고라스"},
        {"grade": 4, "unit": "수와연산", "topic": "분수"},
    ],
    ids=["math_001", "math_002", "math_003"]
)

# 검색
results = collection.query(
    query_texts=["삼각형 넓이 구하는 방법"],
    n_results=2,
    where={"grade": {"$gte": 4}}  # 4학년 이상 필터
)
print(results["documents"])
```

✅ **기대 출력**:
```
[['삼각형의 넓이는 밑변 곱하기 높이 나누기 2이다.', '피타고라스 정리: 직각삼각형에서 빗변의 제곱은 나머지 두 변의 제곱의 합과 같다.']]
```

> ⚠️ **주의**: `test_chromadb.py`는 ChromaDB 기본 임베딩(384차원)을 사용합니다.
> 이후 4단계의 `rag_service`는 HuggingFace 임베딩(768차원)을 사용하므로,
> 저장 경로를 `chroma_test_db`(테스트용)와 `chroma_db`(RAG 서비스용)로 **분리**했습니다.
> 만약 임베딩 차원 불일치 오류가 발생하면 해당 폴더를 삭제 후 재생성하세요.

---

## 4. RAG 파이프라인 구축

### 4-1. 전체 파이프라인

```
[도메인 문서]             [사용자 질문]
      │                      │
      ▼                      ▼
 DocumentLoader          Embedding
      │                      │
      ▼                      ▼
 TextSplitter          ChromaDB 검색
      │                      │
      ▼                      │
 Embedding + ChromaDB 저장   │
                             ▼
                    검색 결과 (Top-K)
                             │
                             ▼
                    프롬프트 조합
                    (질문 + 검색결과)
                             │
                             ▼
                    오픈소스 LLM 생성
                             │
                             ▼
                    [답변 출력]
```

### 4-2. 문서 로딩 및 분할

> 📌 섹션 4-2 ~ 4-4는 하나의 파일 `rag_pipeline.py`로 통합하여 저장합니다.
> 아래 코드들을 순서대로 이어 붙여 하나의 파일로 만드세요.

📁 **파일**: `rag_pipeline.py` (4-2 ~ 4-4 코드를 순서대로 합쳐서 저장)

> **이 파일의 역할**: LangChain DirectoryLoader로 교육과정 텍스트 파일을 로딩하고 RecursiveCharacterTextSplitter로 청크 분할하는 RAG 파이프라인의 첫 번째 단계입니다.

```python
"""교육과정 문서 로딩 및 청크 분할 — rag_pipeline.py (Part 1)"""
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, DirectoryLoader

# 텍스트 파일 로딩
loader = DirectoryLoader(
    "./curriculum_data/",
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)
documents = loader.load()
print(f"로딩된 문서: {len(documents)}개")

# 청크 분할 (한국어 최적화)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,          # 한국어: 500자 (영어보다 작게)
    chunk_overlap=50,        # 청크 간 중복 (문맥 유지)
    separators=["\n\n", "\n", ".", "。", " "],
    length_function=len,
)

chunks = text_splitter.split_documents(documents)
print(f"분할된 청크: {len(chunks)}개")
```

> ✏️ **이어서 작성**: Part 1 코드 아래에 Part 2 (섹션 4-3) 코드를 같은 들여쓰기 수준으로 이어 붙이세요.

### 4-3. 임베딩 + ChromaDB 저장

📁 **파일**: `rag_pipeline.py` (Part 2 — 4-2 코드 아래에 이어 붙이기)

> **이 파일의 역할**: HuggingFace 한국어 임베딩 모델(ko-sroberta)로 청크를 벡터화하여 ChromaDB에 영속 저장하는 파이프라인 두 번째 단계입니다.

> ⚠️ **이어 붙이기 주의**: 아래 코드를 Part 1 코드 **바로 아래(같은 들여쓰기 수준)**에 이어 붙이세요. Part 1의 코드 블록 안쪽에 들여쓰기하면 오류가 발생합니다.

```python
"""벡터 임베딩 + ChromaDB 저장 — rag_pipeline.py (Part 2)"""
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 한국어 임베딩 모델 (로컬에서도 사용 가능)
embedding_model = HuggingFaceEmbeddings(
    model_name="jhgan/ko-sroberta-multitask",  # 한국어 특화
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# ChromaDB에 벡터 저장 (컬렉션 이름은 영문 — rag_service와 동일하게)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db",
    collection_name="curriculum_math"  # rag_service/main.py와 이름 통일
)

print(f"벡터 저장 완료: {len(chunks)}개 청크")
```

> ✏️ **이어서 작성**: Part 2 코드 아래에 Part 3 (섹션 4-4) 코드를 같은 들여쓰기 수준으로 이어 붙이세요.

### 4-4. RAG Chain 구축 (LCEL)

📁 **파일**: `rag_pipeline.py` (Part 3 — 4-3 코드 아래에 이어 붙이기) → 완성 후 `python rag_pipeline.py` 실행

> **이 파일의 역할**: LangChain LCEL 문법으로 검색기(Retriever) + 프롬프트 + 오픈소스 LLM을 연결하여 질의응답을 수행하는 RAG 체인 완성 단계입니다.

```python
"""LangChain LCEL로 RAG 체인 구축 — rag_pipeline.py (Part 3)"""
import os
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import VLLMOpenAI

# 검색기
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

# LLM
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
llm = VLLMOpenAI(
    openai_api_base=LLM_BASE_URL,
    model_name="meta-llama/Llama-3.2-3B-Instruct",
    openai_api_key="not-needed",
    temperature=0.3,
)

# 프롬프트 템플릿
prompt = ChatPromptTemplate.from_template("""
당신은 도메인 전문가입니다.
아래 참고 자료를 바탕으로 사용자의 질문에 답변하세요.
참고 자료에 없는 내용은 "제공된 자료에서 확인되지 않습니다"라고 답하세요.

[참고 자료]
{context}

[질문]
{question}

[답변]
""")

# 컨텍스트 포맷팅 함수
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# RAG 체인 (LCEL)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ── 메인 실행 블록 ──────────────────────────────────
if __name__ == "__main__":
    answer = rag_chain.invoke("삼각형의 넓이는 어떻게 구하나요?")
    print(answer)
```

> ⚠️ **import 안전**: `if __name__ == "__main__":` 블록 안에 테스트 코드를 넣어야
> 다른 파일에서 `from rag_pipeline import rag_chain`처럼 임포트할 때 테스트 코드가 자동 실행되지 않습니다.

✅ 실행: `python rag_pipeline.py`

✅ **기대 출력** (LLM 응답은 매번 다를 수 있음):
```
로딩된 문서: 5개
분할된 청크: 5개
벡터 저장 완료: 5개 청크
삼각형의 넓이는 밑변 × 높이 ÷ 2로 구합니다.
예를 들어 밑변이 6cm이고 높이가 4cm인 삼각형의 넓이는
6 × 4 ÷ 2 = 12(cm²)입니다.
```

### 4-5. 교과별 RAG 분리

> 📖 **참고 코드** — 4-2~4-4의 `rag_pipeline.py`, `rag_service/main.py`에 이미 반영된 교과별 분리 패턴을 정리한 것입니다.
> 별도 파일을 만들 필요 없이, 구조를 이해하는 용도로 참고하세요.

```python
"""도메인별 독립 RAG 파이프라인 — 참고용 (별도 실행 불필요)"""

def create_subject_rag(subject_eng: str, data_dir: str):
    """도메인별 RAG 파이프라인 생성 (컬렉션 이름은 영문)"""
    # 1. 문서 로딩
    loader = DirectoryLoader(data_dir, glob="**/*.txt",
                            loader_cls=TextLoader,
                            loader_kwargs={"encoding": "utf-8"})
    docs = loader.load()

    # 2. 청크 분할
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # 3. 벡터 저장 (컬렉션 이름은 영문만 허용)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=f"curriculum_{subject_eng}",
        persist_directory="./chroma_db"
    )

    # 4. 체인 구축
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

# 도메인별 RAG 생성 (ChromaDB 컬렉션 이름은 영문만 허용)
subjects = {
    "korean":  "./data/korean/",
    "english": "./data/english/",
    "math":    "./data/math/",
    "social":  "./data/social/",
    "science": "./data/science/",
}

rag_chains = {}
for eng_name, path in subjects.items():
    rag_chains[eng_name] = create_subject_rag(eng_name, path)
    print(f"{eng_name} RAG 구축 완료")

# 사용
answer = rag_chains["math"].invoke("분수의 덧셈은 어떻게 하나요?")
print(answer)
```

---

## 5. 임베딩 모델 비교

### 5-1. 한국어 임베딩 모델 후보

| 모델 | 크기 | 한국어 성능 | 속도 |
|------|------|-----------|------|
| jhgan/ko-sroberta-multitask | 420MB | 상 | 빠름 |
| BM-K/KoSimCSE-roberta | 420MB | 상 | 빠름 |
| BAAI/bge-m3 | 2.2GB | 최상 (다국어) | 보통 |
| intfloat/multilingual-e5-large | 1.1GB | 상 | 보통 |

### 5-2. 비교 실험 코드

📁 **파일**: `compare_embeddings.py`로 저장 후 `python compare_embeddings.py` 실행

> **이 파일의 역할**: ko-sroberta와 KoSimCSE 등 한국어 임베딩 모델의 검색 유사도를 교육과정 쿼리로 비교 측정하는 실험 스크립트입니다.

```python
"""임베딩 모델 비교 — 교육과정 검색 정확도 측정 — compare_embeddings.py"""
from langchain_community.embeddings import HuggingFaceEmbeddings

models = {
    "ko-sroberta": "jhgan/ko-sroberta-multitask",
    "KoSimCSE": "BM-K/KoSimCSE-roberta",
}

test_queries = [
    ("삼각형 넓이 구하기", "삼각형의 넓이는 밑변 곱하기 높이 나누기 2이다."),
    ("분수 덧셈 방법", "분수의 덧셈은 통분하여 분모를 같게 한 후 분자를 더한다."),
]

for name, model_name in models.items():
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    # 간단한 유사도 테스트
    for query, expected in test_queries:
        q_vec = embeddings.embed_query(query)
        d_vec = embeddings.embed_query(expected)
        similarity = sum(a*b for a, b in zip(q_vec, d_vec))
        print(f"[{name}] '{query[:15]}...' → 유사도: {similarity:.4f}")
    print()
```

✅ **기대 출력** (유사도 수치는 모델 버전에 따라 소폭 다를 수 있음):
```
[ko-sroberta] '삼각형 넓이 구하기...' → 유사도: 0.8523
[ko-sroberta] '분수 덧셈 방법...' → 유사도: 0.8641

[KoSimCSE] '삼각형 넓이 구하기...' → 유사도: 0.7986
[KoSimCSE] '분수 덧셈 방법...' → 유사도: 0.8134
```

---

## 6. RAG API 서버

### 6-1. FastAPI(패스트에이피아이) RAG 서버

> 📁 **파일 위치**: `rag_service/main.py` — 실행 전 `rag_service/` 폴더와 `__init__.py`(빈 파일)를 먼저 생성하세요. (Quick Start Step 5 참고)

> **이 파일의 역할**: FastAPI 기반 RAG API 서버로, 도메인별 ChromaDB 컬렉션을 로딩하고 POST `/api/rag/ask` 엔드포인트를 통해 질의응답 서비스를 제공합니다.

```python
"""rag_service/main.py — RAG API 서버"""
import os
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.llms import VLLMOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

app = FastAPI(title="RAG 검색 서비스")

# ── 임베딩 모델 ──────────────────────────────────
embedding_model = HuggingFaceEmbeddings(
    model_name="jhgan/ko-sroberta-multitask",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# ── LLM ──────────────────────────────────────────
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
llm = VLLMOpenAI(
    openai_api_base=LLM_BASE_URL,
    model_name="meta-llama/Llama-3.2-3B-Instruct",
    openai_api_key="not-needed",
    temperature=0.3,
)

# ── 프롬프트 ─────────────────────────────────────
prompt = ChatPromptTemplate.from_template("""
당신은 도메인 전문가입니다.
아래 참고 자료를 바탕으로 사용자의 질문에 답변하세요.
참고 자료에 없는 내용은 "제공된 자료에서 확인되지 않습니다"라고 답하세요.

[참고 자료]
{context}

[질문]
{question}

[답변]
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ── 도메인별 RAG 체인 초기화 ────────────────────────
# ChromaDB 컬렉션 이름은 영문만 허용 → 영문 키로 통일
SUBJECT_KEYS = ["korean", "english", "math", "social", "science"]

# 한글 도메인명 → 영문 키 변환 (API 요청 시 한글/영문 둘 다 허용)
KO_TO_ENG = {
    "국어": "korean", "영어": "english", "수학": "math",
    "사회": "social", "과학": "science",
}  # 도메인에 맞게 수정 가능

rag_chains: dict = {}
for eng in SUBJECT_KEYS:
    collection = f"curriculum_{eng}"
    vectorstore = Chroma(
        collection_name=collection,
        embedding_function=embedding_model,
        persist_directory="./chroma_db",
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    rag_chains[eng] = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

# ── 요청/응답 모델 ───────────────────────────────
class RAGRequest(BaseModel):
    subject: str
    question: str
    top_k: int = 3

class RAGResponse(BaseModel):
    answer: str
    sources: list[str]
    subject: str

@app.post("/api/rag/ask", response_model=RAGResponse)
async def ask(req: RAGRequest) -> RAGResponse:
    # 한글이면 영문으로 변환, 영문이면 그대로 사용
    eng_key = KO_TO_ENG.get(req.subject, req.subject)
    chain = rag_chains.get(eng_key)
    if not chain:
        return RAGResponse(answer="해당 도메인 RAG가 없습니다", sources=[], subject=req.subject)

    # 검색 + 생성
    answer = chain.invoke(req.question)

    return RAGResponse(answer=answer, sources=[], subject=req.subject)

# ── 서버 실행 ──────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8004)
```

```bash
# 실행 방법 (둘 중 택 1)
python rag_service/main.py                          # 방법 1
uvicorn rag_service.main:app --port 8004 --reload   # 방법 2 (코드 수정 시 자동 반영)
# → http://localhost:8004/docs 에서 Swagger UI 확인
```

---

## 7. 실습 과제

### 과제 1: LangChain RAG 구축

```
목표: 수학 교육과정 문서로 RAG 파이프라인 구축
제출: RAG 질의응답 결과 3건 스크린샷

1. 수학 교육과정 텍스트 파일 5개 준비
2. LangChain DocumentLoader로 로딩
3. RecursiveCharacterTextSplitter로 청크 분할
4. ChromaDB에 벡터 저장
5. RAG Chain으로 질의응답 테스트
```

### 과제 2: FAISS vs LangChain 비교

```
목표: 같은 문서로 두 방식의 검색 품질 비교
제출: 비교 분석표 (검색 정확도, 코드량, 속도)
```

### 과제 3: RAG API 서버 구축

```
목표: FastAPI RAG 서버를 구축하고 API 호출 테스트
제출: API 테스트 결과 + curl 응답

1. FastAPI RAG 서버 실행 (port 8004)
2. POST /api/rag/ask 엔드포인트 구현
3. 도메인별 컬렉션 분리
4. API 호출 테스트
```

---

## 8. 실행 순서 (Quick Start)

> 처음 실행하는 분은 아래 순서대로 진행하세요.

```bash
# [터미널 1 — 사전 준비] (섹션 2-0에서 이미 완료했으면 생략)
mkdir -p ~/Projects/ai-education/langchain_rag
cd ~/Projects/ai-education/langchain_rag
python -m venv venv
source venv/bin/activate
pip install langchain langchain-community langchain-core langchain-text-splitters chromadb sentence-transformers fastapi uvicorn

# [터미널 1 — Step 1: 샘플 데이터 생성]
python create_sample_data.py       # 섹션 2-1의 코드

# [터미널 1 — Step 2: RAG 파이프라인 테스트]
python rag_pipeline.py             # 섹션 4-2~4-4 코드를 합친 파일

# [터미널 1 — Step 3: 임베딩 모델 비교 (선택)]
python compare_embeddings.py       # 섹션 5-2의 코드

# [터미널 2 — Step 4: vLLM 실행 (LLM 응답 생성 시)]
vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000

# [터미널 1 — Step 5: RAG API 서버]
mkdir -p rag_service               # rag_service 패키지 폴더 생성
touch rag_service/__init__.py      # 빈 파일 — Python 패키지 인식용

# 섹션 6의 코드를 rag_service/main.py 로 저장한 뒤 실행
python rag_service/main.py
# http://localhost:8004/docs 에서 Swagger UI 확인

# [별도 터미널 — Step 6: API 테스트]
curl -X POST http://localhost:8004/api/rag/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "삼각비가 뭔가요?", "subject": "수학"}'
```

> **Windows PowerShell**: `mkdir -Force` 대신 위의 `mkdir -p` 사용, `touch` 대신 `New-Item -ItemType File -Path rag_service\__init__.py -Force`, `source venv/bin/activate` 대신 `venv\Scripts\activate` 사용

---

## 9. 트러블슈팅

| 오류 메시지 | 원인 | 해결 방법 |
|-----------|------|----------|
| `ModuleNotFoundError: No module named 'chromadb'` | 패키지 미설치 | `pip install chromadb` |
| `sqlite3.OperationalError: table already exists` | ChromaDB 재실행 충돌 | `chroma_db/` 폴더 삭제 후 재실행 |
| `ConnectionRefusedError: [Errno 111] Connection refused` | LLM 서버 미실행 | 터미널 2에서 `vllm serve meta-llama/Llama-3.2-3B-Instruct --port 8000` 먼저 실행 |
| `torch.cuda.OutOfMemoryError` | 임베딩 모델 GPU(지피유, Graphics Processing Unit) 메모리 부족 | `model_kwargs={"device": "cpu"}` 설정으로 CPU 사용 |
| `UnicodeDecodeError` | 텍스트 파일 인코딩 문제 | `loader_kwargs={"encoding": "utf-8"}` 확인 |
| `HuggingFaceEmbeddings` 다운로드 느림 | 임베딩 모델 최초 다운로드 (~500MB) | 첫 실행 시 3~5분 대기. 이후 캐시 사용 |

---

> **이전 가이드와의 관계**: FAISS로 RAG 원리를 이해한 후, LangChain으로 프로덕션 수준으로 확장합니다.
> **다음 단계**: 통합 데모에서 평가 + RAG + 대화를 하나의 파이프라인으로 연결합니다.
