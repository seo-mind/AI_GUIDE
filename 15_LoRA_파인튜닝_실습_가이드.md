# LoRA 파인튜닝 실습 가이드 (오픈소스 LLM)

> ⚡ **AI 초보자를 위한 LoRA(로라, Low-Rank Adaptation) 개념 설명**
>
> **파인튜닝(Fine-tuning)이란?** 이미 학습된 AI 모델에 우리 목적에 맞는 데이터를 추가로 학습시키는 것입니다.
> Java로 비유하면, 이미 만들어진 라이브러리를 우리 프로젝트에 맞게 커스터마이징하는 것과 같습니다. Python으로 비유하면, pip으로 설치한 패키지를 수정하지 않고 서브클래싱하여 동작을 변경하는 것과 같습니다.
>
> **왜 LoRA인가?** 전체 모델(수십억 개 파라미터)을 다시 학습시키려면 엄청난 GPU 메모리와 시간이 필요합니다.
> LoRA는 모델의 핵심 가중치는 그대로 두고, 아주 작은 "어댑터(Adapter)"만 추가로 학습합니다.
> 마치 기존 Spring Boot 앱에 AOP로 기능을 추가하는 것처럼, 원본은 건드리지 않고 기능만 확장합니다. (Python에서는 데코레이터(@decorator) 패턴으로 원본 함수를 감싸 기능을 확장하는 것과 비슷합니다.)

> **목적**: 로컬 GPU(RTX 3090/4090) 환경에서 Llama 3.2-3B-Instruct로 LoRA 파인튜닝을 직접 체험해보기
> **모델**: [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) (HuggingFace, bfloat16 ~6GB)
> **필요 사양**: RAM 16GB 이상, 디스크 15GB 여유, GPU 필요 (VRAM 12GB 이상 권장)

---

## 0. 전체 구조 미리보기

```
[텍스트 분류 학습 데이터 10건]          [Llama 3.2-3B 베이스 모델]
     │                                       │
     ▼                                       ▼
┌──────────────┐                    ┌──────────────────┐
│ instruction  │                    │ 원본 가중치       │
│ 형식으로 변환 │                    │ (freeze, 고정)    │
└──────┬───────┘                    └────────┬─────────┘
       │                                     │
       ▼                                     ▼
┌──────────────┐                    ┌──────────────────┐
│ tokenize     │                    │ LoRA 어댑터 삽입  │
│ (토큰화)     │                    │ (r=8, alpha=16)   │
└──────┬───────┘                    └────────┬─────────┘
       │                                     │
       └──────────────┬──────────────────────┘
                      │
                      ▼
               ┌──────────────┐
               │ Trainer 학습  │
               │ (epoch=3)     │
               └──────┬───────┘
                      │
                      ▼
               ┌──────────────┐
               │ LoRA 어댑터   │  ← 저장: adapter_model.safetensors (~10MB)
               │ 저장          │
               └──────┬───────┘
                      │
                      ▼
               ┌──────────────┐
               │ 학습 전/후    │
               │ 답변 비교     │
               └──────────────┘
```

> **참고**: 이 연습은 로컬 GPU 환경에서 데이터 10건으로 3 epoch를 돌리는 **"체험" 수준**입니다.
> 3B 모델은 GPU에서 1건 학습에 **수 초**가 소요됩니다.
> 실제 성능 개선은 더 큰 모델(Llama 3.1-8B 등) + 대규모 데이터 환경에서 이루어집니다.

---

## 1. 환경 준비

### 1-1. 프로젝트 폴더 생성

```bash
mkdir -p ~/projects/lora-practice
cd ~/projects/lora-practice
```

> **Windows PowerShell 사용 시**: `mkdir -Force C:\Projects\lora-practice`

### 1-2. Python 가상환경 생성

```bash
python -m venv venv
source venv/bin/activate
```

> **Windows PowerShell 사용 시**: `venv\Scripts\activate`

### 1-3. 패키지 설치

```bash
pip install torch transformers peft datasets accelerate
```

| 패키지 | 용도 | 크기 |
|--------|------|------|
| torch | PyTorch (CUDA 버전 권장) | ~200MB |
| transformers | HuggingFace 모델 로딩/학습 | ~50MB |
| peft | LoRA/PEFT 어댑터 라이브러리 | ~5MB |
| datasets | 학습 데이터셋 관리 | ~10MB |
| accelerate | 학습 디바이스 추상화 (CPU/GPU 통합) | ~5MB |

> ✅ **기대 출력**:
> ```
> Collecting torch
>   Downloading torch-2.x.x-cp3xx-cp3xx-win_amd64.whl (xxx MB)
> Collecting transformers
> Collecting peft
> Collecting datasets
> Collecting accelerate
> ...
> Successfully installed torch-2.x.x transformers-4.x.x peft-0.x.x datasets-3.x.x accelerate-1.x.x ...
> ```
> 설치 완료까지 네트워크 속도에 따라 3~10분 소요됩니다.
> `ERROR: pip's dependency resolver` 경고는 무시해도 됩니다.

> **참고**: GPU 학습을 위해 PyTorch CUDA 버전이 필요합니다.
> `pip install torch --index-url https://download.pytorch.org/whl/cu121`로 CUDA 버전을 설치하세요.

---

## 2. Llama 3.2-3B 모델 다운로드

### 2-1. HuggingFace 로그인 (게이트 모델 접근)

Llama는 게이트(gated) 모델이므로 HuggingFace 토큰이 필요합니다.
모델 다운로드 전에 먼저 로그인을 수행합니다.

```bash
python -c "from huggingface_hub import login; login()"
```

> **토큰 발급 방법**:
> 1. [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) 접속
> 2. "New token" 클릭 → 이름 입력 → Role: `Read` 선택 → 생성
> 3. 생성된 `hf_...` 토큰을 위 코드의 `"hf_YOUR_TOKEN"` 자리에 붙여넣기
> 4. [Llama 모델 페이지](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)에서 라이선스 동의(Accept) 필요

### 2-2. HuggingFace에서 모델 다운로드

> 📁 **파일 위치**: `download_model.py`

> **이 파일의 역할**: HuggingFace에서 Llama 3.2-3B 모델과 토크나이저를 최초 1회 다운로드하여 로컬 캐시에 저장하는 스크립트입니다.

```python
"""
모델 다운로드 스크립트 — download_model.py

최초 1회 실행하면 자동 캐시됩니다 (~/.cache/huggingface/).
Llama 3.2-3B bfloat16 기준 약 6GB 다운로드.
"""

# HuggingFace 로그인 (Llama는 게이트 모델)
from huggingface_hub import login
login(token="hf_YOUR_TOKEN")  # https://huggingface.co/settings/tokens 에서 발급

from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"

print(f"[1/2] 토크나이저 다운로드: {MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print(f"[2/2] 모델 다운로드: {MODEL_NAME}")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",  # GPU에서는 bfloat16으로 로드됨
)

print(f"\n모델 로드 완료!")
print(f"  파라미터 수: {model.num_parameters():,}")
print(f"  모델 타입: {model.dtype}")
print(f"  디바이스: {model.device}")
```

```bash
python download_model.py
```

```
[1/2] 토크나이저 다운로드: meta-llama/Llama-3.2-3B-Instruct
[2/2] 모델 다운로드: meta-llama/Llama-3.2-3B-Instruct
모델 로드 완료!
  파라미터 수: 3,210,000,000  (← 약 32억 개)
  모델 타입: torch.bfloat16
  디바이스: cpu
```

> **참고**: 프로덕션 환경에서는 Llama 3.1-8B-Instruct (80억 파라미터) 등 더 큰 모델을 사용합니다.
> 연습에서 3B를 사용하는 이유는 단일 GPU에서도 빠르게 학습할 수 있는 크기이기 때문입니다.

---

## 3. 연습용 Fine-tuning(파인튜닝, 미세조정) 데이터셋

### 3-1. 텍스트 분류 instruction 형식 데이터 10건

`data/classify_train.json` 파일 생성:

```bash
mkdir -p data
```

```json
[
  {
    "instruction": "다음 텍스트의 감성을 분석하고 카테고리를 분류하세요.",
    "input": "## 텍스트\n이 제품 정말 최고입니다! 배송도 빠르고 품질도 기대 이상이에요. 다음에도 꼭 재구매할 예정입니다.\n\n## 평가 기준\n- positive: 긍정적 감성이 명확하게 드러남\n- neutral: 긍정과 부정이 혼재하거나 감성이 불분명\n- negative: 부정적 감성이 명확하게 드러남",
    "output": "## 분류 결과\n- 감성: positive\n- 근거: '최고', '기대 이상', '재구매'와 같은 강한 긍정 표현이 다수 포함되어 있으며, 배송과 품질 모두 만족을 표현함\n- 신뢰도: 높음"
  },
  {
    "instruction": "다음 텍스트의 감성을 분석하고 카테고리를 분류하세요.",
    "input": "## 텍스트\n제품은 괜찮은데 배송이 좀 늦었습니다. 포장 상태는 양호했고 기능은 설명대로입니다.\n\n## 평가 기준\n- positive: 긍정적 감성이 명확하게 드러남\n- neutral: 긍정과 부정이 혼재하거나 감성이 불분명\n- negative: 부정적 감성이 명확하게 드러남",
    "output": "## 분류 결과\n- 감성: neutral\n- 근거: 제품 자체에 대해서는 긍정적이나 배송 지연이라는 부정 요소가 혼재되어 있어 전체적으로 중립적 감성에 해당\n- 신뢰도: 중간"
  },
  {
    "instruction": "다음 텍스트의 감성을 분석하고 카테고리를 분류하세요.",
    "input": "## 텍스트\n완전 실망입니다. 사진과 전혀 다르고 품질도 형편없어요. 환불 요청합니다.\n\n## 평가 기준\n- positive: 긍정적 감성이 명확하게 드러남\n- neutral: 긍정과 부정이 혼재하거나 감성이 불분명\n- negative: 부정적 감성이 명확하게 드러남",
    "output": "## 분류 결과\n- 감성: negative\n- 근거: '실망', '전혀 다르고', '형편없어요', '환불 요청'과 같은 강한 부정 표현이 다수 포함됨\n- 신뢰도: 높음"
  },
  {
    "instruction": "다음 사용자 질문의 의도를 분류하세요.",
    "input": "## 질문\n비밀번호를 변경하고 싶은데 어디서 할 수 있나요?\n\n## 의도 카테고리\n- account: 계정 관련 (로그인, 비밀번호, 회원정보)\n- order: 주문 관련 (배송, 결제, 환불)\n- product: 제품 관련 (기능, 사양, 사용법)\n- general: 일반 문의",
    "output": "## 분류 결과\n- 의도: account\n- 근거: 비밀번호 변경은 계정 관리 영역에 해당하는 명확한 계정 관련 요청\n- 신뢰도: 높음"
  },
  {
    "instruction": "다음 사용자 질문의 의도를 분류하세요.",
    "input": "## 질문\n주문한 상품이 아직 안 왔는데 배송 현황을 확인할 수 있나요?\n\n## 의도 카테고리\n- account: 계정 관련 (로그인, 비밀번호, 회원정보)\n- order: 주문 관련 (배송, 결제, 환불)\n- product: 제품 관련 (기능, 사양, 사용법)\n- general: 일반 문의",
    "output": "## 분류 결과\n- 의도: order\n- 근거: 배송 현황 확인은 주문 관련 문의에 해당. '주문한 상품', '배송 현황'이 핵심 키워드\n- 신뢰도: 높음"
  },
  {
    "instruction": "다음 사용자 질문의 의도를 분류하세요.",
    "input": "## 질문\n이 블루투스 이어폰이 아이폰이랑 호환되나요?\n\n## 의도 카테고리\n- account: 계정 관련 (로그인, 비밀번호, 회원정보)\n- order: 주문 관련 (배송, 결제, 환불)\n- product: 제품 관련 (기능, 사양, 사용법)\n- general: 일반 문의",
    "output": "## 분류 결과\n- 의도: product\n- 근거: 제품의 호환성/기능에 대한 질문으로, 제품 사양 관련 문의에 해당\n- 신뢰도: 높음"
  },
  {
    "instruction": "다음 사용자 질문의 의도를 분류하세요.",
    "input": "## 질문\n영업시간이 어떻게 되나요?\n\n## 의도 카테고리\n- account: 계정 관련 (로그인, 비밀번호, 회원정보)\n- order: 주문 관련 (배송, 결제, 환불)\n- product: 제품 관련 (기능, 사양, 사용법)\n- general: 일반 문의",
    "output": "## 분류 결과\n- 의도: general\n- 근거: 영업시간 문의는 특정 카테고리에 속하지 않는 일반적 문의 사항\n- 신뢰도: 높음"
  },
  {
    "instruction": "다음 텍스트의 감성을 분석하고 카테고리를 분류하세요.",
    "input": "## 텍스트\n가격 대비 성능이 훌륭합니다. 디자인도 깔끔하고 무게도 가벼워서 휴대하기 좋아요. 충전 속도만 조금 아쉽지만 전반적으로 만족합니다.\n\n## 평가 기준\n- positive: 긍정적 감성이 명확하게 드러남\n- neutral: 긍정과 부정이 혼재하거나 감성이 불분명\n- negative: 부정적 감성이 명확하게 드러남",
    "output": "## 분류 결과\n- 감성: positive\n- 근거: '훌륭', '깔끔', '가벼워서', '만족'이라는 긍정 표현이 주를 이루며, 충전 속도에 대한 아쉬움은 부분적. 전체 톤은 긍정적\n- 신뢰도: 높음"
  },
  {
    "instruction": "다음 텍스트의 감성을 분석하고 카테고리를 분류하세요.",
    "input": "## 텍스트\n그냥 그래요.\n\n## 평가 기준\n- positive: 긍정적 감성이 명확하게 드러남\n- neutral: 긍정과 부정이 혼재하거나 감성이 불분명\n- negative: 부정적 감성이 명확하게 드러남",
    "output": "## 분류 결과\n- 감성: neutral\n- 근거: '그냥 그래요'는 특별한 긍정이나 부정 없이 무관심하거나 보통이라는 뉘앙스. 명확한 감성 방향이 없음\n- 신뢰도: 중간"
  },
  {
    "instruction": "다음 텍스트의 감성을 분석하고 카테고리를 분류하세요.",
    "input": "## 텍스트\n돈 아까워요. 한 달도 안 돼서 고장났고 AS 센터 전화도 안 받아요. 절대 추천하지 않습니다.\n\n## 평가 기준\n- positive: 긍정적 감성이 명확하게 드러남\n- neutral: 긍정과 부정이 혼재하거나 감성이 불분명\n- negative: 부정적 감성이 명확하게 드러남",
    "output": "## 분류 결과\n- 감성: negative\n- 근거: '돈 아까워', '고장', '전화도 안 받아요', '절대 추천하지 않습니다' 등 강한 부정 표현이 다수이며, 제품 품질과 AS 모두 불만족\n- 신뢰도: 높음"
  }
]
```

> **데이터 구조 설명**: 각 항목은 `instruction`(지시), `input`(텍스트+평가 기준), `output`(분류 결과+근거)으로 구성됩니다.
> 이 구조는 프로덕션 환경에서 더 큰 모델을 학습시킬 때도 **동일하게** 사용됩니다.

---

## 4. LoRA 설정 및 학습 코드

### 4-1. 핵심 파일 구조

```
lora-practice/
├── data/
│   └── classify_train.json       ← 위에서 만든 텍스트 분류 데이터 10건
├── download_model.py            ← 모델 다운로드
├── train_lora.py                ← LoRA 학습 메인 스크립트
├── test_before_after.py         ← 학습 전/후 비교 테스트
├── load_adapter.py              ← 어댑터 로드/교체 연습
└── outputs/
    └── classify_lora_3b/       ← 학습된 LoRA 어댑터 저장
```

### 4-2. LoRA 학습 스크립트 — `train_lora.py`

> 📁 **파일 위치**: `train_lora.py`

> **이 파일의 역할**: Llama 3.2-3B 베이스 모델에 LoRA 어댑터를 삽입하고, 분류 데이터로 파인튜닝을 실행한 뒤 학습된 어댑터를 저장하는 메인 학습 스크립트입니다.

```python
"""
LoRA Fine-Tuning 연습 — Llama 3.2-3B-Instruct (GPU)

※ 이 스크립트의 코드 구조, LoRA 설정 방식, Trainer 사용법은
   프로덕션 환경(8B, 70B 모델 등)에서도 동일하게 적용됩니다.
   바뀌는 것: 모델 크기(3B→8B), GPU 수(1→N), 데이터 규모(10건→수천건)
   바뀌지 않는 것: LoraConfig 구조, Trainer 파이프라인, 어댑터 저장/로드 방식
"""

import json
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset


# ============================================================
# 1. 설정값
# ============================================================
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
DATA_PATH = "data/classify_train.json"
OUTPUT_DIR = "outputs/classify_lora_3b"

# ── LoRA 하이퍼파라미터 ──
LORA_R = 8            # Rank: 일반적 권장값
LORA_ALPHA = 16       # Alpha: 일반적 권장값 (alpha = 2 * r)
LORA_DROPOUT = 0.05

# ── 학습 하이퍼파라미터 ──
NUM_EPOCHS = 3
BATCH_SIZE = 1
MAX_SEQ_LENGTH = 512  # 연습용 (프로덕션에서는 2048~4096)
LEARNING_RATE = 2e-4


# ============================================================
# 2. 데이터 로드 및 전처리
# ============================================================
def load_classify_data(data_path: str) -> list[dict]:
    """분류 데이터를 instruction 형식으로 로드"""
    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    formatted = []
    for item in raw_data:
        # Llama Chat 형식으로 변환
        text = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"당신은 텍스트 분류 전문가입니다. 주어진 기준에 따라 정확하게 분류하고 근거를 제공하세요.<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{item['instruction']}\n\n{item['input']}<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n{item['output']}<|eot_id|>"
        )
        formatted.append({"text": text})

    print(f"[데이터] {len(formatted)}건 로드 완료")
    return formatted


def tokenize_data(texts: list[dict], tokenizer) -> Dataset:
    """텍스트를 토큰으로 변환"""
    dataset = Dataset.from_list(texts)

    def tokenize_fn(examples):
        result = tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding="max_length",
        )
        # labels = input_ids (Causal LM은 다음 토큰 예측)
        result["labels"] = result["input_ids"].copy()
        # 패딩 토큰은 loss 계산에서 제외 (-100으로 마스킹)
        result["labels"] = [
            -100 if token == tokenizer.pad_token_id else token
            for token in result["labels"]
        ]
        return result

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    print(f"[토큰화] 완료 (시퀀스 길이: {MAX_SEQ_LENGTH})")
    return tokenized


# ============================================================
# 3. 모델 로드 + LoRA 적용
# ============================================================
def setup_model_with_lora():
    """베이스 모델에 LoRA 어댑터를 삽입"""

    # ── 토크나이저 로드 ──
    print(f"\n[모델] 토크나이저 로드: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── 베이스 모델 로드 ──
    print(f"[모델] 베이스 모델 로드: {MODEL_NAME}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        # trust_remote_code not needed for Llama,
        torch_dtype=torch.bfloat16,  # GPU에서는 bfloat16 사용
        device_map="auto"
    )

    # ── LoRA 설정 ──
    # 이 설정 구조는 더 큰 모델에서도 동일하게 사용됩니다
    lora_config = LoraConfig(
        r=LORA_R,                    # 8: 일반적 권장값
        lora_alpha=LORA_ALPHA,       # 16: 일반적 권장값
        lora_dropout=LORA_DROPOUT,
        target_modules=[             # Llama 아키텍처의 어텐션 레이어
            "q_proj",                # Query projection
            "k_proj",                # Key projection
            "v_proj",                # Value projection
            "o_proj",                # Output projection
        ],
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )

    # ── LoRA 어댑터 삽입 ──
    model = get_peft_model(model, lora_config)

    # 학습 가능한 파라미터 확인
    model.print_trainable_parameters()
    # 출력 예: trainable params: 1,572,864 || all params: 1,201,572,864 || trainable%: 0.1309

    return model, tokenizer


# ============================================================
# 4. 학습 실행
# ============================================================
def train():
    """LoRA 파인튜닝 실행"""

    # 모델 + LoRA 준비
    model, tokenizer = setup_model_with_lora()

    # 데이터 준비
    texts = load_classify_data(DATA_PATH)
    dataset = tokenize_data(texts, tokenizer)

    # ── 학습 설정 ──
    # 프로덕션에서도 TrainingArguments 구조는 동일
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,      # PoC 기준: 1
        learning_rate=LEARNING_RATE,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=2,
        remove_unused_columns=False,
        # GPU 환경 설정
        bf16=True,                                    # bfloat16 사용 (GPU 필요)
    )

    # ── Data Collator ──
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM이므로 MLM 비활성화
    )

    # ── Trainer 생성 및 학습 ──
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    print("\n" + "=" * 60)
    print("LoRA 파인튜닝 시작")
    print(f"  모델: {MODEL_NAME}")
    print(f"  LoRA: r={LORA_R}, alpha={LORA_ALPHA}")
    print(f"  데이터: {len(dataset)}건, Epoch: {NUM_EPOCHS}")
    print(f"  디바이스: GPU")
    print("=" * 60)
    print("\n⏳ GPU 학습이 진행됩니다. 10건 데이터는 수 분 내에 완료됩니다.")
    print("   Ctrl+C로 중단해도 중간 체크포인트가 저장됩니다.\n")

    trainer.train()

    # ── LoRA 어댑터만 저장 ──
    # 원본 모델(수 GB)은 저장하지 않고, 어댑터(~10MB)만 저장
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"\n{'=' * 60}")
    print(f"학습 완료! LoRA 어댑터 저장 위치: {OUTPUT_DIR}")
    print(f"{'=' * 60}")

    # 저장된 파일 확인
    output_path = Path(OUTPUT_DIR)
    for f in sorted(output_path.glob("*")):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name} ({size_mb:.1f} MB)")


# ── 실행 ──
if __name__ == "__main__":
    train()
```

> ✅ **기대 출력** (학습 시작~완료):
> ```
> [모델] 토크나이저 로드: meta-llama/Llama-3.2-3B-Instruct
> [모델] 베이스 모델 로드: meta-llama/Llama-3.2-3B-Instruct
> trainable params: 1,572,864 || all params: 1,201,572,864 || trainable%: 0.1309
> [데이터] 10건 로드 완료
> [토큰화] 완료 (시퀀스 길이: 512)
>
> ============================================================
> LoRA 파인튜닝 시작
>   모델: meta-llama/Llama-3.2-3B-Instruct
>   LoRA: r=8, alpha=16
>   데이터: 10건, Epoch: 3
>   디바이스: CPU (연습용)
> ============================================================
>
> ⏳ CPU 학습은 느립니다. 1 epoch에 수 분~십수 분 소요될 수 있습니다.
>    Ctrl+C로 중단해도 중간 체크포인트가 저장됩니다.
>
> {'loss': 3.2451, 'grad_norm': 1.234, 'learning_rate': 0.0002, 'epoch': 0.1}
> {'loss': 2.8763, 'grad_norm': 0.987, 'learning_rate': 0.00019, 'epoch': 0.2}
> ...
> {'loss': 0.4521, 'grad_norm': 0.123, 'learning_rate': 0.00001, 'epoch': 3.0}
>  [30/30 xx:xx, Epoch 3/3]
>
> ============================================================
> 학습 완료! LoRA 어댑터 저장 위치: outputs/classify_lora_3b
> ============================================================
>   adapter_config.json (0.0 MB)
>   adapter_model.safetensors (6.3 MB)
>   special_tokens_map.json (0.0 MB)
>   tokenizer_config.json (0.0 MB)
> ```
> loss 값이 epoch가 진행될수록 감소하면 정상입니다 (3.x -> 2.x -> ... -> 0.x).
> `trainable%: 0.1309`는 전체 파라미터의 0.13%만 학습한다는 의미입니다.

> **CPU 학습 소요 시간 안내**:
> - 데이터 10건, 3 epoch: 약 **10~30분** (PC 사양에 따라 다름)
> - 체험 목적이라면 데이터 2건, 1 epoch로 축소: 약 **2~5분**
> - 데이터 축소 방법: `classify_train.json`에서 처음 2건만 남기기

---

## 5. 학습 전/후 답변 비교 테스트

### 5-1. 비교 테스트 스크립트 — `test_before_after.py`

> 📁 **파일 위치**: `test_before_after.py`

> **이 파일의 역할**: 동일한 텍스트 분류 요청에 대해 베이스 모델(학습 전)과 LoRA 어댑터 적용 모델(학습 후)의 답변을 나란히 비교하여 파인튜닝 효과를 확인하는 테스트 스크립트입니다.

```python
"""
학습 전/후 답변 비교 테스트

목적: LoRA 어댑터 적용 전/후로 모델의 분류 답변이 어떻게 달라지는지 확인
※ 3B + 10건 학습으로는 극적인 변화를 기대하기 어렵습니다.
   "어댑터 로드 → 추론 → 비교"라는 파이프라인 구조를 익히는 것이 핵심입니다.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


# ============================================================
# 설정
# ============================================================
MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
ADAPTER_PATH = "outputs/classify_lora_3b"

# 테스트용 분류 요청 (학습 데이터에 없는 새로운 텍스트)
TEST_PROMPT = """다음 텍스트의 감성을 분석하고 카테고리를 분류하세요.

## 텍스트
사용법이 직관적이고 설정도 간편해서 좋습니다. 다만 가끔 앱이 멈추는 현상이 있어서 업데이트가 필요할 것 같아요.

## 평가 기준
- positive: 긍정적 감성이 명확하게 드러남
- neutral: 긍정과 부정이 혼재하거나 감성이 불분명
- negative: 부정적 감성이 명확하게 드러남"""


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    """모델로 응답 생성"""
    messages = [
        {
            "role": "system",
            "content": "당신은 텍스트 분류 전문가입니다. "
                       "주어진 기준에 따라 정확하게 분류하고 근거를 제공하세요."
        },
        {"role": "user", "content": prompt},
    ]

    # Chat 템플릿 적용
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(input_text, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    # 입력 부분 제외하고 생성된 부분만 추출
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    print("=" * 60)
    print("학습 전/후 답변 비교 테스트")
    print("=" * 60)

    # ── 1. 베이스 모델 (학습 전) ──
    print("\n[1/3] 베이스 모델 로드 중...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float32
    )

    print("[1/3] 학습 전 답변 생성 중... (수십 초 소요)")
    before_answer = generate_response(base_model, tokenizer, TEST_PROMPT)

    print(f"\n{'─' * 40}")
    print("[학습 전] 베이스 모델 답변:")
    print(f"{'─' * 40}")
    print(before_answer)

    # ── 2. LoRA 어댑터 적용 (학습 후) ──
    print(f"\n[2/3] LoRA 어댑터 로드 중... ({ADAPTER_PATH})")
    lora_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

    print("[2/3] 학습 후 답변 생성 중... (수십 초 소요)")
    after_answer = generate_response(lora_model, tokenizer, TEST_PROMPT)

    print(f"\n{'─' * 40}")
    print("[학습 후] LoRA 적용 모델 답변:")
    print(f"{'─' * 40}")
    print(after_answer)

    # ── 3. 비교 요약 ──
    print(f"\n{'=' * 60}")
    print("비교 요약")
    print(f"{'=' * 60}")
    print(f"  베이스 모델 답변 길이: {len(before_answer)}자")
    print(f"  LoRA 적용 답변 길이:  {len(after_answer)}자")
    print(f"\n  ※ 3B + 10건 학습이므로 극적인 차이가 없을 수 있습니다.")
    print(f"  ※ 프로덕션에서는 32B + 수천건 학습으로 QWK 0.9243 이상을 달성합니다.")
    print(f"  ※ 이 테스트의 핵심은 '어댑터 로드 → 추론' 파이프라인 구조의 이해입니다.")


if __name__ == "__main__":
    main()
```

> ✅ **기대 출력** (`python test_before_after.py`):
> ```
> ============================================================
> 학습 전/후 답변 비교 테스트
> ============================================================
>
> [1/3] 베이스 모델 로드 중...
> [1/3] 학습 전 답변 생성 중... (수십 초 소요)
>
> ────────────────────────────────────────
> [학습 전] 베이스 모델 답변:
> ────────────────────────────────────────
> (베이스 모델의 일반적인 응답 — 텍스트 분류 형식을 따르지 않을 수 있음)
>
> [2/3] LoRA 어댑터 로드 중... (outputs/classify_lora_3b)
> [2/3] 학습 후 답변 생성 중... (수십 초 소요)
>
> ────────────────────────────────────────
> [학습 후] LoRA 적용 모델 답변:
> ────────────────────────────────────────
> ## 텍스트 분류 결과
> - 점수: 2점
> - 근거: ...
> - 피드백: ...
> (학습 데이터의 텍스트 분류 형식을 따르는 응답이 나오면 학습 효과가 있는 것)
>
> ============================================================
> 비교 요약
> ============================================================
>   베이스 모델 답변 길이: 187자
>   LoRA 적용 답변 길이:  243자
>
>   ※ 3B + 10건 학습이므로 극적인 차이가 없을 수 있습니다.
>   ※ 프로덕션에서는 32B + 수천건 학습으로 QWK 0.9243 이상을 달성합니다.
>   ※ 이 테스트의 핵심은 '어댑터 로드 → 추론' 파이프라인 구조의 이해입니다.
> ```
> 학습 후 답변이 `## 텍스트 분류 결과` / `- 점수:` / `- 근거:` / `- 피드백:` 형식을 따르면 학습 효과가 나타난 것입니다.
> 3B + 10건 학습에서는 형식이 불완전할 수 있으며, 이는 정상입니다.

---

## 6. LoRA 어댑터 저장/로드/교체

### 6-1. 어댑터 관리 스크립트 — `load_adapter.py`

> 📁 **파일 위치**: `load_adapter.py`

> **이 파일의 역할**: 저장된 LoRA 어댑터의 구조를 확인하고, 베이스 모델에 어댑터를 로드/비활성화/재활성화하는 교체 패턴을 시연하는 스크립트입니다.

```python
"""
LoRA 어댑터 저장/로드/교체 연습

핵심 개념:
- 베이스 모델(3B or 32B)은 하나만 메모리에 로드
- 용도별 LoRA 어댑터(텍스트 분류, 문항생성, 튜터 등)를 교체하며 사용
- 어댑터는 ~10MB 크기로, 교체 시간은 밀리초 단위

이 패턴은 프로덕션에서 vLLM의 --enable-lora 옵션으로 구현됩니다.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig


MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"


# ============================================================
# 1. 어댑터 저장 구조 확인
# ============================================================
def inspect_adapter(adapter_path: str):
    """저장된 LoRA 어댑터의 구조를 확인"""
    print(f"\n[어댑터 확인] {adapter_path}")

    # PeftConfig에서 설정 읽기
    config = PeftConfig.from_pretrained(adapter_path)
    print(f"  베이스 모델: {config.base_model_name_or_path}")
    print(f"  LoRA Rank (r): {config.r}")
    print(f"  LoRA Alpha: {config.lora_alpha}")
    print(f"  Target Modules: {config.target_modules}")
    print(f"  Task Type: {config.task_type}")

    # 파일 크기 확인
    from pathlib import Path
    adapter_dir = Path(adapter_path)
    total_size = 0
    for f in adapter_dir.glob("*"):
        size_mb = f.stat().st_size / (1024 * 1024)
        if size_mb > 0.01:  # 10KB 이상만 표시
            print(f"  파일: {f.name} ({size_mb:.2f} MB)")
            total_size += size_mb
    print(f"  전체 어댑터 크기: {total_size:.2f} MB")
    print(f"  (참고: 베이스 모델 크기: ~4,800 MB)")


# ============================================================
# 2. 어댑터 로드 및 교체
# ============================================================
def demo_adapter_loading():
    """어댑터 로드 및 교체 시연"""

    # ── 베이스 모델 1회 로드 (메모리에 상주) ──
    print("\n[Step 1] 베이스 모델 로드 (1회만 수행)")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float32
    )
    print(f"  베이스 모델 메모리: {base_model.num_parameters():,} 파라미터")

    # ── 분류 어댑터 로드 ──
    scoring_adapter_path = "outputs/classify_lora_3b"
    print(f"\n[Step 2] 분류 어댑터 로드: {scoring_adapter_path}")

    import time
    start = time.time()
    scoring_model = PeftModel.from_pretrained(base_model, scoring_adapter_path)
    elapsed = time.time() - start
    print(f"  어댑터 로드 시간: {elapsed:.3f}초")

    # ── 텍스트 분류 추론 ──
    print("\n[Step 3] 분류 어댑터로 추론")
    test_input = "[|user|]다음 답안을 텍스트 분류하세요: '읽기는 소통이다.'[|endofturn|]\n[|assistant|]"
    inputs = tokenizer(test_input, return_tensors="pt")
    with torch.no_grad():
        outputs = scoring_model.generate(
            **inputs, max_new_tokens=100, pad_token_id=tokenizer.eos_token_id
        )
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"  응답: {result[:200]}...")

    # ── 어댑터 비활성화 (베이스 모델로 복귀) ──
    print("\n[Step 4] 어댑터 비활성화 → 베이스 모델로 복귀")
    scoring_model.disable_adapter_layers()
    print("  어댑터 비활성화 완료 (원본 모델 상태)")

    # ── 어댑터 재활성화 ──
    print("\n[Step 5] 어댑터 재활성화")
    scoring_model.enable_adapter_layers()
    print("  어댑터 재활성화 완료 (LoRA 적용 상태)")

    print(f"\n{'=' * 60}")
    print("어댑터 교체 패턴 요약:")
    print(f"{'=' * 60}")
    print("""
  프로덕션 환경에서의 어댑터 교체 흐름 (vLLM):

  [Llama 8B 베이스 모델] ← 메모리에 1회 로드 (~16GB)
       │
       ├─ [분류 LoRA]     → outputs/classify_lora/   (~100MB)
       ├─ [생성 LoRA]     → outputs/generate_lora/   (~100MB)
       ├─ [챗봇 LoRA]     → outputs/chatbot_lora/    (~100MB)
       └─ [요약 LoRA]     → outputs/summarize_lora/  (~100MB)

  vLLM 서버 실행:
  python -m vllm.entrypoints.openai.api_server \\
      --model meta-llama/Llama-3.1-8B-Instruct \\
      --enable-lora \\
      --lora-modules classify=outputs/classify_lora/ \\
                     generate=outputs/generate_lora/ \\
      --max-lora-rank 8

  API 호출 시 model 파라미터로 어댑터 선택:
  {"model": "classify", ...}  → 분류 어댑터 사용
  {"model": "generate", ...}  → 생성 어댑터 사용
    """)


# ── 실행 ──
if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "inspect":
        # python load_adapter.py inspect outputs/classify_lora_3b
        adapter_path = sys.argv[2] if len(sys.argv) > 2 else "outputs/classify_lora_3b"
        inspect_adapter(adapter_path)
    else:
        demo_adapter_loading()
```

> ✅ **기대 출력** (`python load_adapter.py inspect outputs/classify_lora_3b`):
> ```
> [어댑터 확인] outputs/classify_lora_3b
>   베이스 모델: meta-llama/Llama-3.2-3B-Instruct
>   LoRA Rank (r): 8
>   LoRA Alpha: 16
>   Target Modules: {'q_proj', 'k_proj', 'v_proj', 'o_proj'}
>   Task Type: CAUSAL_LM
>   파일: adapter_model.safetensors (6.29 MB)
>   전체 어댑터 크기: 6.29 MB
>   (참고: 베이스 모델 크기: ~4,800 MB)
> ```

> ✅ **기대 출력** (`python load_adapter.py`):
> ```
> [Step 1] 베이스 모델 로드 (1회만 수행)
>   베이스 모델 메모리: 1,201,572,864 파라미터
>
> [Step 2] 분류 어댑터 로드: outputs/classify_lora_3b
>   어댑터 로드 시간: 0.234초
>
> [Step 3] 분류 어댑터로 추론
>   응답: (텍스트 분류 관련 응답 텍스트)...
>
> [Step 4] 어댑터 비활성화 → 베이스 모델로 복귀
>   어댑터 비활성화 완료 (원본 모델 상태)
>
> [Step 5] 어댑터 재활성화
>   어댑터 재활성화 완료 (LoRA 적용 상태)
>
> ============================================================
> 어댑터 교체 패턴 요약:
> ============================================================
> (vLLM 어댑터 교체 흐름 설명 출력)
> ```
> 어댑터 로드 시간이 1초 미만이면 정상입니다. 이 빠른 교체 속도가 LoRA의 핵심 장점입니다.

---

## 7. 실행 순서

```
터미널: LoRA 파인튜닝 실습
─────────────────────────────
cd ~/projects/lora-practice
source venv/bin/activate

# Step 1: 모델 다운로드 (최초 1회, ~6GB)
python download_model.py
#   → 기대: "모델 로드 완료!" + "파라미터 수: 3,210,000,000" 출력

# Step 2: LoRA 파인튜닝 실행
#   ※ GPU에서 10건 × 3epoch ≈ 2~5분 소요
#   ※ 체험만 하려면 classify_train.json을 2건으로 줄이고 epoch=1로 변경
python train_lora.py
#   → 기대: loss 값이 점차 감소 (3.x → 0.x), "학습 완료!" 메시지 출력

# Step 3: 학습 전/후 답변 비교
python test_before_after.py
#   → 기대: 학습 전/후 답변이 나란히 출력, 학습 후 텍스트 분류 형식 등장

# Step 4: 어댑터 구조 확인
python load_adapter.py inspect outputs/classify_lora_3b
#   → 기대: LoRA Rank 8, Alpha 16, 어댑터 크기 ~6MB 확인

# Step 5: 어댑터 로드/교체 시연
python load_adapter.py
#   → 기대: 어댑터 로드 시간 < 1초, 비활성화/재활성화 성공
```

> **빠른 체험을 원하는 경우**: `train_lora.py`에서 `NUM_EPOCHS = 1`로 변경하고,
> `classify_train.json`에서 처음 2건만 남기면 **2~5분** 안에 학습이 완료됩니다.

---

## 8. 프로덕션 환경 확장 시 변경 사항

이 연습 코드에서 프로덕션 환경으로 전환할 때 바뀌는 부분:

| 구분 | 연습 (지금) | 프로덕션 |
|------|-----------|---------|
| **LLM(엘엘엠, Large Language Model)** | Llama 3.2-3B-Instruct (bf16, GPU 1장) | Llama 3.1-8B-Instruct (bf16, 멀티 GPU) |
| **GPU** | RTX 3090/4090 1장 | A100/H100 x N장 |
| **데이터** | 텍스트 분류 10건 (연습용 JSON) | 수천~수만 건 (JSONL) |
| **LoRA Rank** | 8 | 8~16 |
| **LoRA Alpha** | 16 | 16~32 |
| **BatchSize** | 1 | 1 (gradient_accumulation 4~8) |
| **MaxTokenLength** | 512 (메모리 절약) | 2,048~4,096 |
| **Epoch(에포크, 전체 데이터 1회 학습)** | 3 (체험용) | 3~10 (데이터 양에 따라) |
| **학습 시간** | 2~5분 (GPU) | 1~7시간 (멀티 GPU) |
| **어댑터 크기** | ~10MB | ~100MB |
| **서빙** | Python 직접 추론 | vLLM + --enable-lora |
| **정밀도** | bfloat16 | bfloat16 |

**바뀌지 않는 것** (연습에서 그대로 프로덕션으로 가져가는 것):

- **LoraConfig 구조**: `r`, `alpha`, `target_modules`, `task_type` 설정 방식
- **데이터 형식**: instruction / input / output 구조 (Chat Format)
- **Trainer 파이프라인**: HuggingFace Trainer 기반 학습 흐름
- **어댑터 저장/로드**: `save_pretrained()` → `PeftModel.from_pretrained()`
- **어댑터 교체 패턴**: 베이스 모델 1개 + 용도별 어댑터 N개 교체
- **코드 구조**: 설정 → 데이터 로드 → 모델+LoRA → Trainer → 저장

> **핵심 메시지**: 이 연습에서 작성한 코드의 **뼈대(구조)**는 8B + 멀티 GPU 환경에서도 동일합니다.
> 바뀌는 것은 **규모**(모델 크기, 데이터 양, GPU)뿐이고,
> LoRA 설정 방식, 어댑터 교체 패턴, Trainer 사용법은 그대로 가져갑니다.

---

## 9. 연습 후 심화 과제

| 단계 | 과제 | 핵심 학습 |
|:----:|------|----------|
| 1 | 학습 데이터를 20건으로 늘려보기 | 데이터 양이 학습 결과에 미치는 영향 |
| 2 | `NUM_EPOCHS`를 1, 3, 5로 바꿔보기 | epoch 수에 따른 loss 변화 관찰 |
| 3 | `LORA_R`을 4, 8, 16으로 바꿔보기 | Rank가 학습 파라미터 수에 미치는 영향 |
| 4 | `target_modules`에 `"gate_proj"`, `"up_proj"` 추가해보기 | 더 많은 레이어에 LoRA 적용 시 효과 |
| 5 | 콘텐츠 생성용 데이터 10건 만들어 별도 어댑터 학습 | 용도별 어댑터 분리 패턴 체험 |
| 6 | 분류+생성 어댑터를 번갈아 로드하며 추론 | 어댑터 핫스왑 패턴 실습 |
| 7 | RAG(래그, Retrieval-Augmented Generation) 연습 가이드와 결합하여 RAG+LoRA 파이프라인 구성 | 검색증강 + 파인튜닝 통합 |
| 8 | Google Colab (무료 T4 GPU)에서 동일 코드 실행 | GPU 환경에서의 속도 차이 체감 |

---

## 10. 자주 묻는 질문 (FAQ)

### Q1: 10건만 학습해도 의미가 있나요?

> 이 연습의 목적은 성능 개선이 아니라 **파이프라인 구조의 이해**입니다.
> LoRA 설정 → 데이터 준비 → Trainer 학습 → 어댑터 저장/로드라는 **전체 흐름**을
> 직접 실행해보는 것이 핵심입니다. 성능은 더 많은 데이터와 더 큰 모델로 확보합니다.

### Q2: 3B로 학습한 어댑터를 8B에 적용할 수 있나요?

> **아니요.** LoRA 어댑터는 특정 모델의 가중치 구조에 종속됩니다.
> 3B용 어댑터는 3B에만, 8B용 어댑터는 8B에만 사용 가능합니다.
> 다만 **학습 데이터와 코드 구조**는 그대로 재사용할 수 있습니다.

### Q3: Llama 모델에 `trust_remote_code=True`가 필요한가요?

> **아니요.** Llama 모델은 HuggingFace의 표준 아키텍처를 사용하므로 이 옵션이 필요하지 않습니다.
> 커스텀 아키텍처를 사용하는 모델(예: 일부 한국어 모델)에서만 필요합니다.

### Q4: 어댑터 파일이 너무 작은데 (10MB), 정상인가요?

> **정상입니다.** LoRA의 핵심 장점이 바로 이것입니다.
> 전체 모델(3B = ~6GB)의 0.1%만 학습하므로, 어댑터는 매우 작습니다.
> 8B 모델에서도 어댑터는 ~100MB 수준으로, 베이스 모델(~16GB) 대비 극히 작습니다.
> 이 덕분에 용도별 어댑터를 여러 개 만들어 교체하는 전략이 가능합니다.

---

## 11. 트러블슈팅 (Troubleshooting)

### 11-1. CUDA Out of Memory (GPU 메모리 부족)

```
torch.cuda.OutOfMemoryError: CUDA out of memory.
Tried to allocate XX.XX GiB (GPU 0; XX.XX GiB total capacity)
```

**원인**: GPU 메모리가 모델 + 학습 데이터를 감당하지 못하는 경우입니다.

**해결 방법**:
- `MAX_SEQ_LENGTH`를 줄입니다 (4000 -> 2048 -> 1024 -> 512)
- `per_device_train_batch_size`를 1로 설정합니다
- `torch_dtype`을 `torch.bfloat16` 또는 `torch.float16`으로 변경합니다
- `gradient_checkpointing=True`를 TrainingArguments에 추가합니다
- 이 연습(CPU 환경)에서는 발생하지 않으며, GPU 환경에서 주로 발생합니다

```python
# 메모리 절약 설정 예시
training_args = TrainingArguments(
    ...
    gradient_checkpointing=True,       # 메모리 절약 (속도 약간 감소)
    fp16=True,                          # 또는 bf16=True (GPU 지원 시)
    per_device_train_batch_size=1,
)
```

---

### 11-2. 모델 다운로드 시 접근 거부

```
HTTP Error 403: Forbidden
```

**원인**: Llama는 게이트 모델로, HuggingFace에서 라이선스 동의가 필요합니다.

**해결 방법**:
1. [Llama 모델 페이지](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)에서 라이선스 동의
2. HuggingFace 토큰으로 로그인: `huggingface-cli login`

---

### 11-3. 데이터 형식 오류 — JSON 파싱 실패

```
json.decoder.JSONDecodeError: Expecting ',' delimiter: line XX column XX (char XXXX)
```

**원인**: `classify_train.json` 파일의 JSON 형식이 올바르지 않은 경우입니다.

**해결 방법**:
- JSON 파일의 마지막 항목 뒤에 쉼표(`,`)가 없는지 확인합니다
- 문자열 내부의 줄바꿈이 `\n`으로 이스케이프되어 있는지 확인합니다
- 한글 인코딩이 UTF-8인지 확인합니다 (메모장에서 저장 시 "UTF-8" 선택)
- VS Code에서 JSON 유효성을 검사합니다 (빨간 밑줄 확인)

```bash
# JSON 유효성 검사 (Python으로 간단히 확인)
python -c "import json; json.load(open('data/classify_train.json', encoding='utf-8')); print('JSON OK')"
```

---

### 11-4. 학습 중 Loss가 감소하지 않음 (학습 발산)

```
{'loss': 3.2451, 'epoch': 0.1}
{'loss': 3.3892, 'epoch': 0.2}
{'loss': 3.5127, 'epoch': 0.3}   ← loss가 오히려 증가
```

**원인**: 학습률(learning_rate)이 너무 높거나, 데이터 형식이 잘못되었을 수 있습니다.

**해결 방법**:
- `LEARNING_RATE`를 낮춥니다: `2e-4` -> `1e-4` -> `5e-5`
- 데이터의 `instruction`, `input`, `output` 필드가 올바른지 확인합니다
- `LORA_ALPHA`를 조정합니다 (일반적으로 `alpha = 2 * r` 권장)
- 데이터가 1~2건으로 너무 적으면 loss가 불안정할 수 있습니다 (5건 이상 권장)

---

### 11-5. 체크포인트 저장 실패 — 디스크 공간 부족

```
OSError: [Errno 28] No space left on device
```

**원인**: 학습 중간 체크포인트가 디스크를 가득 채운 경우입니다.

**해결 방법**:
- `save_total_limit=2`로 보관 체크포인트 수를 제한합니다 (이미 설정됨)
- `save_strategy="epoch"` 대신 `save_strategy="no"`로 중간 저장을 비활성화합니다
- 이전 학습의 `outputs/` 폴더에서 불필요한 `checkpoint-*` 폴더를 삭제합니다
- 최소 5GB 여유 공간을 확보합니다

```bash
# 이전 체크포인트 정리
rm -rf outputs/classify_lora_3b/checkpoint-*
```

---

### 11-6. `peft` 또는 `transformers` 버전 호환성 오류

```
ImportError: cannot import name 'TaskType' from 'peft'
# 또는
AttributeError: 'ExaoneForCausalLM' object has no attribute 'prepare_inputs_for_generation'
```

**원인**: 패키지 버전이 너무 낮거나 서로 호환되지 않는 경우입니다.

**해결 방법**:
```bash
# 최신 버전으로 업그레이드
pip install --upgrade transformers peft accelerate

# 권장 최소 버전
# transformers >= 4.40.0
# peft >= 0.10.0
# torch >= 2.1.0

# 현재 설치 버전 확인
pip show transformers peft torch
```

---

### 11-7. 학습 후 어댑터 로드 실패

```
ValueError: Can't find 'adapter_config.json' at 'outputs/classify_lora_3b'
# 또는
OSError: Error no file named adapter_model.safetensors found in directory outputs/classify_lora_3b
```

**원인**: 학습이 완료되기 전에 중단되었거나, 어댑터 저장 경로가 잘못된 경우입니다.

**해결 방법**:
- `outputs/classify_lora_3b/` 폴더에 `adapter_config.json`과 `adapter_model.safetensors`가 있는지 확인합니다
- 학습이 중단된 경우 `checkpoint-*` 폴더 안에 어댑터가 저장되어 있을 수 있습니다
- 경로에 한글이나 공백이 포함되어 있으면 문제가 발생할 수 있으므로 영문 경로를 사용합니다

```bash
# 어댑터 파일 존재 확인
ls outputs\classify_lora_3b\adapter_config.json
ls outputs\classify_lora_3b\adapter_model.safetensors

# 체크포인트 폴더에서 어댑터 확인 (학습 중단 시)
ls outputs\classify_lora_3b\checkpoint-*\adapter_config.json
```

---

### 11-8. HuggingFace 모델 다운로드 실패

```
requests.exceptions.ConnectionError: HTTPSConnectionPool(host='huggingface.co')
# 또는
OSError: We couldn't connect to 'https://huggingface.co' to load this file
```

**원인**: 네트워크 연결 문제 또는 HuggingFace 서버 접근 제한입니다.

**해결 방법**:
- 인터넷 연결 상태를 확인합니다
- 회사 방화벽/프록시 설정을 확인합니다 (IT 팀에 `huggingface.co` 허용 요청)
- VPN을 사용 중이라면 일시 해제 후 시도합니다
- 이미 다운로드한 캐시가 있다면 오프라인으로 사용 가능합니다

```bash
# HuggingFace 캐시 위치 확인
ls ~/.cache/huggingface/hub/models--meta-llama*

# 오프라인 모드로 로드 (이미 캐시된 경우)
export TRANSFORMERS_OFFLINE=1
python download_model.py
```

---

### 11-9. `tokenizer.pad_token` 관련 경고

```
UserWarning: The pad_token is not set. Using eos_token as pad_token.
# 또는 학습 중:
ValueError: Asking to pad but the tokenizer does not have a padding token.
```

**원인**: Llama 토크나이저에 기본 패딩 토큰이 설정되어 있지 않은 경우입니다.

**해결 방법**:
```python
# 이미 train_lora.py에 포함된 코드:
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Warning이 표시되더라도 정상 동작합니다 (무시 가능)
```

---

### 11-10. Windows 환경 인코딩 오류

```
UnicodeDecodeError: 'cp949' codec can't decode byte 0xec in position XX
```

**원인**: Windows 기본 인코딩(CP949)이 UTF-8 한글 파일을 읽지 못하는 경우입니다.

**해결 방법**:
- 파일을 열 때 항상 `encoding="utf-8"` 옵션을 지정합니다 (이미 코드에 포함)
- VS Code에서 파일 저장 시 하단 상태바의 인코딩이 "UTF-8"인지 확인합니다
- 환경 변수로 Python 기본 인코딩을 설정할 수 있습니다

```bash
# 환경 변수로 UTF-8 강제 설정
export PYTHONUTF8=1
python train_lora.py
```

---

## 부록: 하이퍼파라미터 참조

| 항목 | 이 연습 | 프로덕션 참고값 |
|------|--------|---------------|
| 모델 | Llama 3.2-3B-Instruct | Llama 3.1-8B-Instruct |
| LoRA Rank | **8** | 8~16 |
| LoRA Alpha | **16** | 16~32 |
| BatchSize | **1** | 1 (gradient_accumulation 4~8) |
| MaxTokenLength | **512** | 2,048~4,096 |
| GPU | RTX 3090/4090 1장 | A100/H100 x N장 |
| 학습 시간 | 2~5분 (10건) | 1~7시간 (수천건) |
