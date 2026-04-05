# Google Colab 환경설정 가이드

> **목적**: GPU가 필요한 실습(파인튜닝, 대형 모델 비교)을 Colab에서 수행하기 위한 환경 구축. 로컬 GPU 환경도 가능하지만, Colab으로도 실습 가능합니다.
> **모델**: Llama 3.2-3B-Instruct (Colab T4 GPU + HuggingFace Transformers) — 로컬 실습 경험을 HuggingFace 워크플로로 확장

---

## 목차

1. [Colab 환경 이해](#1-colab-환경-이해)
2. [GPU 설정 및 확인](#2-gpu-설정-및-확인)
3. [HuggingFace 토큰 설정](#3-huggingface-토큰-설정)
4. [오픈소스 모델 로딩](#4-오픈소스-모델-로딩)
5. [세션 관리 및 팁](#5-세션-관리-및-팁)
6. [문제 해결 가이드](#6-문제-해결-가이드)
7. [환경 체크리스트](#7-환경-체크리스트)

---

## 1. Colab 환경 이해

### 1-1. Colab GPU 사양

| 항목 | 무료 | Pro ($9.99/월) | 권장 |
|------|------|--------------|-------------|
| GPU | T4 (15GB) | T4/A100 (40GB) | 무료 T4 |
| 사용 시간 | ~4~6시간/일 | ~12시간/일 | 하루 2~3시간만 사용 |
| RAM | 12.7GB | 25~52GB | 12.7GB |
| 디스크 | 78GB | 166GB | 78GB |

### 1-2. 하이브리드 전략 복습

```
Colab GPU가 필요한 실습:

- GPU 첫 체험 + 모델 비교 (2~3시간)
- QLoRA 파인튜닝 (3~4시간) ← GPU 가장 많이 사용
- 통합 데모 + 대형 모델 비교 (2시간)

나머지 실습: 로컬 환경 (vLLM/Transformers, GPU 불필요 시 CPU도 가능)
→ 무료 Colab으로 충분히 실습 가능
```

### 1-3. Colab 노트북이란?

Colab 노트북은 **브라우저에서 Python 코드를 실행할 수 있는 환경**입니다.

```
일반 프로그래밍:
  내 PC에서 VS Code 열기 → 파일 만들기 → 코드 작성 → 실행

Colab:
  브라우저에서 colab.research.google.com 열기 → 노트북 열기 → 코드 셀 작성 → 실행
  (Google 서버의 GPU를 빌려서 사용)
```

**Colab의 장점**:
- 내 PC에 GPU가 없어도 GPU 사용 가능
- 설치가 필요 없음 (브라우저만 있으면 됨)
- Google Drive와 연동 가능

---

## 2. GPU 설정 및 확인

### 2-1. Colab 접속 및 노트북 열기

```
Step 1: 브라우저에서 https://colab.research.google.com 접속

Step 2: Google 계정으로 로그인
        → 아직 계정이 없다면 https://accounts.google.com 에서 생성

Step 3: "새 노트북" 클릭
        → 화면 왼쪽 상단에 있습니다
        → 또는 "파일" 메뉴 → "새 노트북"
```

### 2-2. GPU 런타임 변경 (중요!)

> ⚠️ **이 설정을 안 하면 GPU 없이 CPU로만 실행됩니다!**

```
Step 1: 메뉴에서 "런타임" 클릭 (화면 상단 메뉴바)

Step 2: "런타임 유형 변경" 클릭

Step 3: 팝업 창에서:
        - "하드웨어 가속기" 항목을 찾습니다
        - "None" → "T4 GPU" 로 변경합니다

Step 4: "저장" 버튼 클릭

Step 5: 잠시 대기 (GPU 할당 중... 보통 10~30초)
```

**✅ GPU 할당 확인하는 방법**:

화면 오른쪽 상단에 "연결됨" 옆에 GPU 아이콘이 보이면 성공입니다.

### 2-3. GPU 확인 코드 실행

> 💡 Colab에서 코드를 실행하려면: 셀 왼쪽의 **▶ 재생 버튼**을 클릭하거나, **Shift+Enter** 키를 누르세요.

첫 번째 코드 셀에 아래를 입력하고 실행합니다:

```python
# ──────────────────────────────────────
# [Colab 셀 1] GPU 확인
# 이 셀을 실행하면 GPU 정보가 출력됩니다
# ──────────────────────────────────────

# 방법 1: nvidia-smi 명령어 (리눅스 명령어 — 앞에 ! 붙이면 Colab에서 실행 가능)
!nvidia-smi
```

**✅ 정상 출력 예시**:
```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 535.xx       Driver Version: 535.xx       CUDA Version: 12.2                 |
|--------------------------------------------+------------------------+-------------------+
| GPU  Name                     Persistence-M | Bus-Id        Disp.A | Volatile Uncorr. ECC |
|============================================+========================+===================|
|   0  Tesla T4                          Off  | 00000000:00:04.0 Off |                    0 |
|--------------------------------------------+------------------------+-------------------+
| GPU Memory Usage: 0MiB / 15360MiB                                                      |
+-----------------------------------------------------------------------------------------+
```

```python
# ──────────────────────────────────────
# [Colab 셀 2] Python으로 GPU 상세 확인
# ──────────────────────────────────────

import torch

# CUDA(GPU 연산 라이브러리) 사용 가능 여부
print(f"✅ CUDA 사용 가능: {torch.cuda.is_available()}")

# GPU 이름
print(f"✅ GPU 이름: {torch.cuda.get_device_name(0)}")

# GPU 메모리 (GB 단위)
total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"✅ GPU 메모리: {total_mem:.1f}GB")

# 현재 사용 중인 메모리
used_mem = torch.cuda.memory_allocated() / 1e9
print(f"✅ 현재 사용 중: {used_mem:.1f}GB")
```

**✅ 기대 출력**:
```
✅ CUDA 사용 가능: True
✅ GPU 이름: Tesla T4
✅ GPU 메모리: 15.8GB
✅ 현재 사용 중: 0.0GB
```

**❌ `CUDA 사용 가능: False`가 나오는 경우**:
→ GPU 런타임을 설정하지 않았습니다. **2-2 단계**를 다시 확인하세요.

### 2-4. 필수 패키지 설치

```python
# ──────────────────────────────────────
# [Colab 셀 3] AI 교육 필수 패키지 설치
# 약 1~2분 소요됩니다
# ──────────────────────────────────────

# -q 옵션: 설치 로그를 간소화 (quiet 모드)
!pip install -q transformers==5.0.0 accelerate peft
# (선택) bitsandbytes: 4bit 양자화가 필요한 경우에만 설치
# ⚠️ transformers 5.0.0에서 bitsandbytes 인식 문제가 있을 수 있음 (트러블슈팅 참조)
# !pip install -q bitsandbytes==0.45.0
!pip install -q datasets scikit-learn sentencepiece
!pip install -q langchain langchain-community chromadb

print("\n" + "=" * 50)
print("✅ 모든 패키지 설치 완료!")
print("=" * 50)
```

**✅ 확인**: 마지막에 "✅ 모든 패키지 설치 완료!" 메시지가 나오면 성공

> ⚠️ 패키지 설치 후 **반드시 런타임을 다시 시작**하세요: `런타임 → 런타임 다시 시작`
> 재시작 후 **셀 3(pip install)은 건너뛰고** 셀 4(HF 로그인)부터 다시 실행합니다.

**❌ 설치 중 에러가 나는 경우**:

| 에러 메시지 | 원인 | 해결 방법 |
|------------|------|----------|
| `ERROR: pip's dependency resolver...` | 버전 충돌 (무시 가능) | 보통 정상 작동함. 다음 셀 진행 |
| `ModuleNotFoundError` | 패키지 설치 실패 | 해당 패키지만 다시 설치: `!pip install 패키지명` |
| `CUDA error` | GPU 관련 문제 | 런타임 → 런타임 다시 시작 → 셀 다시 실행 |

---

## 3. HuggingFace 토큰 설정

> HuggingFace는 AI 모델을 공유하는 사이트입니다. 오픈소스 모델을 다운로드하려면 **계정 + 토큰**이 필요합니다.

### 3-1. HuggingFace 계정 만들기

```
Step 1: 브라우저에서 https://huggingface.co 접속

Step 2: 오른쪽 상단 "Sign Up" 클릭

Step 3: 이메일, 비밀번호 입력하여 가입
        → Google 계정으로 바로 가입도 가능

Step 4: 이메일 인증 완료
```

### 3-2. 토큰 발급받기

```
Step 1: https://huggingface.co/settings/tokens 접속

Step 2: "Create new token" 버튼 클릭

Step 3: 설정:
        - Token name: "ai-education" (아무 이름이나 가능)
        - Token type: "Read" 선택 (읽기 전용이면 충분)

Step 4: "Create token" 클릭

Step 5: 생성된 토큰을 복사합니다
        → "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx" 형태
        → ⚠️ 이 화면을 닫으면 다시 볼 수 없으니 메모장에 붙여넣기!
```

### 3-3. 모델 접근 승인 받기

> 일부 모델(Llama 등)은 사용 승인이 필요합니다 (보통 즉시 또는 1~2시간 내 승인)

```
Step 1: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct 접속

Step 2: 페이지에서 "Agree and access" 버튼 클릭 (라이선스 동의)
        → 버튼이 안 보이면 HuggingFace 로그인 먼저 필요

Step 3: "Your request to access this model has been approved" 메시지 확인
        → 바로 승인되는 경우가 많음
        → "pending" 상태면 잠시 대기 (보통 몇 분~몇 시간)
```

> ⚠️ **참고**: 모델 페이지에서 **"Use this model" → "Google Colab"** 을 클릭하면 HuggingFace가 자동 생성한 샘플 노트북이 Colab에서 열립니다.
> 이것은 빠른 테스트용 샘플이며, 본 가이드의 설정과 다를 수 있으므로 **참고만** 하세요.
> 샘플 노트북은 닫고, **본 가이드의 Colab 노트북으로 돌아와서 아래 코드를 계속 진행**합니다.

### 3-4. Colab에서 토큰 설정

> 💡 **방법 2가지** 중 편한 것을 선택하세요.

**방법 A: Colab Secrets 사용 (추천 — 보안적으로 안전)**

```
Step 1: Colab 왼쪽 사이드바에서 🔑 (열쇠 아이콘) 클릭

Step 2: "+ 새 보안 비밀 추가" 클릭

Step 3: 이름: HF_TOKEN
        값: hf_xxxxx... (발급받은 토큰 붙여넣기)

Step 4: "노트북 액세스" 토글 켜기 (ON)
```

```python
# ──────────────────────────────────────
# [Colab 셀 4] HuggingFace 로그인 (Secrets 방식)
# ──────────────────────────────────────

from google.colab import userdata
HF_TOKEN = userdata.get('HF_TOKEN')

from huggingface_hub import login
login(token=HF_TOKEN)
print("✅ HuggingFace 로그인 성공!")
```

**방법 B: 직접 입력 (교육 시 빠르게)**

```python
# ──────────────────────────────────────
# [Colab 셀 4] HuggingFace 로그인 (직접 입력 방식)
# 실행하면 입력 창이 나타납니다 → 토큰을 붙여넣기
# ──────────────────────────────────────

import getpass
HF_TOKEN = getpass.getpass("HuggingFace 토큰을 붙여넣으세요: ")

from huggingface_hub import login
login(token=HF_TOKEN)
print("✅ HuggingFace 로그인 성공!")
```

**✅ 확인**: "✅ HuggingFace 로그인 성공!" 메시지가 나오면 성공

**❌ 문제 해결**:

| 에러 메시지 | 원인 | 해결 방법 |
|------------|------|----------|
| `Invalid token` | 토큰이 잘못됨 | HuggingFace에서 토큰 재발급 |
| `Repository not found` | 모델 접근 승인 안 됨 | 3-3 단계에서 모델 접근 승인 재시도 |
| `userdata.get` 에러 | Secrets에 HF_TOKEN 미등록 | 왼쪽 🔑 아이콘에서 HF_TOKEN 추가 |

---

## 4. 오픈소스 모델 로딩

> ⚠️ **사전 조건**: 반드시 **셀 3(패키지 설치) → 런타임 재시작 → 셀 4(HuggingFace 로그인)** 을 먼저 완료해야 합니다.

### 4-1. Llama 3.2-3B float16 로딩 (T4 GPU)

> 💡 3B 모델은 float16으로 로딩해도 약 **6GB GPU 메모리**만 사용하므로 T4(15GB)에서 충분합니다.
> Colab의 transformers 5.0.0 환경에서 bitsandbytes 양자화 인식 문제가 있어, **float16 로딩을 기본**으로 사용합니다.

```python
# ──────────────────────────────────────
# [Colab 셀 5] Llama 3.2-3B 모델 로딩 (float16)
# ⏱ 약 1~2분 소요 (모델 다운로드 + 로딩)
# 처음 실행 시 약 6GB 다운로드됩니다
# ──────────────────────────────────────

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "meta-llama/Llama-3.2-3B-Instruct"

# 토크나이저 로딩 (텍스트 ↔ 숫자 변환기)
print("Step 1/2: 토크나이저 로딩 중...")
tokenizer = AutoTokenizer.from_pretrained(model_name, token=HF_TOKEN)
print("  → 토크나이저 로딩 완료!")

# 모델 로딩 (약 1~2분 — 진행 바가 표시됩니다)
print("Step 2/2: 모델 로딩 중... (1~2분 소요)")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,      # float16으로 로딩 (~6GB)
    device_map="auto",              # GPU에 자동 배치
    token=HF_TOKEN,
)

print(f"\n{'='*50}")
print(f"✅ 모델 로딩 완료: {model_name}")
print(f"✅ GPU 메모리 사용: {torch.cuda.memory_allocated() / 1e9:.1f}GB / 15.8GB")
print(f"{'='*50}")
```

**✅ 기대 출력**:
```
Step 1/2: 토크나이저 로딩 중...
  → 토크나이저 로딩 완료!
Step 2/2: 모델 로딩 중... (1~2분 소요)
Loading checkpoint shards: 100%|██████████| 2/2

==================================================
✅ 모델 로딩 완료: meta-llama/Llama-3.2-3B-Instruct
✅ GPU 메모리 사용: ~6.0GB / 15.8GB
==================================================
```

**❌ 문제 해결**:

| 에러 메시지 | 원인 | 해결 방법 |
|------------|------|----------|
| `Repository Not Found` | 모델 접근 미승인 | HuggingFace에서 Llama 모델 접근 승인 (3-3 참조) |
| `CUDA out of memory` | GPU 메모리 부족 | 런타임 → "런타임 다시 시작" → 모델만 다시 로딩 |

> **📌 참고: 4bit 양자화 로딩 (대형 모델용)**
>
> 프로덕션(32B)에서는 4bit 양자화가 필수입니다. 아래는 참고용 코드입니다.
> Colab의 transformers 5.0.0에서 `is_bitsandbytes_available()`이 `False`를 반환하는 문제가 있어,
> 1.2B 교육 환경에서는 위의 float16 방식을 사용합니다.
>
> ```python
> # [참고] 4bit 양자화 로딩 — 대형 모델(7B 이상)에서 GPU 메모리를 절약할 때 사용
> from transformers import BitsAndBytesConfig
>
> bnb_config = BitsAndBytesConfig(
>     load_in_4bit=True,              # 4bit로 양자화
>     bnb_4bit_quant_type="nf4",      # NormalFloat4 (성능 좋은 양자화 방식)
>     bnb_4bit_compute_dtype=torch.float16,  # 계산은 float16으로
>     bnb_4bit_use_double_quant=True,  # 이중 양자화 (메모리 추가 절약)
> )
>
> model = AutoModelForCausalLM.from_pretrained(
>     model_name,
>     quantization_config=bnb_config,
>     device_map="auto",
>     token=HF_TOKEN,
> )
> ```
>
> 양자화를 사용하려면 `transformers==4.46.3` 조합을 권장합니다.

### 4-2. 텍스트 생성 함수 만들기

```python
# ──────────────────────────────────────
# [Colab 셀 6] 텍스트 생성 함수
# 이 함수를 만들어두면 이후 실습에서 편리하게 사용
# ──────────────────────────────────────

def generate(prompt, system="", max_tokens=256, temperature=0.1):
    """오픈소스 LLM (Transformers)으로 텍스트 생성"""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    # 입력 텍스트를 토큰(숫자)으로 변환
    input_ids = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)

    # 모델로 텍스트 생성
    output = model.generate(
        input_ids,
        max_new_tokens=max_tokens,
        temperature=temperature,
        do_sample=temperature > 0,
        top_p=0.9,
    )

    # 생성된 토큰을 텍스트로 변환
    response = tokenizer.decode(
        output[0][input_ids.shape[-1]:], skip_special_tokens=True
    )
    return response

print("✅ generate() 함수 준비 완료!")
print("  사용법: result = generate('질문 입력')")
```

### 4-3. 채점 프롬프트 실행 테스트

```python
# ──────────────────────────────────────
# [Colab 셀 7] 평가 테스트
# 로컬에서 했던 평가를 HuggingFace Transformers로 해봅니다
# ──────────────────────────────────────

system = """수학 평가 전문가. 0~4점으로 평가.
JSON 형식: {"score": 0~4, "feedback": "근거"}"""

prompt = """[문항] 삼각형의 넓이를 구하시오 (밑변 6cm, 높이 4cm)
[답안] 6 곱하기 4는 24이고, 2로 나누면 12cm²입니다
[평가 기준] 4: 공식+정답+단위, 3: 정답+단위 누락, 2: 과정만, 1: 오류"""

print("평가 실행 중... (약 5~10초)")
result = generate(prompt, system=system)

print(f"\n{'='*50}")
print(f"3B (Transformers) 평가 결과:")
print(f"{result}")
print(f"{'='*50}")
print(f"\n💡 로컬에서 했던 결과와 비교해보세요")
print(f"💡 같은 모델이라도 양자화 방식(GGUF vs float16)에 따라 결과가 다를 수 있습니다")
print(f"💡 대형 모델(8B+)에서는 품질이 크게 향상됩니다")
```

### 4-4. 실행 환경별 비교 표

```python
# ──────────────────────────────────────
# [Colab 셀 8] 실행 환경별 성능 비교
# 핵심 포인트: 같은 모델도 실행 환경에 따라 차이 발생, 모델 크기 ↑ → 성능 ↑
# ──────────────────────────────────────

comparison = """
┌──────────────┬────────────────┬────────────────┬──────────────┐
│ 항목         │ 3B (로컬)      │ 3B (Colab)     │ 8B (프로덕션)│
│              │ vLLM/CPU       │ Transformers   │ vLLM/GPU     │
├──────────────┼────────────────┼────────────────┼──────────────┤
│ 양자화       │ float16/int4   │ float16        │ FP16/FP8     │
│ 응답 속도    │ ~3초 (CPU)     │ ~1초 (T4 GPU)  │ ~2초(vLLM)   │
│ GPU 요구     │ 없음           │ T4 15GB        │ GPU 20GB+    │
│ 용도         │ 구조학습       │ HF 워크플로    │ 프로덕션     │
└──────────────┴────────────────┴────────────────┴──────────────┘

핵심 1: 같은 코드, 같은 프롬프트로 모델만 바꾸면 성능이 올라갑니다!
핵심 2: 로컬 → HuggingFace Transformers(Colab) → vLLM(프로덕션) 전환 흐름 체험
→ 실습에서 작성한 프롬프트가 프로덕션에서도 그대로 사용됩니다.
"""
print(comparison)
```

---

## 5. 세션 관리 및 팁

### 5-1. Colab 세션 유지 팁

> Colab은 **90분 동안 아무 것도 안 하면** 자동으로 연결이 끊어집니다.
> 연결이 끊어지면 메모리에 로딩한 모델이 사라져서 다시 로딩해야 합니다.

```
세션 유지하는 방법:
  1. 브라우저 탭을 열어둔 상태에서 간헐적으로 아무 셀이나 실행
  2. 모델 로딩이 완료된 후에는 실습 코드를 계속 실행하므로 보통 문제 없음
  3. 혹시 끊어졌다면 → "다시 연결" 버튼 → 모델 로딩 셀 다시 실행
```

### 5-2. Google Drive에 모델 캐시 (재로딩 시간 절약)

> 💡 처음 모델을 다운로드하면 약 6GB. Drive에 저장해두면 다음번에는 다운로드 없이 바로 로딩!

```python
# ──────────────────────────────────────
# [Colab 셀] Google Drive 연결 + 모델 캐시
# ──────────────────────────────────────

# Step 1: Google Drive 연결 (팝업에서 "허용" 클릭)
from google.colab import drive
drive.mount('/content/drive')
# → "Mounted at /content/drive" 메시지 나오면 성공

# Step 2: 캐시 폴더 만들기
import os
cache_dir = "/content/drive/MyDrive/ai_education/models"
os.makedirs(cache_dir, exist_ok=True)
print(f"✅ 캐시 폴더: {cache_dir}")

# Step 3: 모델 로딩 시 cache_dir 지정 (위의 모델 로딩 코드에서 이 줄만 추가)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    cache_dir=cache_dir,           # ← 이 줄 추가!
    torch_dtype=torch.float16,
    device_map="auto",
    token=HF_TOKEN,
)
# → 첫 번째 실행: 다운로드 (~1~2분)
# → 두 번째 실행: Drive에서 바로 로딩 (~30초)
```

### 5-3. 7명 동시 사용 시 전략

```
7명이 동시에 Colab 무료 GPU를 사용하면:
- T4 GPU 할당이 지연될 수 있음 (대기 시간 발생)

대응 전략:
1. 시차 사용: 2~3명씩 나눠서 30분 시차로 사용
2. 공유 노트북: 강사가 실행하고 화면 공유 (데모용)
3. Kaggle 병행: Colab 대기 시 Kaggle Notebook 사용
   → https://www.kaggle.com (T4 GPU 30시간/주 무료)
4. 핵심 실습만 GPU: 파인튜닝(NB-06) + 모델 비교(NB-10)만 각자 실행
```

---

## 6. 문제 해결 가이드

### 6-1. GPU 관련 문제

| 증상 | 원인 | 해결 방법 |
|------|------|----------|
| "GPU를 사용할 수 없습니다" | GPU 할당량 초과 (무료 제한) | 1~2시간 대기 후 재시도. 또는 Kaggle 사용 |
| `CUDA out of memory` | GPU 메모리 부족 | 런타임 → "런타임 다시 시작" → 모델만 다시 로딩 |
| `torch.cuda.is_available()` = False | GPU 런타임 미설정 | 런타임 → 런타임 유형 변경 → T4 GPU 선택 |
| 모델 로딩 중 멈춤 | 네트워크 느림 or 메모리 부족 | Google Drive 캐시 사용 (5-2 참조) |
| `RuntimeError: CUDA error` | GPU 상태 이상 | 런타임 → "런타임 다시 시작" |

### 6-2. 모델 로딩 관련 문제

| 증상 | 원인 | 해결 방법 |
|------|------|----------|
| `Repository Not Found` | 모델 접근 미승인 | HuggingFace에서 모델 접근 승인 (3-3 참조) |
| `Invalid token` | HF 토큰 오류 | 토큰 재발급 (3-2 참조) |
| 다운로드 중 끊김 | 네트워크 불안정 | Google Drive 캐시 사용 후 재시도 |
| `OutOfMemoryError` | 모델이 GPU에 안 들어감 | `torch_dtype=torch.float16` 확인, 더 작은 모델 사용 |

### 6-3. 세션 관련 문제

| 증상 | 원인 | 해결 방법 |
|------|------|----------|
| "세션이 종료되었습니다" | 90분 유휴 타임아웃 | "다시 연결" → 모델 로딩 셀부터 다시 실행 |
| "런타임 연결 해제" | Colab 서버 문제 | 몇 분 대기 후 "다시 연결" |
| 변수가 사라짐 | 런타임 재시작됨 | 처음부터 셀을 순서대로 다시 실행 |
| Drive 마운트 해제 | 세션 만료 | `drive.mount('/content/drive')` 다시 실행 |

### 6-4. transformers 5.0.0 + bitsandbytes 호환 문제

> ⚠️ Colab 기본 환경의 transformers 5.0.0에서 bitsandbytes가 정상 인식되지 않는 문제가 보고되었습니다.

| 증상 | 원인 | 해결 방법 |
|------|------|----------|
| `is_bitsandbytes_available()` → `False` | transformers 5.0.0이 bitsandbytes를 인식 못함 | **방법 1 (권장)**: float16 사용 — 1.2B 모델은 ~2.4GB만 사용하므로 양자화 불필요 |
| 4bit 양자화 로딩 시 에러 | 위와 동일 | **방법 2**: `!pip install transformers==4.46.3` + `trust_remote_code=True` 추가 후 런타임 재시작 |
| `BitsAndBytesConfig` 무시됨 | bitsandbytes 설치되었으나 연동 실패 | 방법 1 또는 방법 2 적용 |

```python
# 방법 1 (권장): float16으로 로딩 — 본 가이드 기본 방식
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
    token=HF_TOKEN,
)

# 방법 2: transformers 4.46.3 + bitsandbytes 양자화 사용
# !pip install transformers==4.46.3 bitsandbytes==0.45.0
# (런타임 재시작 필요)
# model = AutoModelForCausalLM.from_pretrained(
#     model_name,
#     quantization_config=bnb_config,
#     device_map="auto",
#     token=HF_TOKEN,
#     # trust_remote_code=True,   # ← 일부 모델에서 필요할 수 있음
# )
```

### 6-5. "이전 셀 실행 안 됨" 대응

> ⚠️ Colab에서는 셀을 **위에서 아래로 순서대로** 실행해야 합니다!

```
올바른 순서:
  셀 1: GPU 확인              ← 먼저
  셀 3: 패키지 설치            ← 다음
  셀 4: HuggingFace 로그인     ← 다음
  셀 5: 모델 로딩              ← 다음
  셀 6: generate 함수          ← 다음
  셀 7: 채점 테스트            ← 마지막

만약 셀 7만 실행하면?
  → "NameError: name 'generate' is not defined" 에러!
  → 셀 6이 실행 안 됐기 때문입니다
  → 해결: 메뉴 → "런타임" → "모두 실행" (또는 Ctrl+F9)
```

---

## 7. 환경 체크리스트

```
□ 1. Google Colab 접속 (https://colab.research.google.com)
□ 2. 런타임 → T4 GPU 설정
□ 3. nvidia-smi → GPU 확인 (Tesla T4, 15GB)
□ 4. 필수 패키지 설치 (transformers, accelerate, peft)
□ 5. HuggingFace 계정 생성 + 토큰 발급
□ 6. 모델 접근 승인 완료
□ 7. Colab에서 HuggingFace 로그인 성공
□ 8. Llama 3.2-3B float16 로딩 성공 (GPU 메모리 ~6GB 사용)
□ 9. 평가 프롬프트 실행 → 결과 확인
□ 10. 로컬 vs Transformers(Colab) 차이 체감
```

> 위 10단계를 모두 완료하면 Colab 환경설정 끝!
> 이후 노트북으로 본격 GPU 실습을 진행합니다.

---

> **다음 단계**: LoRA 파인튜닝 실습 가이드로 이동합니다.
