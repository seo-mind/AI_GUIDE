# LLM(엘엘엠, Large Language Model) 모니터링 대시보드 연습 가이드

> **참고 모델**: Llama 3.1-8B-Instruct
> **연습 환경**: 로컬 PC + Python 3.10+ (Docker 선택)

---

## 목차

1. [목표 — 요구사항모니터링 요구사항 체크리스트](#1-목표--rfp-모니터링-요구사항-체크리스트)
2. [환경 설정](#2-환경-설정)
3. [메트릭 수집기 설계 — LLMMetricsCollector](#3-메트릭-수집기-설계--llmmetricscollector)
4. [성능 대시보드 — 시각화](#4-성능-대시보드--시각화)
5. [이상 탐지 — 응답 패턴 이상 탐지](#5-이상-탐지--응답-패턴-이상-탐지)
6. [알림 시스템 — 임계값 기반 알림](#6-알림-시스템--임계값-기반-알림)
7. [주제별 자동 분류](#7-주제별-자동-분류)
8. [로그 수집기 — 구조화된 JSON 로그](#8-로그-수집기--구조화된-json-로그)
9. [보고서 자동 생성](#9-보고서-자동-생성)
10. [프로덕션 확장 비교표](#10-프로덕션-확장-비교표)
11. [연습 체크리스트](#11-연습-체크리스트)

---

## 1. 목표 — 모니터링 요구사항 체크리스트

LLM 서비스 모니터링·대시보드 기능을 로컬 환경에서 시뮬레이션하여 핵심 설계 패턴을 습득한다.

### 요구사항 매핑표

| # | 요구사항 | 연습 대상 | 섹션 |
|---|---------|----------|------|
| 1 | 기간별/일별/시간별/질의유형별 요청수·처리건수 집계 | ✅ Counter 메트릭 + 시간대별 집계 | §3, §4 |
| 2 | 응답 소요시간(평균/최대/최소), 실패율, 재시도 횟수 | ✅ Histogram + 실패/재시도 Counter | §3 |
| 3 | 접속수, 활성 세션수, 총 질의건수 실시간 수집 | ✅ Gauge + Counter 실시간 갱신 | §3 |
| 4 | 사용 내역 주제별 자동 분류 및 분포 현황 | ✅ 키워드 기반 자동 분류 | §7 |
| 5 | 응답 패턴 이상 탐지 | ✅ Z-Score + 편향 감지 | §5 |
| 6 | 역할별 대시보드 | ✅ matplotlib/streamlit 시각화 | §4 |
| 7 | 모니터링, 사용량 체크, 실시간 장애 알림 관리 | ✅ 임계값 알림 + 로그 | §6 |
| 8 | 구조화된 운영 로그 | ✅ JSON 로그 수집기 | §8 |
| 9 | 일간/주간 운영 보고서 | ✅ 자동 보고서 생성 | §9 |

---

## 2. 환경 설정

### 2-1. 필수 패키지 설치

```bash
# ──────────────────────────────────────
# Step 0: 프로젝트 폴더 및 가상환경 생성
# ──────────────────────────────────────
mkdir -p ~/projects/monitoring_demo
cd ~/projects/monitoring_demo

python -m venv venv
source venv/bin/activate

# ✅ 기대 출력: 프롬프트 앞에 (venv) 표시
# (venv) ~/projects/monitoring_demo$
```

> **Windows(PowerShell) 사용자**: `.\venv\Scripts\Activate.ps1`로 가상환경을 활성화하세요.

```bash
pip install prometheus_client matplotlib numpy pandas streamlit
```

### 2-2. 선택 패키지 (Docker 환경 시)

```bash
# Docker 환경에서 Prometheus + Grafana를 띄울 경우
pip install prometheus_client requests
```

### 2-3. 프로젝트 디렉터리 구조

```
monitoring_practice/
├── metrics_collector.py      # §3 메트릭 수집기
├── dashboard.py              # §4 matplotlib 대시보드
├── dashboard_streamlit.py    # §4 streamlit 대시보드
├── anomaly_detector.py       # §5 이상 탐지
├── alert_system.py           # §6 알림 시스템
├── topic_classifier.py       # §7 주제별 자동 분류
├── log_collector.py          # §8 JSON 로그 수집기
├── report_generator.py       # §9 보고서 자동 생성
├── simulate_traffic.py       # 시뮬레이션 트래픽 생성기
├── logs/                     # 로그 출력 디렉터리
│   └── llm_operations.jsonl
└── reports/                  # 보고서 출력 디렉터리
    └── daily_report_2026-03-11.txt
```

### 2-4. 디렉터리 초기화 스크립트

> 📁 **파일 위치**: `init_project.py`
> **이 파일의 역할**: 프로젝트 디렉터리 구조(monitoring_practice/, logs/, reports/)를 자동 생성합니다.

```python
"""init_project.py - 프로젝트 디렉터리 초기화"""
import os

dirs = ["monitoring_practice", "monitoring_practice/logs", "monitoring_practice/reports"]
for d in dirs:
    os.makedirs(d, exist_ok=True)
    print(f"[OK] {d} 생성 완료")
```

```bash
# ▶ 실행
cd ~/projects/monitoring_demo
python init_project.py

# ✅ 기대 출력:
# [OK] monitoring_practice 생성 완료
# [OK] monitoring_practice/logs 생성 완료
# [OK] monitoring_practice/reports 생성 완료
```

---

## 3. 메트릭 수집기 설계 — LLMMetricsCollector

### 3-1. 설계 원칙

요구사항에 따른 메트릭을 Prometheus 호환 방식으로 수집한다. 본 연습에서는 `prometheus_client` 라이브러리를 사용하되, Prometheus 서버 없이도 Python 내부에서 직접 값을 조회할 수 있도록 구성한다.

| 메트릭 종류 | Prometheus 타입 | 용도 |
|------------|----------------|------|
| 요청 수 / 처리 건수 | Counter | 누적 집계 |
| 응답 소요시간 | Histogram | 평균/최대/최소/P95/P99 |
| 토큰 사용량 | Counter | input/output 분리 |
| 실패 횟수 / 재시도 횟수 | Counter | 실패율 산출 |
| 활성 세션 수 | Gauge | 실시간 증감 |

### 3-2. LLMMetricsCollector 전체 코드

> 📁 **파일 위치**: `monitoring_practice/metrics_collector.py` — 이후 섹션(§4~§9)의 모든 코드에서 `from metrics_collector import LLMMetricsCollector, generate_simulated_traffic`으로 임포트합니다. 반드시 이 이름으로 저장하세요.
> **이 파일의 역할**: prometheus_client 기반으로 LLM 요청 수·응답 시간·토큰 사용량 등 핵심 메트릭을 수집합니다.

```python
"""metrics_collector.py - LLM 메트릭 수집기 (prometheus_client 기반)"""
import time
import random
import threading
from datetime import datetime
from typing import Optional, Dict, List
from prometheus_client import (
    Counter, Histogram, Gauge, Summary,
    CollectorRegistry, generate_latest
)

# ──────────────────────────────────────────────
# 카테고리 및 서비스 레이블 정의
# ──────────────────────────────────────────────
CATEGORIES = ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"]
SERVICES = ["분류", "생성", "대화", "검색", "추천"]

# ──────────────────────────────────────────────
# 메트릭 수집기 클래스
# ──────────────────────────────────────────────
class LLMMetricsCollector:
    """
    요구사항LLM-MON 요구사항에 대응하는 LLM 메트릭 수집기.
    - 요청 수 / 처리 건수 (Counter)
    - 응답 소요시간 (Histogram)
    - 토큰 사용량 (Counter)
    - 실패율 / 재시도 횟수 (Counter)
    - 활성 세션 수 (Gauge)
    - 카테고리별·서비스별 레이블 분류
    """

    def __init__(self, registry: Optional[CollectorRegistry] = None):
        self.registry = registry or CollectorRegistry()
        self._init_metrics()
        self._history: List[Dict] = []  # 내부 기록 저장소
        self._lock = threading.Lock()

    def _init_metrics(self):
        """Prometheus 메트릭 객체 초기화"""
        # 1) 요청 수 (카테고리별, 서비스별)
        self.request_count = Counter(
            "llm_request_total",
            "LLM 요청 총 건수",
            labelnames=["category", "service"],
            registry=self.registry,
        )

        # 2) 처리 완료 건수
        self.processed_count = Counter(
            "llm_processed_total",
            "LLM 처리 완료 건수",
            labelnames=["category", "service"],
            registry=self.registry,
        )

        # 3) 응답 소요시간 (Histogram)
        #    버킷: 0.1초 ~ 30초 구간
        self.response_time = Histogram(
            "llm_response_seconds",
            "LLM 응답 소요시간 (초)",
            labelnames=["category", "service"],
            buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0],
            registry=self.registry,
        )

        # 4) 토큰 사용량
        self.tokens_input = Counter(
            "llm_tokens_input_total",
            "LLM 입력 토큰 수",
            labelnames=["category", "service"],
            registry=self.registry,
        )
        self.tokens_output = Counter(
            "llm_tokens_output_total",
            "LLM 출력 토큰 수",
            labelnames=["category", "service"],
            registry=self.registry,
        )

        # 5) 실패 횟수
        self.failure_count = Counter(
            "llm_failure_total",
            "LLM 요청 실패 건수",
            labelnames=["category", "service", "error_type"],
            registry=self.registry,
        )

        # 6) 재시도 횟수
        self.retry_count = Counter(
            "llm_retry_total",
            "LLM 재시도 횟수",
            labelnames=["category", "service"],
            registry=self.registry,
        )

        # 7) 활성 세션 수 (Gauge - 증감 가능)
        self.active_sessions = Gauge(
            "llm_active_sessions",
            "현재 활성 세션 수",
            registry=self.registry,
        )

        # 8) 총 질의 건수
        self.total_queries = Counter(
            "llm_total_queries",
            "총 질의 건수 (전체 합산)",
            registry=self.registry,
        )

    def record_request(
        self,
        category: str,
        service: str,
        response_time_sec: float,
        input_tokens: int,
        output_tokens: int,
        success: bool = True,
        error_type: str = "",
        retries: int = 0,
    ) -> Dict:
        """
        단일 LLM 요청 결과를 기록한다.

        Parameters:
            category: 카테고리명 (카테고리A/B/C/D/E)
            service: 서비스 유형 (분류/생성/대화/검색/추천)
            response_time_sec: 응답 소요시간 (초)
            input_tokens: 입력 토큰 수
            output_tokens: 출력 토큰 수
            success: 성공 여부
            error_type: 실패 시 오류 유형
            retries: 재시도 횟수

        Returns:
            기록된 메트릭 딕셔너리
        """
        labels = {"category": category, "service": service}

        # Counter 증가
        self.request_count.labels(**labels).inc()
        self.total_queries.inc()

        if success:
            self.processed_count.labels(**labels).inc()
        else:
            self.failure_count.labels(
                category=category, service=service, error_type=error_type
            ).inc()

        # 응답시간 기록
        self.response_time.labels(**labels).observe(response_time_sec)

        # 토큰 사용량 기록
        self.tokens_input.labels(**labels).inc(input_tokens)
        self.tokens_output.labels(**labels).inc(output_tokens)

        # 재시도 기록
        if retries > 0:
            self.retry_count.labels(**labels).inc(retries)

        # 내부 히스토리 저장 (대시보드·보고서용)
        record = {
            "timestamp": datetime.now().isoformat(),
            "category": category,
            "service": service,
            "response_time": response_time_sec,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "success": success,
            "error_type": error_type,
            "retries": retries,
        }
        with self._lock:
            self._history.append(record)

        return record

    def session_start(self):
        """세션 시작 시 활성 세션 수 증가"""
        self.active_sessions.inc()

    def session_end(self):
        """세션 종료 시 활성 세션 수 감소"""
        self.active_sessions.dec()

    def get_history(self) -> List[Dict]:
        """내부 히스토리 반환"""
        with self._lock:
            return list(self._history)

    def get_prometheus_metrics(self) -> str:
        """Prometheus 텍스트 포맷으로 메트릭 출력"""
        return generate_latest(self.registry).decode("utf-8")

    def get_summary_stats(self) -> Dict:
        """현재까지의 요약 통계 반환"""
        history = self.get_history()
        if not history:
            return {"total_requests": 0}

        import numpy as np

        times = [h["response_time"] for h in history]
        successes = [h for h in history if h["success"]]
        failures = [h for h in history if not h["success"]]

        return {
            "total_requests": len(history),
            "total_success": len(successes),
            "total_failures": len(failures),
            "failure_rate": len(failures) / len(history) * 100,
            "avg_response_time": np.mean(times),
            "max_response_time": np.max(times),
            "min_response_time": np.min(times),
            "p95_response_time": np.percentile(times, 95),
            "p99_response_time": np.percentile(times, 99),
            "total_input_tokens": sum(h["input_tokens"] for h in history),
            "total_output_tokens": sum(h["output_tokens"] for h in history),
            "total_retries": sum(h["retries"] for h in history),
        }


# ──────────────────────────────────────────────
# 시뮬레이션 트래픽 생성기
# ──────────────────────────────────────────────
def generate_simulated_traffic(
    collector: LLMMetricsCollector,
    num_requests: int = 500,
    seed: int = 42,
) -> None:
    """
    시뮬레이션 트래픽을 생성하여 메트릭 수집기에 기록한다.
    실제 LLM 호출 없이 현실적인 분포의 데이터를 생성한다.
    """
    rng = random.Random(seed)

    # 카테고리별 트래픽 가중치
    category_weights = {
        "카테고리A": 0.30, "카테고리B": 0.25, "카테고리C": 0.20,
        "카테고리D": 0.15, "카테고리E": 0.10,
    }
    # 서비스별 가중치
    service_weights = {
        "분류": 0.35, "생성": 0.25, "대화": 0.20,
        "검색": 0.12, "추천": 0.08,
    }

    categorys_list = list(category_weights.keys())
    categorys_w = list(category_weights.values())
    services_list = list(service_weights.keys())
    services_w = list(service_weights.values())

    # 시간대별 트래픽 배수 (9~18시 집중)
    hour_multipliers = {
        h: (2.0 if 9 <= h <= 16 else 0.5 if h < 7 or h > 21 else 1.0)
        for h in range(24)
    }

    for i in range(num_requests):
        category = rng.choices(categorys_list, weights=categorys_w, k=1)[0]
        service = rng.choices(services_list, weights=services_w, k=1)[0]

        # 서비스별 응답시간 분포 (초)
        base_times = {
            "분류": (1.5, 0.5),
            "생성": (3.0, 1.0),
            "대화": (2.0, 0.8),
            "검색": (5.0, 2.0),
            "추천": (0.8, 0.3),
        }
        mean_t, std_t = base_times[service]
        response_time = max(0.05, rng.gauss(mean_t, std_t))

        # 토큰 수 분포
        input_tokens = max(50, int(rng.gauss(300, 100)))
        output_tokens = max(20, int(rng.gauss(200, 80)))

        # 실패 확률 (전체 약 3%)
        success = rng.random() > 0.03
        error_type = ""
        if not success:
            error_type = rng.choice(["timeout", "rate_limit", "model_error", "invalid_input"])

        # 재시도 (실패 시 50% 확률로 재시도 1~3회)
        retries = 0
        if not success and rng.random() > 0.5:
            retries = rng.randint(1, 3)

        collector.record_request(
            category=category,
            service=service,
            response_time_sec=round(response_time, 4),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            success=success,
            error_type=error_type,
            retries=retries,
        )

    print(f"[완료] 시뮬레이션 트래픽 {num_requests}건 생성")


# ──────────────────────────────────────────────
# 단독 실행 시 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    collector = LLMMetricsCollector()

    # 세션 시뮬레이션
    collector.session_start()
    collector.session_start()
    collector.session_start()

    # 트래픽 생성
    generate_simulated_traffic(collector, num_requests=500)

    # 세션 종료
    collector.session_end()

    # 요약 통계 출력
    stats = collector.get_summary_stats()
    print("\n===== LLM 메트릭 요약 =====")
    print(f"총 요청 수       : {stats['total_requests']}")
    print(f"성공 건수        : {stats['total_success']}")
    print(f"실패 건수        : {stats['total_failures']}")
    print(f"실패율           : {stats['failure_rate']:.2f}%")
    print(f"평균 응답시간    : {stats['avg_response_time']:.3f}초")
    print(f"최대 응답시간    : {stats['max_response_time']:.3f}초")
    print(f"최소 응답시간    : {stats['min_response_time']:.3f}초")
    print(f"P95 응답시간     : {stats['p95_response_time']:.3f}초")
    print(f"P99 응답시간     : {stats['p99_response_time']:.3f}초")
    print(f"총 입력 토큰     : {stats['total_input_tokens']:,}")
    print(f"총 출력 토큰     : {stats['total_output_tokens']:,}")
    print(f"총 재시도 횟수   : {stats['total_retries']}")

    # Prometheus 포맷 출력 (일부)
    prom = collector.get_prometheus_metrics()
    lines = prom.split("\n")[:20]
    print("\n===== Prometheus 메트릭 (상위 20줄) =====")
    for line in lines:
        print(line)
```

```bash
# ▶ 실행
cd ~/projects/monitoring_demo\monitoring_practice
python metrics_collector.py
```

### 3-3. 실행 결과 예시

```
[완료] 시뮬레이션 트래픽 500건 생성

===== LLM 메트릭 요약 =====
총 요청 수       : 500
성공 건수        : 484
실패 건수        : 16
실패율           : 3.20%
평균 응답시간    : 2.271초
최대 응답시간    : 11.482초
최소 응답시간    : 0.050초
P95 응답시간     : 5.893초
P99 응답시간     : 8.124초
총 입력 토큰     : 149,520
총 출력 토큰     : 99,840
총 재시도 횟수   : 12
```

### 3-4. Prometheus HTTP 엔드포인트 (선택)

Docker(도커) 없이도 간단한 HTTP 서버를 띄워 Prometheus가 스크레이핑할 수 있도록 한다.

> 📁 **파일 위치**: `monitoring_practice/metrics_server.py`
> **이 파일의 역할**: Prometheus가 스크레이핑할 수 있는 HTTP 엔드포인트(포트 8000)를 제공합니다.

```python
"""metrics_server.py - Prometheus 메트릭 HTTP 엔드포인트"""
from prometheus_client import start_http_server
from metrics_collector import LLMMetricsCollector, generate_simulated_traffic
import time

if __name__ == "__main__":
    collector = LLMMetricsCollector()

    # Prometheus 스크레이핑용 HTTP 서버 (포트 8000)
    start_http_server(8000, registry=collector.registry)
    print("[서버] http://localhost:8000/metrics 에서 메트릭 확인 가능")

    # 백그라운드에서 지속적으로 트래픽 시뮬레이션
    while True:
        generate_simulated_traffic(collector, num_requests=10, seed=int(time.time()))
        time.sleep(5)
```

```bash
# ▶ 실행 (별도 터미널에서 Ctrl+C로 종료)
python metrics_server.py

# ✅ 기대 출력:
# [서버] http://localhost:8000/metrics 에서 메트릭 확인 가능
# [완료] 시뮬레이션 트래픽 10건 생성
# [완료] 시뮬레이션 트래픽 10건 생성
# ...  (5초 간격으로 반복)
```

---

## 4. 성능 대시보드 — 시각화

### 4-1. matplotlib 기반 대시보드

> 📁 **파일 위치**: `monitoring_practice/dashboard.py`
> **이 파일의 역할**: matplotlib 기반 정적 모니터링 대시보드를 시각화합니다.

```python
"""dashboard.py - matplotlib 기반 LLM 모니터링 대시보드"""
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # GUI 없는 환경 대응
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from metrics_collector import LLMMetricsCollector, generate_simulated_traffic

# 한글 폰트 설정 (Windows)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def create_dashboard(collector: LLMMetricsCollector, save_path: str = "dashboard.png"):
    """4패널 모니터링 대시보드를 생성한다."""
    history = collector.get_history()
    if not history:
        print("[경고] 수집된 데이터가 없습니다.")
        return

    df = pd.DataFrame(history)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "LLM 모니터링 대시보드 (LLM-MON)",
        fontsize=18, fontweight="bold", y=0.98,
    )

    # ─── 패널 1: 시간대별 요청 추이 ───
    ax1 = axes[0, 0]
    # 시뮬레이션이므로 가상 시간대 분포 생성
    np.random.seed(42)
    hours = np.random.choice(
        range(24),
        size=len(df),
        p=[0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.03, 0.05,
           0.08, 0.10, 0.10, 0.09, 0.08, 0.09, 0.08, 0.07,
           0.05, 0.04, 0.03, 0.02, 0.01, 0.005, 0.005, 0.0],  # 합계 = 1.0
    )
    hour_counts = Counter(hours)
    hour_labels = list(range(24))
    hour_values = [hour_counts.get(h, 0) for h in hour_labels]

    ax1.bar(hour_labels, hour_values, color="#4A90D9", alpha=0.8, edgecolor="white")
    ax1.set_title("시간대별 요청 추이", fontsize=14, fontweight="bold")
    ax1.set_xlabel("시간 (시)")
    ax1.set_ylabel("요청 수")
    ax1.set_xticks(range(0, 24, 2))
    ax1.grid(axis="y", alpha=0.3)

    # ─── 패널 2: 카테고리별 사용량 분포 ───
    ax2 = axes[0, 1]
    category_counts = df["category"].value_counts()
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7"]
    wedges, texts, autotexts = ax2.pie(
        category_counts.values,
        labels=category_counts.index,
        autopct="%1.1f%%",
        colors=colors[:len(category_counts)],
        startangle=90,
        textprops={"fontsize": 11},
    )
    ax2.set_title("카테고리별 사용량 분포", fontsize=14, fontweight="bold")

    # ─── 패널 3: 응답시간 분포 히스토그램 ───
    ax3 = axes[1, 0]
    response_times = df["response_time"].values
    ax3.hist(
        response_times, bins=30, color="#45B7D1",
        alpha=0.7, edgecolor="white", density=True,
    )
    # P95, P99 수직선
    p95 = np.percentile(response_times, 95)
    p99 = np.percentile(response_times, 99)
    ax3.axvline(p95, color="orange", linestyle="--", linewidth=2, label=f"P95: {p95:.2f}s")
    ax3.axvline(p99, color="red", linestyle="--", linewidth=2, label=f"P99: {p99:.2f}s")
    ax3.set_title("응답시간 분포", fontsize=14, fontweight="bold")
    ax3.set_xlabel("응답시간 (초)")
    ax3.set_ylabel("밀도")
    ax3.legend(fontsize=10)
    ax3.grid(axis="y", alpha=0.3)

    # ─── 패널 4: 에러율 추이 ───
    ax4 = axes[1, 1]
    # 50건씩 묶어 에러율 계산
    batch_size = 50
    error_rates = []
    batch_labels = []
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i : i + batch_size]
        error_rate = (1 - batch["success"].mean()) * 100
        error_rates.append(error_rate)
        batch_labels.append(f"{i+1}-{min(i+batch_size, len(df))}")

    x_pos = range(len(error_rates))
    bars = ax4.bar(x_pos, error_rates, color="#FF6B6B", alpha=0.8, edgecolor="white")
    ax4.axhline(y=5.0, color="red", linestyle="--", linewidth=1.5, label="임계값 5%")
    ax4.set_title("에러율 추이 (배치별)", fontsize=14, fontweight="bold")
    ax4.set_xlabel("요청 배치")
    ax4.set_ylabel("에러율 (%)")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(batch_labels, rotation=45, ha="right", fontsize=8)
    ax4.legend(fontsize=10)
    ax4.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[저장] 대시보드 이미지 → {save_path}")
    plt.close()


# ──────────────────────────────────────────────
# 서비스별 상세 대시보드
# ──────────────────────────────────────────────
def create_service_dashboard(
    collector: LLMMetricsCollector,
    save_path: str = "service_dashboard.png",
):
    """서비스별 응답시간·토큰 사용량 상세 대시보드"""
    history = collector.get_history()
    df = pd.DataFrame(history)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("서비스별 상세 메트릭", fontsize=16, fontweight="bold")

    # ─── 서비스별 평균 응답시간 ───
    ax1 = axes[0]
    svc_times = df.groupby("service")["response_time"].mean().sort_values(ascending=False)
    ax1.barh(svc_times.index, svc_times.values, color="#4A90D9", alpha=0.8)
    ax1.set_title("서비스별 평균 응답시간")
    ax1.set_xlabel("초")

    # ─── 서비스별 토큰 사용량 ───
    ax2 = axes[1]
    svc_tokens = df.groupby("service").agg(
        input_sum=("input_tokens", "sum"),
        output_sum=("output_tokens", "sum"),
    )
    x = range(len(svc_tokens))
    width = 0.35
    ax2.bar([i - width / 2 for i in x], svc_tokens["input_sum"], width,
            label="입력 토큰", color="#4ECDC4", alpha=0.8)
    ax2.bar([i + width / 2 for i in x], svc_tokens["output_sum"], width,
            label="출력 토큰", color="#FF6B6B", alpha=0.8)
    ax2.set_title("서비스별 토큰 사용량")
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(svc_tokens.index, rotation=30)
    ax2.set_ylabel("토큰 수")
    ax2.legend()

    # ─── 서비스별 성공/실패 비율 ───
    ax3 = axes[2]
    svc_success = df.groupby("service")["success"].value_counts().unstack(fill_value=0)
    if True in svc_success.columns and False in svc_success.columns:
        svc_success[[True, False]].plot(
            kind="bar", stacked=True, ax=ax3,
            color=["#96CEB4", "#FF6B6B"], alpha=0.8,
        )
    ax3.set_title("서비스별 성공/실패")
    ax3.set_ylabel("건수")
    ax3.legend(["성공", "실패"])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[저장] 서비스 대시보드 → {save_path}")
    plt.close()


if __name__ == "__main__":
    collector = LLMMetricsCollector()
    generate_simulated_traffic(collector, num_requests=500)

    create_dashboard(collector, save_path="dashboard.png")
    create_service_dashboard(collector, save_path="service_dashboard.png")

    print("\n[완료] 대시보드 생성 완료. dashboard.png / service_dashboard.png 확인.")
```

```bash
# ▶ 실행
python dashboard.py

# ✅ 기대 출력:
# [완료] 시뮬레이션 트래픽 500건 생성
# [저장] 대시보드 이미지 → dashboard.png
# [저장] 서비스 대시보드 → service_dashboard.png
#
# [완료] 대시보드 생성 완료. dashboard.png / service_dashboard.png 확인.
```

### 4-2. Streamlit 대시보드 (인터랙티브)

> 📁 **파일 위치**: `monitoring_practice/dashboard_streamlit.py` — 실행: `streamlit run dashboard_streamlit.py`
> **이 파일의 역할**: Streamlit 기반 실시간 인터랙티브 모니터링 대시보드를 제공합니다.

```python
"""dashboard_streamlit.py - Streamlit 기반 실시간 모니터링 대시보드
실행: streamlit run dashboard_streamlit.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta
from metrics_collector import LLMMetricsCollector, generate_simulated_traffic

st.set_page_config(page_title="LLM 모니터링 대시보드", layout="wide")

# ──────────────────────────────────────────────
# 세션 상태 초기화
# ──────────────────────────────────────────────
if "collector" not in st.session_state:
    st.session_state.collector = LLMMetricsCollector()
    generate_simulated_traffic(st.session_state.collector, num_requests=500)

collector = st.session_state.collector
stats = collector.get_summary_stats()
history = collector.get_history()
df = pd.DataFrame(history)

# ──────────────────────────────────────────────
# 헤더
# ──────────────────────────────────────────────
st.title("LLM 모니터링 대시보드")
st.caption("요구사항LLM-MON | AI 서비스 플랫폼 | Llama 3.1-8B-Instruct")

# ──────────────────────────────────────────────
# KPI 카드 (상단)
# ──────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("총 요청 수", f"{stats['total_requests']:,}")
col2.metric("성공률", f"{100 - stats['failure_rate']:.1f}%")
col3.metric("평균 응답시간", f"{stats['avg_response_time']:.2f}s")
col4.metric("P95 응답시간", f"{stats['p95_response_time']:.2f}s")
col5.metric("총 토큰", f"{stats['total_input_tokens'] + stats['total_output_tokens']:,}")

st.divider()

# ──────────────────────────────────────────────
# 필터 사이드바
# ──────────────────────────────────────────────
with st.sidebar:
    st.header("필터 설정")
    selected_categorys = st.multiselect(
        "카테고리 선택", ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"],
        default=["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"],
    )
    selected_services = st.multiselect(
        "서비스 선택", ["분류", "생성", "대화", "검색", "추천"],
        default=["분류", "생성", "대화", "검색", "추천"],
    )

# 필터 적용
mask = df["category"].isin(selected_categorys) & df["service"].isin(selected_services)
filtered_df = df[mask]

# ──────────────────────────────────────────────
# 차트 영역
# ──────────────────────────────────────────────
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("카테고리별 요청 분포")
    category_counts = filtered_df["category"].value_counts()
    st.bar_chart(category_counts)

with chart_col2:
    st.subheader("서비스별 평균 응답시간")
    svc_avg = filtered_df.groupby("service")["response_time"].mean()
    st.bar_chart(svc_avg)

chart_col3, chart_col4 = st.columns(2)

with chart_col3:
    st.subheader("응답시간 분포")
    st.bar_chart(
        pd.cut(filtered_df["response_time"], bins=20).value_counts().sort_index()
    )

with chart_col4:
    st.subheader("에러 유형별 분포")
    errors = filtered_df[~filtered_df["success"]]
    if not errors.empty:
        st.bar_chart(errors["error_type"].value_counts())
    else:
        st.info("에러 데이터가 없습니다.")

# ──────────────────────────────────────────────
# 상세 테이블
# ──────────────────────────────────────────────
st.subheader("최근 요청 로그")
st.dataframe(
    filtered_df.tail(20)[
        ["timestamp", "category", "service", "response_time", "success", "error_type"]
    ],
    use_container_width=True,
)

# ──────────────────────────────────────────────
# 추가 트래픽 생성 버튼
# ──────────────────────────────────────────────
if st.button("트래픽 50건 추가 생성"):
    generate_simulated_traffic(collector, num_requests=50, seed=int(time.time()))
    st.rerun()
```

### 4-3. Streamlit 실행

```bash
cd ~/projects/monitoring_demo\monitoring_practice
streamlit run dashboard_streamlit.py
# 브라우저에서 http://localhost:8501 접속
```

---

## 5. 이상 탐지 — 응답 패턴 이상 탐지

### 5-1. 설계 목표

요구사항LLM-QA에서 요구하는 "분류 오류 탐지 (응답 패턴 이상 탐지)" 기능을 구현한다.

- **Z-Score 기반 이상치 탐지**: 응답시간·토큰 수가 비정상적으로 높거나 낮은 요청을 탐지
- **분류 결과 편향 감지**: 특정 점수 구간에 결과가 쏠리는 현상을 탐지

### 5-2. 이상 탐지 모듈 전체 코드

> 📁 **파일 위치**: `monitoring_practice/anomaly_detector.py`
> **이 파일의 역할**: Z-Score 기반으로 응답 패턴 이상과 분류 편향을 탐지합니다.

```python
"""anomaly_detector.py - LLM 응답 패턴 이상 탐지 모듈"""
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class AnomalyResult:
    """이상 탐지 결과"""
    anomaly_type: str       # 이상 유형
    severity: str           # 심각도: low / medium / high / critical
    metric_name: str        # 대상 메트릭
    current_value: float    # 현재 값
    threshold: float        # 임계값
    z_score: float          # Z-Score
    description: str        # 설명
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class AnomalyDetector:
    """
    요구사항LLM-QA 대응: 응답 패턴 이상 탐지기

    1) Z-Score 기반 이상치 탐지
    2) 분류 결과 편향 감지
    3) 연속 실패 탐지
    4) 급격한 응답시간 변화 탐지
    """

    def __init__(self, z_threshold: float = 2.5, bias_threshold: float = 0.4):
        """
        Parameters:
            z_threshold: Z-Score 이상치 판정 기준 (기본 2.5)
            bias_threshold: 편향 감지 기준 (특정 점수 비율이 이 값 초과 시 경고)
        """
        self.z_threshold = z_threshold
        self.bias_threshold = bias_threshold
        self.anomalies: List[AnomalyResult] = []

    def detect_response_time_anomalies(
        self, history: List[Dict]
    ) -> List[AnomalyResult]:
        """
        Z-Score 기반 응답시간 이상치를 탐지한다.

        평균으로부터 z_threshold 이상 벗어난 응답시간을 이상치로 분류한다.
        """
        if len(history) < 10:
            return []

        times = np.array([h["response_time"] for h in history])
        mean_time = np.mean(times)
        std_time = np.std(times)

        if std_time == 0:
            return []

        results = []
        for i, h in enumerate(history):
            z = (h["response_time"] - mean_time) / std_time
            if abs(z) > self.z_threshold:
                severity = "medium" if abs(z) < 3.5 else "high" if abs(z) < 5.0 else "critical"
                result = AnomalyResult(
                    anomaly_type="response_time_outlier",
                    severity=severity,
                    metric_name="response_time",
                    current_value=h["response_time"],
                    threshold=mean_time + self.z_threshold * std_time,
                    z_score=round(z, 3),
                    description=(
                        f"[{h['category']}/{h['service']}] "
                        f"응답시간 {h['response_time']:.3f}s (Z={z:.2f}, "
                        f"평균={mean_time:.3f}s, 표준편차={std_time:.3f}s)"
                    ),
                )
                results.append(result)

        self.anomalies.extend(results)
        return results

    def detect_token_anomalies(
        self, history: List[Dict]
    ) -> List[AnomalyResult]:
        """토큰 사용량 이상치 탐지 (비정상적으로 많거나 적은 토큰 수)"""
        if len(history) < 10:
            return []

        results = []

        for token_type in ["input_tokens", "output_tokens"]:
            tokens = np.array([h[token_type] for h in history])
            mean_tok = np.mean(tokens)
            std_tok = np.std(tokens)

            if std_tok == 0:
                continue

            for h in history:
                z = (h[token_type] - mean_tok) / std_tok
                if abs(z) > self.z_threshold:
                    result = AnomalyResult(
                        anomaly_type="token_anomaly",
                        severity="medium" if abs(z) < 4.0 else "high",
                        metric_name=token_type,
                        current_value=h[token_type],
                        threshold=mean_tok + self.z_threshold * std_tok,
                        z_score=round(z, 3),
                        description=(
                            f"[{h['category']}/{h['service']}] "
                            f"{token_type}={h[token_type]} (Z={z:.2f})"
                        ),
                    )
                    results.append(result)

        self.anomalies.extend(results)
        return results

    def detect_scoring_bias(
        self, scores: List[float], score_range: Tuple[float, float] = (0.0, 1.0)
    ) -> List[AnomalyResult]:
        """
        분류 결과 편향 감지.
        특정 점수 구간에 결과가 과도하게 집중되면 경고한다.

        Parameters:
            scores: 분류 결과 리스트 (0.0 ~ 1.0 정규화)
            score_range: 점수 범위
        """
        if len(scores) < 20:
            return []

        results = []
        scores_arr = np.array(scores)

        # 5구간으로 분할하여 편향 검사
        bins = np.linspace(score_range[0], score_range[1], 6)
        hist, _ = np.histogram(scores_arr, bins=bins)
        proportions = hist / len(scores_arr)

        # 균등 분포 기대값 (20%)
        expected = 1.0 / len(hist)

        for i, prop in enumerate(proportions):
            if prop > self.bias_threshold:
                bin_start = bins[i]
                bin_end = bins[i + 1]
                result = AnomalyResult(
                    anomaly_type="scoring_bias",
                    severity="high",
                    metric_name="score_distribution",
                    current_value=prop,
                    threshold=self.bias_threshold,
                    z_score=round((prop - expected) / max(expected, 0.01), 3),
                    description=(
                        f"분류 결과 편향: 점수 [{bin_start:.1f}~{bin_end:.1f}] 구간에 "
                        f"{prop*100:.1f}%가 집중 (기준: {self.bias_threshold*100:.0f}%)"
                    ),
                )
                results.append(result)

        self.anomalies.extend(results)
        return results

    def detect_consecutive_failures(
        self, history: List[Dict], threshold: int = 5
    ) -> List[AnomalyResult]:
        """연속 실패 패턴 탐지"""
        results = []
        consecutive = 0
        max_consecutive = 0

        for h in history:
            if not h["success"]:
                consecutive += 1
                max_consecutive = max(max_consecutive, consecutive)
            else:
                consecutive = 0

        if max_consecutive >= threshold:
            result = AnomalyResult(
                anomaly_type="consecutive_failures",
                severity="critical",
                metric_name="failure_streak",
                current_value=max_consecutive,
                threshold=threshold,
                z_score=0.0,
                description=(
                    f"연속 실패 {max_consecutive}회 탐지 (임계값: {threshold}회)"
                ),
            )
            results.append(result)
            self.anomalies.extend(results)

        return results

    def detect_sudden_change(
        self,
        history: List[Dict],
        window_size: int = 50,
        change_ratio: float = 2.0,
    ) -> List[AnomalyResult]:
        """
        급격한 응답시간 변화 탐지.
        최근 window_size 건의 평균이 이전 구간 대비 change_ratio 배 이상이면 경고.
        """
        if len(history) < window_size * 2:
            return []

        results = []
        times = [h["response_time"] for h in history]
        prev_window = times[-window_size * 2 : -window_size]
        curr_window = times[-window_size:]

        prev_mean = np.mean(prev_window)
        curr_mean = np.mean(curr_window)

        if prev_mean > 0 and curr_mean / prev_mean > change_ratio:
            result = AnomalyResult(
                anomaly_type="sudden_change",
                severity="high",
                metric_name="response_time_trend",
                current_value=curr_mean,
                threshold=prev_mean * change_ratio,
                z_score=round(curr_mean / prev_mean, 3),
                description=(
                    f"응답시간 급증: 이전 평균 {prev_mean:.3f}s → "
                    f"현재 평균 {curr_mean:.3f}s ({curr_mean/prev_mean:.1f}배)"
                ),
            )
            results.append(result)
            self.anomalies.extend(results)

        return results

    def run_all_detections(
        self,
        history: List[Dict],
        scores: Optional[List[float]] = None,
    ) -> List[AnomalyResult]:
        """모든 이상 탐지를 일괄 실행한다."""
        self.anomalies = []  # 초기화

        self.detect_response_time_anomalies(history)
        self.detect_token_anomalies(history)
        self.detect_consecutive_failures(history)
        self.detect_sudden_change(history)

        if scores:
            self.detect_scoring_bias(scores)

        return self.anomalies

    def get_anomaly_summary(self) -> Dict:
        """이상 탐지 결과 요약"""
        if not self.anomalies:
            return {"total": 0, "message": "이상 없음"}

        severity_counts = {}
        type_counts = {}
        for a in self.anomalies:
            severity_counts[a.severity] = severity_counts.get(a.severity, 0) + 1
            type_counts[a.anomaly_type] = type_counts.get(a.anomaly_type, 0) + 1

        return {
            "total": len(self.anomalies),
            "by_severity": severity_counts,
            "by_type": type_counts,
        }


# ──────────────────────────────────────────────
# 단독 실행 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from metrics_collector import LLMMetricsCollector, generate_simulated_traffic
    import random

    # 데이터 생성
    collector = LLMMetricsCollector()
    generate_simulated_traffic(collector, num_requests=500)
    history = collector.get_history()

    # 분류 점수 시뮬레이션 (편향 포함)
    rng = random.Random(42)
    scores = []
    for _ in range(200):
        # 70% 확률로 0.8~1.0 구간에 집중 (편향 주입)
        if rng.random() < 0.7:
            scores.append(round(rng.uniform(0.8, 1.0), 2))
        else:
            scores.append(round(rng.uniform(0.0, 0.8), 2))

    # 이상 탐지 실행
    detector = AnomalyDetector(z_threshold=2.5, bias_threshold=0.4)
    anomalies = detector.run_all_detections(history, scores=scores)

    # 결과 출력
    summary = detector.get_anomaly_summary()
    print("===== 이상 탐지 결과 요약 =====")
    print(f"총 이상 건수    : {summary['total']}")
    print(f"심각도별        : {summary.get('by_severity', {})}")
    print(f"유형별          : {summary.get('by_type', {})}")

    print("\n===== 상세 이상 항목 (상위 10건) =====")
    # 심각도 순 정렬
    severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    sorted_anomalies = sorted(anomalies, key=lambda a: severity_order.get(a.severity, 9))
    for a in sorted_anomalies[:10]:
        print(f"  [{a.severity.upper():8s}] {a.anomaly_type}: {a.description}")
```

```bash
# ▶ 실행
python anomaly_detector.py
```

### 5-3. 실행 결과 예시

```
===== 이상 탐지 결과 요약 =====
총 이상 건수    : 18
심각도별        : {'medium': 8, 'high': 10}
유형별          : {'response_time_outlier': 7, 'token_anomaly': 9, 'scoring_bias': 2}

===== 상세 이상 항목 (상위 10건) =====
  [HIGH    ] scoring_bias: 분류 결과 편향: 점수 [0.8~1.0] 구간에 72.5%가 집중 (기준: 40%)
  [HIGH    ] token_anomaly: [카테고리C/분류] output_tokens=542 (Z=3.21)
  [MEDIUM  ] response_time_outlier: [카테고리B/검색] 응답시간 11.482s (Z=3.05, 평균=2.271s)
```

---

## 6. 알림 시스템 — 임계값 기반 알림

### 6-1. 알림 규칙 정의

요구사항LLM-MON의 "실시간 장애 알림 관리" 요구를 콘솔·로그 기반으로 구현한다.

> 📁 **파일 위치**: `monitoring_practice/alert_system.py`
> **이 파일의 역할**: 임계값 기반 알림 시스템으로 로깅과 쿨다운 관리를 수행합니다.

```python
"""alert_system.py - 임계값 기반 알림 시스템"""
import logging
import json
from datetime import datetime
from typing import List, Dict, Optional, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum


class AlertLevel(Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class AlertRule:
    """알림 규칙 정의"""
    name: str                    # 규칙 이름
    metric: str                  # 감시 대상 메트릭
    condition: str               # 조건 ("gt", "lt", "gte", "lte", "eq")
    threshold: float             # 임계값
    level: AlertLevel            # 알림 수준
    cooldown_seconds: int = 300  # 재알림 방지 시간 (초)
    description: str = ""        # 설명


@dataclass
class Alert:
    """발생한 알림"""
    rule_name: str
    level: str
    metric: str
    current_value: float
    threshold: float
    message: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    acknowledged: bool = False


class AlertSystem:
    """
    요구사항LLM-MON 대응: 실시간 장애 알림 시스템

    - 임계값 기반 알림 발생
    - 콘솔 + 로그 파일 출력
    - 재알림 방지 (cooldown)
    - 알림 이력 관리
    """

    def __init__(self, log_file: str = "logs/alerts.log"):
        self.rules: List[AlertRule] = []
        self.alerts: List[Alert] = []
        self._last_fired: Dict[str, datetime] = {}
        self._callbacks: List[Callable] = []

        # 로거 설정
        self.logger = logging.getLogger("AlertSystem")
        self.logger.setLevel(logging.DEBUG)

        # 콘솔 핸들러
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_fmt = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler.setFormatter(console_fmt)
        self.logger.addHandler(console_handler)

        # 파일 핸들러
        import os
        os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_fmt)
        self.logger.addHandler(file_handler)

    def add_rule(self, rule: AlertRule):
        """알림 규칙 추가"""
        self.rules.append(rule)
        self.logger.debug(f"규칙 등록: {rule.name} ({rule.metric} {rule.condition} {rule.threshold})")

    def add_default_rules(self):
        """요구사항기본 알림 규칙 세트 등록"""
        default_rules = [
            AlertRule(
                name="응답시간_경고",
                metric="avg_response_time",
                condition="gt",
                threshold=5.0,
                level=AlertLevel.WARNING,
                description="평균 응답시간이 5초를 초과하면 경고",
            ),
            AlertRule(
                name="응답시간_위험",
                metric="avg_response_time",
                condition="gt",
                threshold=10.0,
                level=AlertLevel.CRITICAL,
                description="평균 응답시간이 10초를 초과하면 위험",
            ),
            AlertRule(
                name="실패율_경고",
                metric="failure_rate",
                condition="gt",
                threshold=5.0,
                level=AlertLevel.WARNING,
                description="실패율이 5%를 초과하면 경고",
            ),
            AlertRule(
                name="실패율_위험",
                metric="failure_rate",
                condition="gt",
                threshold=10.0,
                level=AlertLevel.CRITICAL,
                description="실패율이 10%를 초과하면 위험",
            ),
            AlertRule(
                name="P99_응답시간",
                metric="p99_response_time",
                condition="gt",
                threshold=15.0,
                level=AlertLevel.WARNING,
                description="P99 응답시간이 15초를 초과하면 경고",
            ),
            AlertRule(
                name="총_재시도_과다",
                metric="total_retries",
                condition="gt",
                threshold=50,
                level=AlertLevel.WARNING,
                description="총 재시도 횟수가 50회를 초과하면 경고",
            ),
        ]
        for rule in default_rules:
            self.add_rule(rule)
        self.logger.info(f"기본 알림 규칙 {len(default_rules)}개 등록 완료")

    def _check_condition(self, value: float, condition: str, threshold: float) -> bool:
        """조건 평가"""
        if condition == "gt":
            return value > threshold
        elif condition == "lt":
            return value < threshold
        elif condition == "gte":
            return value >= threshold
        elif condition == "lte":
            return value <= threshold
        elif condition == "eq":
            return value == threshold
        return False

    def _check_cooldown(self, rule_name: str, cooldown: int) -> bool:
        """재알림 방지 시간 확인 (True = 알림 가능)"""
        now = datetime.now()
        last = self._last_fired.get(rule_name)
        if last is None:
            return True
        return (now - last).total_seconds() >= cooldown

    def evaluate(self, stats: Dict) -> List[Alert]:
        """
        현재 통계에 대해 모든 규칙을 평가하고 알림을 발생시킨다.

        Parameters:
            stats: LLMMetricsCollector.get_summary_stats() 결과

        Returns:
            발생한 알림 리스트
        """
        fired_alerts = []

        for rule in self.rules:
            value = stats.get(rule.metric)
            if value is None:
                continue

            if self._check_condition(value, rule.condition, rule.threshold):
                if not self._check_cooldown(rule.name, rule.cooldown_seconds):
                    continue  # cooldown 중이면 건너뜀

                alert = Alert(
                    rule_name=rule.name,
                    level=rule.level.value,
                    metric=rule.metric,
                    current_value=round(value, 4),
                    threshold=rule.threshold,
                    message=(
                        f"[{rule.level.value}] {rule.name}: "
                        f"{rule.metric}={value:.4f} (임계값: {rule.threshold})"
                    ),
                )

                # 알림 기록
                self.alerts.append(alert)
                fired_alerts.append(alert)
                self._last_fired[rule.name] = datetime.now()

                # 로그 출력
                if rule.level == AlertLevel.CRITICAL:
                    self.logger.critical(alert.message)
                elif rule.level == AlertLevel.WARNING:
                    self.logger.warning(alert.message)
                else:
                    self.logger.info(alert.message)

                # 콜백 호출
                for callback in self._callbacks:
                    callback(alert)

        return fired_alerts

    def register_callback(self, callback: Callable):
        """알림 발생 시 호출할 콜백 함수 등록"""
        self._callbacks.append(callback)

    def get_alert_history(self) -> List[Dict]:
        """알림 이력 반환"""
        return [asdict(a) for a in self.alerts]

    def get_unacknowledged_alerts(self) -> List[Alert]:
        """미확인 알림 반환"""
        return [a for a in self.alerts if not a.acknowledged]

    def acknowledge_alert(self, index: int):
        """알림 확인 처리"""
        if 0 <= index < len(self.alerts):
            self.alerts[index].acknowledged = True


# ──────────────────────────────────────────────
# 단독 실행 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from metrics_collector import LLMMetricsCollector, generate_simulated_traffic

    collector = LLMMetricsCollector()
    generate_simulated_traffic(collector, num_requests=500)
    stats = collector.get_summary_stats()

    print("===== 현재 통계 =====")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")

    # 알림 시스템 초기화
    alert_system = AlertSystem(log_file="logs/alerts.log")
    alert_system.add_default_rules()

    # 콜백 등록 (예: 콘솔 강조 출력)
    def on_alert(alert: Alert):
        marker = "!!!" if alert.level == "CRITICAL" else "**"
        print(f"\n{marker} 알림 발생: {alert.message} {marker}\n")

    alert_system.register_callback(on_alert)

    # 평가 실행
    print("\n===== 알림 평가 =====")
    fired = alert_system.evaluate(stats)

    if not fired:
        print("  발생한 알림 없음 (모든 메트릭 정상)")
    else:
        print(f"\n  총 {len(fired)}건의 알림 발생")

    # 알림 이력 출력
    print("\n===== 알림 이력 =====")
    for i, alert_dict in enumerate(alert_system.get_alert_history()):
        print(f"  [{i}] {alert_dict['level']} | {alert_dict['rule_name']} | {alert_dict['message']}")
```

```bash
# ▶ 실행
python alert_system.py
```

### 6-2. 실행 결과 예시

```
[완료] 시뮬레이션 트래픽 500건 생성

===== 현재 통계 =====
  total_requests: 500
  total_success: 484
  total_failures: 16
  failure_rate: 3.2000
  avg_response_time: 2.2710
  ...

===== 알림 평가 =====
  발생한 알림 없음 (모든 메트릭 정상)

===== 알림 이력 =====
```

> **참고**: 시뮬레이션 데이터의 평균 응답시간(약 2.3초)과 실패율(약 3.2%)은 기본 임계값(5초, 5%)보다 낮으므로 알림이 발생하지 않는 것이 정상입니다. 임계값을 낮추어(`threshold=2.0` 등) 알림 발생을 확인할 수 있습니다.

---

## 7. 주제별 자동 분류

### 7-1. 설계 목표

요구사항원문: "사용 내역 주제별 자동 분류 및 분포 현황"에 대응한다. 본 연습에서는 키워드 기반으로 LLM 질의를 자동 분류한다.

> 📁 **파일 위치**: `monitoring_practice/topic_classifier.py`
> **이 파일의 역할**: 키워드 매핑으로 사용자 질의를 주제별로 자동 분류합니다.

```python
"""topic_classifier.py - 질의 내용 주제별 자동 분류"""
import re
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
from datetime import datetime


# ──────────────────────────────────────────────
# 주제 분류 규칙 (키워드 매핑)
# ──────────────────────────────────────────────
TOPIC_KEYWORDS = {
    "분류_요청": [
        "분류", "카테고리", "라벨", "태그", "판별",
        "예측", "classify", "predict", "label",
    ],
    "생성_요청": [
        "생성", "만들어", "작성", "요약", "번역",
        "generate", "create", "summarize",
    ],
    "검색_질문": [
        "검색", "찾아", "조회", "정보", "알려",
        "search", "find", "query", "look up",
    ],
    "대화_상담": [
        "도움", "추천", "방법", "계획",
        "어떻게", "조언", "가이드", "안내",
    ],
    "개념_질문": [
        "뜻", "의미", "정의", "개념", "원리",
        "법칙", "이론", "what is", "define",
    ],
    "시스템_문의": [
        "로그인", "비밀번호", "오류", "에러", "버그",
        "안 됨", "접속", "시스템", "기술지원",
    ],
}


class TopicClassifier:
    """
    질의 내용을 주제별로 자동 분류하는 시뮬레이션 모듈.

    프로덕션에서는 LLM 임베딩 + 클러스터링으로 대체하지만,
    연습 환경에서는 키워드 매핑 기반으로 핵심 로직을 시연한다.
    """

    def __init__(self, custom_keywords: Optional[Dict[str, List[str]]] = None):
        self.keywords = custom_keywords or TOPIC_KEYWORDS
        self._history: List[Dict] = []

    def classify(self, query: str) -> Tuple[str, float]:
        """
        질의 텍스트를 주제별로 분류한다.

        Parameters:
            query: 사용자 질의 텍스트

        Returns:
            (주제명, 신뢰도) 튜플
        """
        query_lower = query.lower()
        scores = {}

        for topic, keywords in self.keywords.items():
            score = 0
            for kw in keywords:
                if kw.lower() in query_lower:
                    score += 1
            if score > 0:
                # 정규화 신뢰도 (매칭 키워드 수 / 해당 주제 전체 키워드 수)
                scores[topic] = score / len(keywords)

        if not scores:
            result_topic = "기타"
            confidence = 0.0
        else:
            result_topic = max(scores, key=scores.get)
            confidence = min(scores[result_topic] * 2, 1.0)  # 스케일링

        # 이력 저장
        self._history.append({
            "timestamp": datetime.now().isoformat(),
            "query": query[:100],  # 100자 제한
            "topic": result_topic,
            "confidence": round(confidence, 3),
        })

        return result_topic, confidence

    def classify_batch(self, queries: List[str]) -> List[Dict]:
        """배치 분류"""
        results = []
        for q in queries:
            topic, conf = self.classify(q)
            results.append({"query": q[:100], "topic": topic, "confidence": conf})
        return results

    def get_distribution(self) -> Dict[str, int]:
        """주제별 분포 현황"""
        topics = [h["topic"] for h in self._history]
        return dict(Counter(topics).most_common())

    def get_distribution_percent(self) -> Dict[str, float]:
        """주제별 분포 비율 (%)"""
        dist = self.get_distribution()
        total = sum(dist.values())
        if total == 0:
            return {}
        return {k: round(v / total * 100, 1) for k, v in dist.items()}

    def get_history(self) -> List[Dict]:
        """분류 이력 반환"""
        return list(self._history)


# ──────────────────────────────────────────────
# 시뮬레이션 질의 데이터
# ──────────────────────────────────────────────
SAMPLE_QUERIES = [
    "이 텍스트를 카테고리별로 분류해 주세요.",
    "이 문서의 핵심 내용을 요약 생성해 주세요.",
    "관련 정보를 검색해서 찾아 주세요.",
    "이 데이터를 어떻게 분석하면 좋을까요? 추천 방법이 있나요?",
    "머신러닝의 정의와 원리를 알려주세요.",
    "로그인이 안 되는데 어떻게 해야 하나요?",
    "이 분류 결과 라벨이 이상해요. 다시 확인해 주세요.",
    "이 개념의 의미를 설명해 주세요.",
    "보고서 초안을 만들어 주세요.",
    "이 결과가 이해가 안 돼요. 좀 더 쉽게 설명해 주세요.",
    "진행 상황을 조회하고 앞으로의 계획을 세워주세요.",
    "이 예측 결과에서 어디가 잘못됐나요?",
    "시스템 에러가 계속 발생합니다. 기술지원 부탁드립니다.",
    "이 알고리즘의 이론을 알려주세요.",
    "비슷한 패턴의 데이터를 생성해 주세요.",
    "두 개념의 차이점은 뭔가요?",
    "이 분류 결과가 맞는지 확인 부탁드립니다.",
    "비밀번호를 잊어버렸어요. 어떻게 해야 하나요?",
    "분석 방법론을 추천해 주세요.",
    "이 현상의 원리와 이론을 설명해 주세요.",
]


if __name__ == "__main__":
    classifier = TopicClassifier()

    print("===== 주제별 자동 분류 결과 =====\n")
    results = classifier.classify_batch(SAMPLE_QUERIES)
    for r in results:
        print(f"  [{r['topic']:10s}] (신뢰도: {r['confidence']:.2f}) {r['query'][:50]}...")

    print("\n===== 주제별 분포 현황 =====")
    dist = classifier.get_distribution_percent()
    for topic, pct in dist.items():
        bar = "#" * int(pct / 2)
        print(f"  {topic:12s}: {pct:5.1f}% {bar}")
```

```bash
# ▶ 실행
python topic_classifier.py
```

### 7-2. 실행 결과 예시

```
===== 주제별 자동 분류 결과 =====

  [분류_요청   ] (신뢰도: 0.36) 이 텍스트를 카테고리별로 분류해 주세요....
  [생성_요청   ] (신뢰도: 0.40) 이 문서의 핵심 내용을 요약 생성해 주세요....
  [검색_질문   ] (신뢰도: 0.50) 관련 정보를 검색해서 찾아 주세요....
  [대화_상담   ] (신뢰도: 0.50) 이 데이터를 어떻게 분석하면 좋을까요?...

===== 주제별 분포 현황 =====
  분류_요청   :  20.0% ##########
  생성_요청   :  20.0% ##########
  검색_질문   :  15.0% #######
  개념_질문   :  20.0% ##########
  대화_상담   :  10.0% #####
  시스템_문의 :  15.0% #######
```

---

## 8. 로그 수집기 — 구조화된 JSON 로그

### 8-1. 설계 원칙

운영 로그를 JSON Lines 형식으로 구조화하여 저장한다. 이 형식은 ELK(Elasticsearch-Logstash-Kibana) 스택이나 Loki 같은 프로덕션 로그 시스템에 바로 적용 가능하다.

> 📁 **파일 위치**: `monitoring_practice/log_collector.py`
> **이 파일의 역할**: ELK/Loki 연동을 위한 구조화된 JSON 로깅을 수행합니다.

```python
"""log_collector.py - 구조화된 JSON 로그 수집기"""
import json
import os
import uuid
import logging
from datetime import datetime
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, asdict, field


@dataclass
class LLMOperationLog:
    """LLM 운영 로그 구조"""
    log_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    level: str = "INFO"                   # INFO / WARNING / ERROR / CRITICAL
    event_type: str = ""                  # request / response / error / session / system
    category: str = ""                     # 카테고리
    service: str = ""                     # 서비스 유형
    user_id: str = ""                     # 사용자 ID (익명화)
    session_id: str = ""                  # 세션 ID
    request_id: str = ""                  # 요청 ID
    input_tokens: int = 0
    output_tokens: int = 0
    response_time_ms: float = 0.0         # 밀리초 단위
    status: str = "success"               # success / failure
    error_type: str = ""
    error_message: str = ""
    model_name: str = "Llama-3.1-8B"
    metadata: Dict[str, Any] = field(default_factory=dict)


class StructuredLogCollector:
    """
    구조화된 JSON 로그 수집기.

    - JSON Lines 형식 (*.jsonl) 파일에 한 줄씩 기록
    - 비동기 로그 적재 대비 구조 설계
    - 프로덕션 ELK/Loki 연계 대비
    """

    def __init__(self, log_dir: str = "logs", filename: str = "llm_operations.jsonl"):
        self.log_dir = log_dir
        self.filepath = os.path.join(log_dir, filename)
        os.makedirs(log_dir, exist_ok=True)
        self._buffer: List[Dict] = []
        self._buffer_size = 100  # 버퍼 크기 (이 크기에 도달하면 flush)

        # Python logging 연동
        self.logger = logging.getLogger("LLMOps")
        self.logger.setLevel(logging.DEBUG)

    def log(self, entry: LLMOperationLog) -> Dict:
        """로그 엔트리를 기록한다."""
        log_dict = asdict(entry)

        # 버퍼에 추가
        self._buffer.append(log_dict)

        # Python logging 출력
        log_msg = (
            f"[{entry.event_type}] {entry.category}/{entry.service} "
            f"status={entry.status} time={entry.response_time_ms:.0f}ms"
        )
        if entry.level == "ERROR":
            self.logger.error(log_msg)
        elif entry.level == "WARNING":
            self.logger.warning(log_msg)
        else:
            self.logger.debug(log_msg)

        # 버퍼 크기 도달 시 flush
        if len(self._buffer) >= self._buffer_size:
            self.flush()

        return log_dict

    def log_request(
        self,
        category: str,
        service: str,
        user_id: str = "",
        session_id: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        response_time_ms: float = 0.0,
        success: bool = True,
        error_type: str = "",
        error_message: str = "",
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """LLM 요청 로그를 간편하게 기록한다."""
        entry = LLMOperationLog(
            event_type="request",
            category=category,
            service=service,
            user_id=user_id,
            session_id=session_id,
            request_id=str(uuid.uuid4())[:8],
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            response_time_ms=response_time_ms,
            status="success" if success else "failure",
            level="INFO" if success else "ERROR",
            error_type=error_type,
            error_message=error_message,
            metadata=metadata or {},
        )
        return self.log(entry)

    def log_session_event(
        self, event: str, user_id: str, session_id: str
    ) -> Dict:
        """세션 이벤트 (시작/종료) 로그"""
        entry = LLMOperationLog(
            event_type="session",
            level="INFO",
            user_id=user_id,
            session_id=session_id,
            metadata={"action": event},
        )
        return self.log(entry)

    def log_system_event(
        self, message: str, level: str = "INFO"
    ) -> Dict:
        """시스템 이벤트 로그"""
        entry = LLMOperationLog(
            event_type="system",
            level=level,
            metadata={"message": message},
        )
        return self.log(entry)

    def flush(self):
        """버퍼의 로그를 파일에 기록한다."""
        if not self._buffer:
            return

        with open(self.filepath, "a", encoding="utf-8") as f:
            for log_dict in self._buffer:
                f.write(json.dumps(log_dict, ensure_ascii=False) + "\n")

        written = len(self._buffer)
        self._buffer.clear()
        self.logger.debug(f"로그 flush 완료: {written}건 → {self.filepath}")

    def read_logs(self, limit: int = 100) -> List[Dict]:
        """저장된 로그 읽기"""
        logs = []
        if not os.path.exists(self.filepath):
            return logs

        with open(self.filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    logs.append(json.loads(line))
                if len(logs) >= limit:
                    break
        return logs

    def get_stats_from_logs(self) -> Dict:
        """저장된 로그에서 통계 추출"""
        logs = self.read_logs(limit=10000)
        if not logs:
            return {"total": 0}

        requests = [l for l in logs if l.get("event_type") == "request"]
        successes = [l for l in requests if l.get("status") == "success"]
        failures = [l for l in requests if l.get("status") == "failure"]

        return {
            "total_logs": len(logs),
            "total_requests": len(requests),
            "success_count": len(successes),
            "failure_count": len(failures),
            "failure_rate": len(failures) / max(len(requests), 1) * 100,
        }


# ──────────────────────────────────────────────
# 단독 실행 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import random

    log_collector = StructuredLogCollector(log_dir="logs")

    # 시뮬레이션 로그 생성
    rng = random.Random(42)
    categorys = ["카테고리A", "카테고리B", "카테고리C", "카테고리D", "카테고리E"]
    services = ["분류", "생성", "대화", "검색", "추천"]

    print("===== JSON 로그 수집 시뮬레이션 =====\n")

    # 세션 시작
    log_collector.log_session_event("session_start", user_id="user_001", session_id="sess_abc")

    # 시스템 이벤트
    log_collector.log_system_event("LLM 서비스 초기화 완료")

    # 요청 로그 100건
    for i in range(100):
        category = rng.choice(categorys)
        service = rng.choice(services)
        success = rng.random() > 0.05

        log_collector.log_request(
            category=category,
            service=service,
            user_id=f"user_{rng.randint(1,50):03d}",
            session_id=f"sess_{rng.randint(1,20):03d}",
            input_tokens=rng.randint(100, 500),
            output_tokens=rng.randint(50, 300),
            response_time_ms=rng.gauss(2000, 500),
            success=success,
            error_type="timeout" if not success else "",
            error_message="응답 시간 초과" if not success else "",
        )

    # 세션 종료
    log_collector.log_session_event("session_end", user_id="user_001", session_id="sess_abc")

    # 최종 flush
    log_collector.flush()

    # 저장된 로그 확인
    print("저장된 로그 파일:", log_collector.filepath)
    stats = log_collector.get_stats_from_logs()
    print(f"총 로그 수     : {stats['total_logs']}")
    print(f"요청 로그      : {stats['total_requests']}")
    print(f"성공           : {stats['success_count']}")
    print(f"실패           : {stats['failure_count']}")
    print(f"실패율         : {stats['failure_rate']:.1f}%")

    # 샘플 로그 출력
    print("\n===== 저장된 로그 샘플 (3건) =====")
    logs = log_collector.read_logs(limit=3)
    for log_entry in logs:
        print(json.dumps(log_entry, ensure_ascii=False, indent=2))
```

```bash
# ▶ 실행
python log_collector.py
```

### 8-2. 실행 결과 예시

```
===== JSON 로그 수집 시뮬레이션 =====

저장된 로그 파일: logs/llm_operations.jsonl
총 로그 수     : 104
요청 로그      : 100
성공           : 95
실패           : 5
실패율         : 5.0%

===== 저장된 로그 샘플 (3건) =====
{
  "log_id": "...",
  "timestamp": "2026-03-11T...",
  "level": "INFO",
  "event_type": "session",
  ...
}
```

### 8-3. JSON 로그 출력 예시

```json
{
  "log_id": "a1b2c3d4",
  "timestamp": "2026-03-11T14:30:22.123456",
  "level": "INFO",
  "event_type": "request",
  "category": "카테고리C",
  "service": "분류",
  "user_id": "user_012",
  "session_id": "sess_005",
  "request_id": "e5f6g7h8",
  "input_tokens": 320,
  "output_tokens": 180,
  "response_time_ms": 2134.5,
  "status": "success",
  "error_type": "",
  "error_message": "",
  "model_name": "Llama-3.1-8B",
  "metadata": {}
}
```

---

## 9. 보고서 자동 생성

### 9-1. 일간/주간 보고서 생성기

> 📁 **파일 위치**: `monitoring_practice/report_generator.py`
> **이 파일의 역할**: 일간/주간 운영 리포트를 자동 생성합니다.

```python
"""report_generator.py - 일간/주간 운영 보고서 자동 생성"""
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from collections import Counter

from metrics_collector import LLMMetricsCollector, generate_simulated_traffic


class ReportGenerator:
    """
    요구사항LLM-MON 대응: 운영 보고서 자동 생성기

    - 일간 보고서: 당일 핵심 메트릭 요약
    - 주간 보고서: 7일간 추이 분석
    - 텍스트 형식 (프로덕션에서는 PDF/HTML 확장)
    """

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_daily_report(
        self,
        collector: LLMMetricsCollector,
        report_date: Optional[str] = None,
    ) -> str:
        """일간 운영 보고서를 생성한다."""
        if report_date is None:
            report_date = datetime.now().strftime("%Y-%m-%d")

        stats = collector.get_summary_stats()
        history = collector.get_history()
        df = pd.DataFrame(history)

        # 카테고리별 통계
        category_stats = {}
        for category in df["category"].unique():
            sub_df = df[df["category"] == category]
            category_stats[category] = {
                "requests": len(sub_df),
                "success_rate": sub_df["success"].mean() * 100,
                "avg_response_time": sub_df["response_time"].mean(),
                "total_tokens": sub_df["input_tokens"].sum() + sub_df["output_tokens"].sum(),
            }

        # 서비스별 통계
        service_stats = {}
        for service in df["service"].unique():
            svc_df = df[df["service"] == service]
            service_stats[service] = {
                "requests": len(svc_df),
                "success_rate": svc_df["success"].mean() * 100,
                "avg_response_time": svc_df["response_time"].mean(),
            }

        # 에러 분석
        errors = df[~df["success"]]
        error_types = errors["error_type"].value_counts().to_dict() if not errors.empty else {}

        # 보고서 생성
        report_lines = [
            "=" * 70,
            f"  LLM 운영 일간 보고서 — {report_date}",
            f"  AI 서비스 플랫폼 (Llama 3.1-8B-Instruct)",
            "=" * 70,
            "",
            "1. 핵심 지표 요약",
            "-" * 40,
            f"  총 요청 수         : {stats['total_requests']:>10,}건",
            f"  성공 건수          : {stats['total_success']:>10,}건",
            f"  실패 건수          : {stats['total_failures']:>10,}건",
            f"  실패율             : {stats['failure_rate']:>10.2f}%",
            f"  평균 응답시간      : {stats['avg_response_time']:>10.3f}초",
            f"  최대 응답시간      : {stats['max_response_time']:>10.3f}초",
            f"  최소 응답시간      : {stats['min_response_time']:>10.3f}초",
            f"  P95 응답시간       : {stats['p95_response_time']:>10.3f}초",
            f"  P99 응답시간       : {stats['p99_response_time']:>10.3f}초",
            f"  총 입력 토큰       : {stats['total_input_tokens']:>10,}",
            f"  총 출력 토큰       : {stats['total_output_tokens']:>10,}",
            f"  총 재시도 횟수     : {stats['total_retries']:>10,}회",
            "",
            "2. 카테고리별 현황",
            "-" * 40,
        ]

        for category, s in sorted(category_stats.items(), key=lambda x: x[1]["requests"], reverse=True):
            report_lines.extend([
                f"  [{category}]",
                f"    요청 수      : {s['requests']:,}건",
                f"    성공률       : {s['success_rate']:.1f}%",
                f"    평균 응답시간: {s['avg_response_time']:.3f}초",
                f"    총 토큰      : {s['total_tokens']:,}",
            ])

        report_lines.extend([
            "",
            "3. 서비스별 현황",
            "-" * 40,
        ])

        for service, s in sorted(service_stats.items(), key=lambda x: x[1]["requests"], reverse=True):
            report_lines.extend([
                f"  [{service}]",
                f"    요청 수      : {s['requests']:,}건",
                f"    성공률       : {s['success_rate']:.1f}%",
                f"    평균 응답시간: {s['avg_response_time']:.3f}초",
            ])

        report_lines.extend([
            "",
            "4. 에러 분석",
            "-" * 40,
        ])

        if error_types:
            for err_type, count in error_types.items():
                report_lines.append(f"  {err_type:20s}: {count:>5}건")
        else:
            report_lines.append("  에러 없음")

        # SLA 준수 여부
        report_lines.extend([
            "",
            "5. SLA 준수 여부",
            "-" * 40,
        ])

        sla_checks = [
            ("평균 응답시간 < 5초", stats["avg_response_time"] < 5.0),
            ("P99 응답시간 < 15초", stats["p99_response_time"] < 15.0),
            ("실패율 < 5%", stats["failure_rate"] < 5.0),
            ("실패율 < 1%", stats["failure_rate"] < 1.0),
        ]
        for name, passed in sla_checks:
            status = "PASS" if passed else "FAIL"
            marker = "[O]" if passed else "[X]"
            report_lines.append(f"  {marker} {name:30s} → {status}")

        report_lines.extend([
            "",
            "=" * 70,
            f"  생성 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"  모델: Llama 3.1-8B-Instruct | F1: 0.92",
            "=" * 70,
        ])

        report_text = "\n".join(report_lines)

        # 파일 저장
        filename = f"daily_report_{report_date}.txt"
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report_text)

        print(f"[저장] 일간 보고서 → {filepath}")
        return report_text

    def generate_weekly_report(
        self,
        daily_stats_list: List[Dict],
        week_start: Optional[str] = None,
    ) -> str:
        """
        주간 운영 보고서를 생성한다.
        daily_stats_list: 7일간의 일별 통계 리스트
        """
        if week_start is None:
            week_start = (datetime.now() - timedelta(days=6)).strftime("%Y-%m-%d")
        week_end = datetime.now().strftime("%Y-%m-%d")

        report_lines = [
            "=" * 70,
            f"  LLM 운영 주간 보고서",
            f"  기간: {week_start} ~ {week_end}",
            f"  AI 서비스 플랫폼 (Llama 3.1-8B-Instruct)",
            "=" * 70,
            "",
            "1. 주간 추이 요약",
            "-" * 40,
        ]

        if daily_stats_list:
            total_requests = sum(d.get("total_requests", 0) for d in daily_stats_list)
            avg_failure = np.mean([d.get("failure_rate", 0) for d in daily_stats_list])
            avg_response = np.mean([d.get("avg_response_time", 0) for d in daily_stats_list])

            report_lines.extend([
                f"  주간 총 요청 수    : {total_requests:>10,}건",
                f"  일평균 요청 수     : {total_requests // max(len(daily_stats_list), 1):>10,}건",
                f"  주간 평균 실패율   : {avg_failure:>10.2f}%",
                f"  주간 평균 응답시간 : {avg_response:>10.3f}초",
                "",
                "2. 일별 추이",
                "-" * 40,
                f"  {'날짜':12s} {'요청수':>8s} {'실패율':>8s} {'응답시간':>10s}",
            ])

            for i, d in enumerate(daily_stats_list):
                day = (datetime.strptime(week_start, "%Y-%m-%d") + timedelta(days=i)).strftime("%Y-%m-%d")
                report_lines.append(
                    f"  {day:12s} {d.get('total_requests', 0):>8,} "
                    f"{d.get('failure_rate', 0):>7.2f}% "
                    f"{d.get('avg_response_time', 0):>9.3f}s"
                )
        else:
            report_lines.append("  데이터 없음")

        report_lines.extend([
            "",
            "=" * 70,
            f"  생성 시각: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
        ])

        report_text = "\n".join(report_lines)

        filename = f"weekly_report_{week_start}_{week_end}.txt"
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report_text)

        print(f"[저장] 주간 보고서 → {filepath}")
        return report_text


# ──────────────────────────────────────────────
# 단독 실행 테스트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import random

    # 데이터 생성
    collector = LLMMetricsCollector()
    generate_simulated_traffic(collector, num_requests=500)

    # 일간 보고서
    generator = ReportGenerator(output_dir="reports")
    daily_report = generator.generate_daily_report(collector, report_date="2026-03-11")
    print(daily_report)

    # 주간 보고서 (7일 시뮬레이션)
    print("\n" + "=" * 70 + "\n")
    rng = random.Random(42)
    weekly_data = []
    for day in range(7):
        daily_collector = LLMMetricsCollector()
        num = rng.randint(300, 800)
        generate_simulated_traffic(daily_collector, num_requests=num, seed=day * 100)
        weekly_data.append(daily_collector.get_summary_stats())

    weekly_report = generator.generate_weekly_report(
        weekly_data, week_start="2026-03-05"
    )
    print(weekly_report)
```

```bash
# ▶ 실행
python report_generator.py
```

### 9-2. 일간 보고서 출력 예시

```
======================================================================
  LLM 운영 일간 보고서 — 2026-03-11
  AI 서비스 플랫폼 (Llama 3.1-8B-Instruct)
======================================================================

1. 핵심 지표 요약
----------------------------------------
  총 요청 수         :        500건
  성공 건수          :        484건
  실패 건수          :         16건
  실패율             :      3.20%
  평균 응답시간      :     2.271초
  P95 응답시간       :     5.893초
  P99 응답시간       :     8.124초

5. SLA 준수 여부
----------------------------------------
  [O] 평균 응답시간 < 5초              → PASS
  [O] P99 응답시간 < 15초              → PASS
  [O] 실패율 < 5%                      → PASS
  [X] 실패율 < 1%                      → FAIL
```

---

## 10. 프로덕션 확장 비교표

### 10-1. 연습 vs 프로덕션 비교

| 항목 | 연습 환경 (본 가이드) | 프로덕션 환경 |
|------|----------------------|-------------|
| **메트릭 수집** | `prometheus_client` (Python 내장) | Prometheus Server + Exporter |
| **시각화** | matplotlib / Streamlit | Grafana 대시보드 |
| **로그 수집** | JSON Lines 파일 | ELK Stack (Elasticsearch + Logstash + Kibana) 또는 Loki |
| **알림** | 콘솔 출력 + 로그 파일 | Grafana Alerting → Slack/이메일/SMS |
| **이상 탐지** | Z-Score (Python) | Prometheus Anomaly Detection + ML 모델 |
| **주제 분류** | 키워드 매핑 | LLM 임베딩 + 클러스터링 (Llama) |
| **보고서** | 텍스트 파일 | PDF/HTML 자동 생성 + 이메일 발송 |
| **스케일** | 단일 프로세스 | 분산 클러스터 (K8s) |
| **데이터 보존** | 메모리 + 로컬 파일 | TimescaleDB / InfluxDB (장기 보존) |
| **접근 제어** | 없음 | RBAC (역할별 대시보드 접근) |
| **실시간성** | 배치 갱신 | 실시간 스트리밍 (WebSocket) |
| **GPU(지피유, Graphics Processing Unit) 모니터링** | 없음 | NVIDIA DCGM Exporter |

### 10-2. 프로덕션 아키텍처 개요

```
┌─────────────────────────────────────────────────────────┐
│                   프로덕션 모니터링 아키텍처                  │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Llama 4.0-32B    ──▶  Prometheus Exporter             │
│  (GPU 클러스터)          │                               │
│                          ▼                               │
│                     Prometheus Server                    │
│                          │                               │
│                    ┌─────┼──────┐                        │
│                    ▼     ▼      ▼                        │
│               Grafana  AlertMgr  Loki                   │
│               (시각화) (알림)   (로그)                    │
│                    │     │      │                        │
│                    ▼     ▼      ▼                        │
│              대시보드  Slack   Kibana                     │
│             (역할별)  /이메일  (로그검색)                  │
│                                                         │
│  ┌──────────────────────────────────────────┐           │
│  │  추가 모니터링 대상                        │           │
│  │  - GPU 사용률 (DCGM)                     │           │
│  │  - 모델 레이턴시 (vLLM metrics)           │           │
│  │  - 토큰 처리량 (tokens/sec)               │           │
│  │  - 큐 대기 길이                           │           │
│  │  - 배치 효율                              │           │
│  └──────────────────────────────────────────┘           │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

### 10-3. Docker Compose (Prometheus + Grafana) 참고

본 가이드의 Python 코드는 Docker 없이 동작하지만, Prometheus + Grafana를 함께 사용하려면 아래 구성을 참고한다.

```yaml
# docker-compose.yml (선택 - 프로덕션 맛보기)
version: "3.8"
services:
  prometheus:
    image: prom/prometheus:v2.50.0
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
    command:
      - "--config.file=/etc/prometheus/prometheus.yml"

  grafana:
    image: grafana/grafana:10.3.0
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    depends_on:
      - prometheus
```

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: "llm_metrics"
    static_configs:
      - targets: ["host.docker.internal:8000"]
```

---

## 11. 연습 체크리스트

### 11-1. 필수 완료 항목

| # | 항목 | 확인 |
|---|------|------|
| 1 | `metrics_collector.py` 실행하여 500건 시뮬레이션 데이터 생성 | ☐ |
| 2 | 요약 통계 출력 확인 (평균/최대/최소/P95/P99 응답시간) | ☐ |
| 3 | `dashboard.py` 실행하여 4패널 대시보드 이미지 생성 | ☐ |
| 4 | 시간대별 요청 추이 차트 확인 | ☐ |
| 5 | 카테고리별 사용량 분포 파이 차트 확인 | ☐ |
| 6 | 응답시간 분포 히스토그램 + P95/P99 표시 확인 | ☐ |
| 7 | 에러율 추이 차트 확인 | ☐ |
| 8 | `anomaly_detector.py` 실행하여 이상치 탐지 결과 확인 | ☐ |
| 9 | Z-Score 기반 응답시간 이상치 목록 확인 | ☐ |
| 10 | 분류 결과 편향 감지 결과 확인 | ☐ |
| 11 | `alert_system.py` 실행하여 임계값 기반 알림 동작 확인 | ☐ |
| 12 | `topic_classifier.py` 실행하여 주제별 자동 분류 결과 확인 | ☐ |
| 13 | 분류 분포 현황 (%) 출력 확인 | ☐ |
| 14 | `log_collector.py` 실행하여 JSON 로그 파일 생성 확인 | ☐ |
| 15 | `logs/llm_operations.jsonl` 파일 내용 확인 | ☐ |
| 16 | `report_generator.py` 실행하여 일간 보고서 생성 | ☐ |
| 17 | `reports/daily_report_2026-03-11.txt` 파일 확인 | ☐ |
| 18 | 주간 보고서 생성 확인 | ☐ |

### 11-2. 선택 심화 항목

| # | 항목 | 확인 |
|---|------|------|
| 1 | Streamlit 대시보드 실행 (`streamlit run dashboard_streamlit.py`) | ☐ |
| 2 | Prometheus HTTP 엔드포인트 실행 후 `localhost:8000/metrics` 접속 | ☐ |
| 3 | Docker Compose로 Prometheus + Grafana 구동 | ☐ |
| 4 | Grafana에서 LLM 메트릭 대시보드 구성 | ☐ |
| 5 | 알림 콜백에 Slack/Discord webhook 연결 | ☐ |
| 6 | 이상 탐지기에 이동평균(Moving Average) 추가 | ☐ |
| 7 | 주제 분류기에 LLM 임베딩 기반 분류 추가 | ☐ |
| 8 | 보고서 HTML/PDF 포맷 출력 추가 | ☐ |

### 11-3. 요구사항대응 자기 점검

아래 요구사항원문 요구사항이 연습을 통해 이해되었는지 확인한다.

| 요구사항원문 요구사항 | 연습으로 이해한 핵심 개념 | 점검 |
|------------------|-------------------------|------|
| 기간별/일별/시간별 요청수·처리건수 집계 | Counter 메트릭 + 시계열 집계 패턴 | ☐ |
| 응답 소요시간(평균/최대/최소) | Histogram 메트릭 + percentile 계산 | ☐ |
| 실패율, 재시도 횟수 | Counter 기반 비율 산출 | ☐ |
| 접속수, 활성 세션수 | Gauge 메트릭 (증감 가능) | ☐ |
| 사용 내역 주제별 자동 분류 | 키워드→프로덕션 임베딩 클러스터링 확장 | ☐ |
| 분류 오류 탐지 (응답 패턴 이상) | Z-Score + 편향 감지 알고리즘 | ☐ |
| 실시간 장애 알림 관리 | 임계값 규칙 + cooldown + 콜백 패턴 | ☐ |
| 역할별 대시보드 | Streamlit 필터 → Grafana RBAC 확장 | ☐ |

---

## 부록 A. 전체 통합 실행 스크립트

모든 모듈을 한 번에 실행하여 결과를 확인하는 통합 스크립트이다.

> 📁 **파일 위치**: `monitoring_practice/run_all.py`
> **이 파일의 역할**: §3~§9의 모든 모듈을 순서대로 호출하여 한 번에 검증합니다.

```python
"""run_all.py - 전체 모니터링 모듈 통합 실행"""
import os
import sys
import random

# 디렉터리 생성
os.makedirs("logs", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("=" * 70)
print("  LLM 모니터링 대시보드 — 전체 통합 실행")
print("  요구사항LLM-MON / LLM-QA 연습")
print("=" * 70)

# ─── 1. 메트릭 수집 ───
print("\n[1/7] 메트릭 수집기 초기화 및 시뮬레이션 트래픽 생성...")
from metrics_collector import LLMMetricsCollector, generate_simulated_traffic

collector = LLMMetricsCollector()
collector.session_start()
collector.session_start()
generate_simulated_traffic(collector, num_requests=500)
stats = collector.get_summary_stats()
print(f"  → 총 {stats['total_requests']}건 수집 완료")
print(f"  → 실패율: {stats['failure_rate']:.2f}%")
print(f"  → 평균 응답시간: {stats['avg_response_time']:.3f}초")

# ─── 2. 대시보드 생성 ───
print("\n[2/7] matplotlib 대시보드 생성...")
from dashboard import create_dashboard, create_service_dashboard

create_dashboard(collector, save_path="dashboard.png")
create_service_dashboard(collector, save_path="service_dashboard.png")

# ─── 3. 이상 탐지 ───
print("\n[3/7] 이상 탐지 실행...")
from anomaly_detector import AnomalyDetector

rng = random.Random(42)
scores = [
    round(rng.uniform(0.8, 1.0), 2) if rng.random() < 0.7
    else round(rng.uniform(0.0, 0.8), 2)
    for _ in range(200)
]

detector = AnomalyDetector(z_threshold=2.5, bias_threshold=0.4)
anomalies = detector.run_all_detections(collector.get_history(), scores=scores)
summary = detector.get_anomaly_summary()
print(f"  → 이상 탐지 건수: {summary['total']}")
print(f"  → 유형별: {summary.get('by_type', {})}")

# ─── 4. 알림 시스템 ───
print("\n[4/7] 알림 시스템 평가...")
from alert_system import AlertSystem

alert_sys = AlertSystem(log_file="logs/alerts.log")
alert_sys.add_default_rules()
fired = alert_sys.evaluate(stats)
print(f"  → 발생 알림: {len(fired)}건")

# ─── 5. 주제별 분류 ───
print("\n[5/7] 주제별 자동 분류...")
from topic_classifier import TopicClassifier, SAMPLE_QUERIES

classifier = TopicClassifier()
classifier.classify_batch(SAMPLE_QUERIES)
dist = classifier.get_distribution_percent()
print(f"  → 분류 완료: {len(SAMPLE_QUERIES)}건")
for topic, pct in dist.items():
    print(f"     {topic}: {pct}%")

# ─── 6. 로그 수집 ───
print("\n[6/7] JSON 로그 수집...")
from log_collector import StructuredLogCollector

log_col = StructuredLogCollector(log_dir="logs")
log_col.log_system_event("통합 실행 시작")
for h in collector.get_history()[:50]:
    log_col.log_request(
        category=h["category"], service=h["service"],
        input_tokens=h["input_tokens"], output_tokens=h["output_tokens"],
        response_time_ms=h["response_time"] * 1000,
        success=h["success"], error_type=h.get("error_type", ""),
    )
log_col.flush()
log_stats = log_col.get_stats_from_logs()
print(f"  → 로그 기록: {log_stats['total_logs']}건")

# ─── 7. 보고서 생성 ───
print("\n[7/7] 보고서 생성...")
from report_generator import ReportGenerator

report_gen = ReportGenerator(output_dir="reports")
report_gen.generate_daily_report(collector, report_date="2026-03-11")

print("\n" + "=" * 70)
print("  전체 통합 실행 완료!")
print("  생성 파일:")
print("    - dashboard.png (4패널 대시보드)")
print("    - service_dashboard.png (서비스별 상세)")
print("    - logs/alerts.log (알림 로그)")
print("    - logs/llm_operations.jsonl (운영 로그)")
print("    - reports/daily_report_2026-03-11.txt (일간 보고서)")
print("=" * 70)
```

```bash
# ▶ 실행 (monitoring_practice 디렉터리에서)
python run_all.py
```

---

## 트러블슈팅

| # | 증상 | 원인 | 해결 방법 |
|---|------|------|----------|
| 1 | Prometheus가 메트릭 수집 대상(target)에서 `DOWN` 표시 | 메트릭 수집기의 HTTP 서버가 실행되지 않았거나, `start_http_server()` 포트가 방화벽에 의해 차단됨 | `start_http_server(8000)` 호출 여부 확인 후 `curl http://localhost:8000/metrics`로 응답 테스트. 방화벽 규칙에서 해당 포트 허용 |
| 2 | Grafana 대시보드에 "No Data" 표시 | Prometheus 데이터소스 URL이 잘못 설정되었거나, 메트릭 이름이 쿼리와 불일치 | Grafana → Settings → Data Sources에서 URL을 `http://prometheus:9090` (Docker) 또는 `http://localhost:9090` (로컬)으로 확인. 메트릭 이름은 `prometheus_client`에 등록한 이름과 정확히 일치해야 함 |
| 3 | `OSError: [Errno 98] Address already in use` (포트 충돌) | 이전 실행에서 종료되지 않은 프로세스가 동일 포트를 점유 중 | Linux/Mac: `lsof -i :8000`으로 PID 확인 후 `kill -9 <PID>`. Windows: `netstat -ano \| findstr :8000`으로 PID 확인 후 `taskkill /PID <PID> /F`. 또는 `start_http_server()`에 다른 포트 번호 지정 |
| 4 | Docker Compose 실행 시 `network monitoring_net not found` | `docker-compose.yml`에 정의된 네트워크가 생성되지 않았거나, 이전 컨테이너 잔여물이 충돌 | `docker-compose down --remove-orphans` 실행 후 `docker-compose up -d`로 재시작. 네트워크 수동 생성: `docker network create monitoring_net` |
| 5 | Streamlit 대시보드에서 한글이 깨져서 표시 (□□□) | matplotlib의 한글 폰트가 설정되지 않았거나 시스템에 한글 폰트 미설치 | Windows: `plt.rcParams['font.family'] = 'Malgun Gothic'` 설정 확인. Linux: `sudo apt install fonts-nanum && fc-cache -fv` 후 `plt.rcParams['font.family'] = 'NanumGothic'` 설정 |
| 6 | `prometheus_client` Counter/Histogram 메트릭 값이 항상 0 | `record_request()` 등 메트릭 기록 메서드가 호출되지 않았거나, 라벨(label) 값이 등록되지 않은 값 사용 | `simulate_traffic()` 함수가 실제로 실행되는지 확인. `CATEGORIES`, `SERVICES` 리스트에 정의된 라벨 값만 사용해야 하며, 오타 시 별도 시계열이 생성되어 기존 쿼리에 집계되지 않음 |
| 7 | JSON 로그 파일(`llm_operations.jsonl`)이 생성되지 않음 | `logs/` 디렉터리가 존재하지 않거나, 파일 쓰기 권한 부족 | `os.makedirs("logs", exist_ok=True)` 호출 확인. `init_project.py` 스크립트를 먼저 실행하여 디렉터리 구조 초기화. Windows에서는 경로에 한글이 포함된 경우 `encoding='utf-8'` 파라미터 추가 |
| 8 | 이상 탐지에서 Z-Score 임계값 초과 알림이 과다 발생 (False Positive) | Z-Score 임계값(`threshold=2.0`)이 너무 낮거나, 초기 데이터가 적어 표준편차가 불안정 | 임계값을 `2.5` 또는 `3.0`으로 상향 조정. 최소 30건 이상의 데이터가 수집된 후부터 이상 탐지를 활성화. `window_size` 파라미터를 늘려 이동 평균 안정화 |
| 9 | `docker logs prometheus` 에서 `yaml: unmarshal errors` 발생 | `prometheus.yml` 설정 파일의 YAML 문법 오류 (들여쓰기 탭 사용, 콜론 뒤 공백 누락 등) | YAML은 탭 대신 공백 2칸 사용. `scrape_configs:` 하위 항목의 들여쓰기 정렬 확인. 온라인 YAML 검증기(yamllint.com)로 문법 사전 검증 후 `docker-compose restart prometheus` |
| 10 | 보고서 자동 생성 시 `KeyError` 또는 빈 보고서 출력 | 메트릭 수집기(`LLMMetricsCollector`)가 초기화만 되고 데이터가 기록되지 않은 상태에서 보고서 생성 시도 | `simulate_traffic(collector, n=50)` 등으로 충분한 테스트 데이터를 먼저 생성한 후 보고서 생성 실행. `collector.get_summary()`의 반환값이 비어 있지 않은지 사전 확인 |

---

참고 모델: Llama 3.1-8B-Instruct, 작성일: 2026-03-11
