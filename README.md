# SPX 0DTE Quant Bot (Open-Source Reference Implementation)

> **출처 (Original Specification Attribution)**  
> 본 오픈소스 구현체는 아카라이브 주식 채널에 **최하영** 님이 공개한 **SPX 0DTE 옵션 퀀트 봇 사양**을 기반으로 제작되었습니다.  
> 원문 링크: <https://arca.live/b/stock/191772600?category=Docs&p=1>

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib)-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 개요 (Overview)

Cboe SPX 0DTE 유럽형 옵션(정규장 마감 16:00 ET 현금 정산)을 대상으로 하는 **비대칭 팻테일 확률 기반 OTM 수직 크레딧 스프레드(Bull Put / Bear Call) 퀀트 봇**의 오픈소스 Python 구현체입니다.

외부 수치 라이브러리(`numpy`, `scipy`) 없이 **순수 Python 표준 라이브러리**만으로 정규화 Student-t 누적분포함수($T_\nu$), 심슨 3점 적분, 장중 U자형 분산 시계, 3단계 진입 캐스케이드, 보수적 이산 켈리 사이징, Cboe COB 원자적 멀티레그 체결 상태 머신, 청산 규칙 및 워크포워드 검증 지표를 모두 구현했습니다.

---

## 사양 ↔ 코드 매핑 (Specification Coverage)

| 사양 절 | 핵심 내용 | 구현 모듈 |
| :--- | :--- | :--- |
| **1. 상품 정의 및 거래비용 정규화** | 만기 페이오프 식 (1), 정규화 단가/수수료 식 (2), 최소 폭 조건 식 (3) ($W \in \{10, 15, 20, 25\}$pt) | `src/spx_0dte_bot/pricing.py`<br>`src/spx_0dte_bot/config.py` |
| **2. 변동성 추정 및 장중 분산 시계** | 26개 15분봉, 야간 갭 제외 7거래일 EWMA 식 (4), 90분 Garman–Klass 식 (5), VIX1D/0DTE ATM IV 하한선 및 피드 장애 폴백 식 (6), 기간구조 역전 필터, 180일 U자형 장중 분산 시계 $\tau_{\text{eff}}(t)$ 식 (7), 거시 일정(조기폐장/FOMC/CPI·PPI·NFP) 차단 | `src/spx_0dte_bot/volatility.py` |
| **3. 비대칭 팻테일 확률 및 스프레드 가치평가** | Black-Scholes $d_2, P_{\text{BS}}$ 식 (8), 핀닝 수축 + 단위분산 정규화 Student-t 비대칭 팻테일 $P_{\text{fat}}$ ($\nu_{\text{down}} \in [3.5, 4.5], \nu_{\text{up}} \in [6.0, 8.0]$) 식 (9), 심슨 3점 적분 $V_{\text{true}}$ 식 (10) | `src/spx_0dte_bot/pricing.py` |
| **4. 진입 시그널 및 동적 행사가 선택** | 경로 효율성 `ER`, `same_side`, `RVOL_TOD`, $\rho_\sigma$ 식 (11), 공통 유동성 게이트 식 (12), 3단계 캐스케이드(`US-TR` → `US-BO` → `US-CV`, Table 1), `S_open`/`VWAP` 뒤편 우선, 기대 로그 성장률 $G$ 최대화 식 (13) | `src/spx_0dte_bot/signals.py` |
| **5.1 보수적 이산 켈리 사이징** | $V_{\text{eff}} = \min(V_{\text{stage}}, c + e_{\max})$, 이산 켈리 $f^*, f$ 식 (14), 정수 계약 수량 $N$ ($N=0$ 시 올림 금지) 식 (15), Table 2 최소 자본 산출 | `src/spx_0dte_bot/sizing.py` |
| **5.2 원자적 멀티레그 체결 (Cboe COB)** | 자연가 IOC 게이트, 미드 대기 후 30초 1틱 하향 조정(최대 2–3회, TTL 180–300초), 방향 반전 즉시 취소, 소프트 경계 이탈 15초 연속 위반 취소, 60초 쿨다운, 50% 미만 부분 체결 1회 잔량 보충 | `src/spx_0dte_bot/execution.py` |
| **5.3 청산 규칙** | 조기 익절(TP) GTC 콤보 지정가 및 무수수료 현금정산 예외 식 (16), 변동성 정규화 이탈 손절(Breach SL, $T_{\text{sl}}=3\text{–}5$분) 식 (17), 15:50 ET 마감 핀 가드(EOD) 식 (18) | `src/spx_0dte_bot/execution.py` |
| **6. 워크포워드 검증 절차** | Brier Score & 확률 캘리브레이션, 자연가 양보 슬리피지/수수료 반영 백테스트, VIX 레짐별(`<15`, `15–22`, `>22`) 분해, IBKR 어댑터 스켈레톤 | `src/spx_0dte_bot/backtest.py`<br>`src/spx_0dte_bot/execution.py` |

---

## 빠른 시작 (Quick Start)

### 1. 설치 (선택 사항 — 표준 라이브러리만으로 즉시 실행 가능)

```bash
git clone https://github.com/ohhyeongeun/spx-0dte-quant-bot.git
cd spx-0dte-quant-bot
pip install -e .
```

### 2. 단위 테스트 실행

```bash
# Linux / macOS
PYTHONPATH=src python -m unittest discover -s tests -v

# Windows (PowerShell)
$env:PYTHONPATH="src"; python -m unittest discover -s tests -v
```

### 3. CLI 실행 (Table 2, 자산 프리셋 데모, Calmar/Sharpe 파라미터 튜닝)

```bash
# Table 2: SPX / XSP 스프레드 폭별 1계약 최대 위험 및 최소 운용 자본 출력
PYTHONPATH=src python -m spx_0dte_bot.cli table2 --preset spx
PYTHONPATH=src python -m spx_0dte_bot.cli table2 --preset xsp

# 60거래일 합성 0DTE 데모 백테스트 실행 (슬리피지 35% 양보 반영)
PYTHONPATH=src python -m spx_0dte_bot.cli demo --preset spx --days 60 --equity 15000 --seed 42

# Table 1 별표(*) 파라미터 그리드 서치 (Calmar 또는 Sharpe 목적함수)
PYTHONPATH=src python -m spx_0dte_bot.cli tune --preset spx --objective calmar --days 30 --top 5

# 무의존성 REST API 서버 실행 (웹앱 연동 / 헬스체크 / 가치평가 / 백테스트 / 튜닝)
PYTHONPATH=src python -m spx_0dte_bot.cli serve --host 127.0.0.1 --port 8080
```

### 4. 백엔드 엔지니어링 & REST API 엔드포인트

- **프로덕션 오케스트레이션 (`engine.py`)**: 주문 멱등성 키(중복 주문 차단), 일일 손실 한도 & 누적 낙폭 킬스위치, Stale 시세 피드 차단, SQLite WAL 상태 영속화, Append-only JSONL 감사 로그.
- **데이터 검증 로더 (`data_io.py`)**: 15분봉 OHLCV CSV 단조 증가·일관성 검증 및 1분 NBBO 옵션 체인 교차 호가 필터링.
- **REST API (`api.py`)**: `GET /health`, `GET /api/v1/table2?preset=spx`, `POST /api/v1/price`, `POST /api/v1/backtest`, `POST /api/v1/tune` (64 KiB 페이로드 제한, CORS, `X-Request-ID`, `X-Process-Time-Ms`).

---

## 원작자 Q&A 반영 실전 운용 노트 (Author Q&A Notes)

원글 댓글 Q&A에서 원작자(최하영)님이 추가로 밝힌 실전 운용 핵심 사항을 코드 프리셋(`StrategyConfig.for_preset(...)`) 및 튜너(`tuner.py`)에 반영했습니다:

- **자산별 권장 초기 자본 & 스프레드 폭**
  - **SPX** (`--preset spx`): 초기 자본 `$15,000+`, 스프레드 폭 `10~15pt`, 현금 정산(만기 보유 가능)
  - **XSP** (`--preset xsp`): 초기 자본 `$5,000+`, 스프레드 폭 `3~4pt`, 현금 정산
  - **개별 주식 / ETF** (`--preset equity`, 예: SPYM): 당일 만기 옵션이 있는 날만 거래, **장 마감 전 무조건 강제 청산(`MANDATORY_PRE_CLOSE`)**, **배당락일(`EX_DIVIDEND`) 거래 차단**
  - **코인 옵션** (`--preset btc`, 예: BTC): 현금 정산 구조, 원글 수익률 그래프는 BTC 실거래 기준
- **파라미터 튜닝**: 사양에 적힌 기본값은 개별 주식·코인 실거래 기준이므로, SPX/XSP 적용 시 **Calmar (`CAGR / MDD`)** 또는 **Sharpe (`CAGR / Vol`)** 목적함수로 최소 15분봉/1분봉 데이터에서 워크포워드 재보정이 필요합니다.
- **실전 체결 및 데이터**: 실제 SPX 콤보 주문은 유동성 급변 구간을 제외하면 미드 가격 기준 넓어도 5틱 이내에서 체결되는 편이며, 고빈도 백테스트 데이터는 증권사 API로 1분 단위 실시간 수집을 권장합니다.
- **켈리 사이징 원칙**: 켈리 계산 계약 수 `N = 0`이면 절대 1계약으로 올림하지 않고 당일 진입을 건너뜁니다.

---

## 프로젝트 구조

```text
spx-0dte-quant-bot/
├── pyproject.toml
├── LICENSE
├── README.md
├── src/
│   └── spx_0dte_bot/
│       ├── __init__.py
│       ├── config.py        # 전체 사양 파라미터 (dataclass)
│       ├── models.py        # Bar15m, OptionQuote, VerticalSpreadCandidate, Position 등
│       ├── pricing.py       # 식 (1)-(3), (8)-(10), 순수 Python Student-t CDF
│       ├── volatility.py    # 식 (4)-(7), EWMA, Garman-Klass, 분산 시계, 거시 일정
│       ├── signals.py       # 식 (11)-(13), Table 1 3단계 캐스케이드
│       ├── sizing.py        # 식 (14)-(15), Table 2 보수적 이산 켈리
│       ├── execution.py     # 5.2 Cboe COB 상태 머신, 5.3 TP/Breach SL/EOD, IBKR 스켈레톤
│       ├── backtest.py      # 6절 워크포워드 지표 (Brier, Calibration, VIX 레짐) & 데모 엔진
│       ├── tuner.py         # Calmar(CAGR/MDD) & Sharpe(CAGR/Vol) Table 1 파라미터 튜너
│       └── cli.py           # CLI 엔트리포인트 (demo, table2, tune)
└── tests/
    └── test_bot.py          # 전 수식, 프리셋, 튜너 검증 단위 테스트 (18개)
```

---

## 실전 투입 전 주의사항 및 면책 조항 (Disclaimer)

- 본 저장소의 기본 파라미터(`Table 1`의 별표 `*` 항목 등)는 원 사양의 초기 기준값이며, 원작자께서도 언급하셨듯 **SPX/XSP/개별 종목·코인 옵션별 과거 호가 데이터(최소 1–2년 1분 NBBO)에 대한 워크포워드 보정(Calmar / Sharpe 기준)**과 **20–30거래일 모의 체결 검증**이 필수적입니다.
- 본 코드는 **교육 및 연구 목적의 오픈소스 레퍼런스 구현체**이며, 투자 권유나 수익 보장을 하지 않습니다. 실제 자금 운용에 따른 모든 책임은 사용자 본인에게 있습니다.

## License

MIT License — 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.
