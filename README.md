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

### 3. CLI 실행 (Table 2 확인 및 합성 데이터 데모 백테스트)

```bash
# Table 2: 스프레드 폭별 1계약 최대 위험 및 최소 운용 자본 출력
PYTHONPATH=src python -m spx_0dte_bot.cli table2

# 60거래일 합성 SPX 0DTE 데모 백테스트 실행 (슬리피지 35% 양보 반영)
PYTHONPATH=src python -m spx_0dte_bot.cli demo --days 60 --equity 15000 --seed 42
```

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
│       └── cli.py           # CLI 엔트리포인트 (demo, table2)
└── tests/
    └── test_bot.py          # 전 수식 및 규칙 검증 단위 테스트 (16개)
```

---

## 실전 투입 전 주의사항 및 면책 조항 (Disclaimer)

- 본 저장소의 기본 파라미터(`Table 1`의 별표 `*` 항목 등)는 원 사양의 초기 기준값이며, 원작자께서도 언급하셨듯 **SPX/XSP/개별 종목·코인 옵션별 과거 호가 데이터(최소 1–2년 1분 NBBO)에 대한 워크포워드 보정(Calmar / Sharpe 기준)**과 **20–30거래일 모의 체결 검증**이 필수적입니다.
- 본 코드는 **교육 및 연구 목적의 오픈소스 레퍼런스 구현체**이며, 투자 권유나 수익 보장을 하지 않습니다. 실제 자금 운용에 따른 모든 책임은 사용자 본인에게 있습니다.

## License

MIT License — 자세한 내용은 [LICENSE](LICENSE) 파일을 참조하세요.
