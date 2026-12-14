# Black Swan Research Agent (DART · FRED · US–KR Supply Chain · MCP · Eval)

**Bottleneck Score Series (Parts 1–4)**의 후속 연구(Part 5)로, **2022~2023년 거시 긴축 충격(Black Swan)**과 **한·미 AI/반도체 공급망**을 **DART(재무·공시) · FRED(거시경제) · 멀티포맷 문서 처리(PDF/XLSX) · Hybrid RAG · MCP 서버 · 정량 품질 평가 체계(Eval)**로 통합한 재무 리서치 AI Agent입니다.

---

## 1. 연구 배경 및 분석 대상 (4 + 3 + 5 유니버스) 선정 이유

이전 연구([bottleneck_indicators](https://github.com/Seungukeeee/bottleneck_indicators), Parts 1–4)에서는 미국 S&P 500 IT 48개사의 SEC 10-K 단편 텍스트(150~300자)로 `Llama 3.1` 공급망 그래프를 구축했으나, **① 단편 텍스트 기반 추출의 문맥 한계(관계 미분류율 36.4%) ② 대형주 중심 유니버스 한계 ③ 2022~2023 하락장(거시 충격) 스트레스 검증 부재**라는 과제가 남았습니다. 본 프로젝트는 이를 해결하기 위해 **한·미 크로스보더 공급망 + Live DART/FRED + 문서 파싱 + MCP Agent + 정량 평가 체계**로 확장했습니다.

| 구분 | 대상 | 선정 근거 (실험 설계 역할) |
| :--- | :--- | :--- |
| **국내 DART 4개사** *(Live OpenDART)* | **SK하이닉스** | `NVDA/MSFT` AI CapEx의 대표적 **저대체성(Low Substitutability) HBM 병목**. 2023년 적자 전환 → 2024년 최대 실적 반등으로 거시 충격·업황 탄력성 검증에 최적 |
| | **삼성전자** | `NVDA`와 **공급(HBM)·경쟁(파운드리)이 혼재된 복합 노드**(문맥 구분)이자, 다중 사업부(DS/DX/SDC) 표 구조가 복잡해 **PDF/XLSX 표 보존 파싱 테스트베드**로 최적 |
| | **한미반도체** | Part 1의 핵심 한계(*"대형주 48개사만 보느라 놓친 중소형 핵심 병목"*)를 돌파하는 **Hidden Bottleneck (Dual TC Bonder)** 대표주 |
| | **삼성전기** | 소비자 IT 경기·미국 금리·원/달러 환율 민감도를 비교하기 위한 **부품 공급망 대조군 (MLCC / FC-BGA)** |
| **미국 앵커 3곳** | **`NVDA`, `MSFT`, `AMAT`** | Part 1–4에서 검증한 하이퍼스케일러 CapEx 앵커(`MSFT`), AI GPU 병목(`NVDA`), 전공정 장비 병목(`AMAT`)을 한국 DART 기업과 `NetworkX` 그래프로 연결 |
| **FRED 거시 지표 5종** *(Live FRED)* | `FEDFUNDS`, `T10Y2Y`, `BAMLH0A0HYM2`, `DEXKOUS`, `CPIAUCSL` | 2022~2023년 긴축 하락장(금리 급등·장단기 역전·하이일드 신용스프레드·환율·물가) 스트레스 구간을 정량 시계열로 연동 |

---

## 2. 시스템 아키텍처

```mermaid
flowchart LR
    Q["User Query"] --> P["Agent Planner & Abstention Guardrail"]
    P -->|Out-of-scope / Future Forecast| AB["Explicit Abstention (Hallucination Defense)"]
    P -->|Answerable| T["Multi-Tool Orchestrator (Context Compression & Budget)"]
    T --> T1["MCP: get_dart_financials (OpenDART Live / SQLite)"]
    T --> T2["MCP: get_fred_macro (FRED Live / SQLite)"]
    T --> T3["MCP: search_disclosure_docs (PDF/XLSX Table-Preserving + Hybrid RRF RAG)"]
    T --> T4["MCP: query_supply_chain_graph (NetworkX US-KR Graph)"]
    T --> T5["MCP: calculate_financial_metrics (Deterministic Python Calc)"]
    T1 & T2 & T3 & T4 & T5 --> S["Dual LLM Synthesizer (Gemini 3.5 Flash-Lite / Ollama llama3.1)"]
    S --> OUT["Pydantic StructuredResearchReport (Metrics + Citations + Traces)"]
```

### 핵심 설계 포인트
- **역할 분리 & 결정론적 계산**: 영업이익률·YoY 증감률·부채비율·CapEx 비중 등은 LLM이 추정하지 않고 Python 계산 툴(`calculate_financial_metrics`)로 분리해 산술 환각을 원천 차단.
- **표 구조 보존 문서 처리 + Hybrid RAG**: `pypdf`(단순 평문)와 `pdfplumber`/`openpyxl`(Markdown 표 구조 보존) 파서를 분리 적재하고, `SQLite FTS5(BM25)` + 임베딩(`bge-m3` / 경량 해시) **Reciprocal Rank Fusion(RRF)**으로 계정과목·수치 검색 정확도 향상.
- **MCP 서버 (`mcp 2.x` Stdio)**: 5개 도메인 툴을 MCP 표준으로 배포해 Antigravity/VS Code 에이전트에서 직접 호출 가능 (`mcp_config.example.json`).
- **AI 코딩 개발 자동화**: `AGENTS.md` 규칙, 커스텀 스킬(`.agents/skills/run-eval-and-tests/SKILL.md`), `pytest` 16개 단위·통합 테스트로 수정 후 자동 검증 루프 구축.

---

## 3. 정량 검증 결과 (Live DART · FRED 데이터 기준)

### ① PDF 파서 비교 (`pypdf` Naive vs. `pdfplumber` Table-Preserving)
- 4개사 사업보고서 샘플 PDF(각 2p, 재무·사업부문 표 2개 포함) 기준:
  - **Naive (`pypdf`)**: Markdown 표 행 보존 **0건** (행/열 구조 붕괴)
  - **Table-Preserving (`pdfplumber`)**: 파일당 **2/2 표 탐지, 14~15개 Markdown 표 행 보존**

### ② 2×2 통제 평가 (26문항: 21 Answerable + 5 Hallucination Traps)
*Live OpenDART(4개사) + Live FRED(5종, 2022~2025) 적재 DB 기준, 도구·출처 포함 전체 응답(`End-to-End Grounding`)과 LLM 최종 본문만 평가하는 `LLM Synthesis Faithfulness`를 분리 측정*

| 평가 지표 | Gemini<br>Naive RAG | **Gemini (`3.5-flash-lite`)**<br>**Full Agent** | Ollama (`llama3.1`)<br>Naive RAG | **Ollama (`llama3.1`)**<br>**Full Agent** |
| :--- | :---: | :---: | :---: | :---: |
| **End-to-End Numeric Grounding** | 63.49% | **100.0%** (+36.51%p) | 59.13% | **100.0%** (+40.87%p) |
| **LLM Synthesis Faithfulness (본문 기준)** | 61.11% | **100.0%** (+38.89%p) | 50.40% | **95.24%** (+44.84%p) |
| **Tool Selection Accuracy** | 0.0% | **100.0%** | 0.0% | **100.0%** |
| **Citation Recall** | 25.0% | **100.0%** | 25.0% | **100.0%** |
| **Hallucination Defense (기권율)** | 0.0% | **100.0%** | 0.0% | **100.0%** |
| **LLM Fallback Count (JSON/API 오류)** | 0 (0.0%) | **0 (0.0%)** | 0 (0.0%) | **1 (4.76%)** |
| **Avg Latency** | 4.19s | **3.51s** *(4.3s RPM pacing 포함)* | 4.06s | **3.46s** *(압축 전 9.67s)* |

### ③ 핵심 발견 및 실패 케이스 분석 (Error Analysis)
1. **아키텍처 효과가 모델 크기 차이를 압도 (+34.13%p)**:
   - 로컬 8B 모델(`Ollama llama3.1`)도 Full Agent 결합 시 본문 충실도 **95.24%**를 기록해, `Gemini + Naive RAG (61.11%)`를 크게 상회함.
2. **컨텍스트 압축을 통한 지연시간·안정성 개선**:
   - 프롬프트 내 중복 `tool_context` 원문을 제거하고 핵심 수치·출처 중심으로 압축한 결과, `Ollama llama3.1` Agent 평균 지연시간이 **9.67s → 3.46s(-64%, 2.8배 단축)**로 개선되고 90초 타임아웃 2건이 0건으로 해소됨.
   - `Gemini` 무료 티어(15 RPM)는 자동 Pacing + 429 재시도 적용으로 폴백률을 **100%(21/21) → 0%(0/21)**로 제거함.
3. **로컬 8B 모델의 잔여 한계 정량 진단**:
   - **JSON 절단 오류 (1/21, 4.76%)**: `num_predict=512` 상한에서 긴 한국어 JSON 문자열이 미완결(`Unterminated string at char 850`) → `num_predict` 상향 또는 JSON repair 후처리 필요.
   - **복합 질의 본문 수치 생략 (2/21, Q04·Q20)**: 도구 계층은 100% 정확했으나 8B 모델이 요약 문장에서 원천 수치 일부(`159.01`, `558.92`, `5.33`)를 생략 → UI/리포트 계층에서 `key_metrics` 표를 강제 병기하는 하이브리드 출력이 유효함.

---

## 4. 빠른 시작 (Quickstart)

```bash
# 1. 환경변수 설정 (.env는 Git 제외)
cp .env.example .env
# .env에 DART_API_KEY, FRED_API_KEY, GEMINI_API_KEY 입력

# 2. 데이터 적재 (--offline: 샘플 픽스처 / --live: 실시간 DART & FRED API)
.venv/bin/python scripts/bootstrap_data.py --live

# 3. 단위·통합 테스트 (16 tests)
.venv/bin/pytest -v

# 4. 단일 질의 실행
.venv/bin/python scripts/run_agent.py "2022~2023년 미국 기준금리(FEDFUNDS) 급등기에 SK하이닉스의 영업이익률과 NVDA 공급망 병목 관계를 분석해 줘." --provider gemini

# 5. 26문항 정량 평가 (Gemini vs. Ollama)
.venv/bin/python scripts/run_eval.py --provider gemini --output eval_report_gemini.md
.venv/bin/python scripts/run_eval.py --provider ollama --output eval_report_ollama.md
```

### Antigravity / VS Code MCP 서버 연동
`mcp_config.example.json`의 `"black-swan-research"` 블록을 `~/.gemini/config/mcp_config.json`의 `"mcpServers"`에 등록한 뒤 새 대화를 열면 5개 도메인 툴을 에이전트에서 바로 호출할 수 있습니다.
