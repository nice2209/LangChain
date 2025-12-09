# Step 4: AI Agent - 도구 사용하는 AI (04_agent/)

LangChain Agent를 학습하여 AI가 스스로 도구를 선택하고 사용하는 방법을 배웁니다.

## 🧠 Agent란?

**Agent = LLM + Tools + ReAct Pattern**

Agent는 주어진 질문을 해결하기 위해:
1. **생각**하고 (Reasoning)
2. **도구를 선택**하여 (Tool Selection)
3. **실행**하고 (Acting)
4. **결과를 관찰**합니다 (Observation)

이 과정을 반복하여 최종 답변에 도달합니다.

---

## 📚 학습 항목

### 1. [calculator_agent.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/04_agent/calculator_agent.py)
**계산기 Agent 기초**

```bash
python calculator_agent.py
```

**학습 내용:**
- `@tool` 데코레이터로 도구 만들기
- `create_react_agent` 사용
- Agent가 스스로 도구 선택
- 복잡한 계산 문제 해결

**도구 만들기:**
```python
@tool
def add(a: float, b: float) -> float:
    """두 숫자를 더합니다."""  # Docstring 필수!
    return a + b
```

---

### 2. [search_agent.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/04_agent/search_agent.py)
**검색 Agent**

```bash
python search_agent.py
```

**학습 내용:**
- RAG 검색을 Agent 도구로 활용
- 여러 도구 조합 (검색 + 계산 + 시간)
- Agent가 상황에 맞게 도구 선택

---

### 3. [multi_tool_agent.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/04_agent/multi_tool_agent.py)
**복잡한 멀티툴 Agent**

```bash
python multi_tool_agent.py
```

**학습 내용:**
- 여러 단계의 추론
- 도구 체이닝 (결과를 다음 도구의 입력으로)
- 복잡한 질문 분해하여 해결

**예시:**
```
질문: "스티브 잡스가 태어났을 때 아인슈타인은 몇 살?"
→ 1. 스티브 잡스 출생년 검색
→ 2. 아인슈타인 출생년 검색
→ 3. 년도 차이 계산
→ 답변
```

---

### 4. [custom_agent.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/04_agent/custom_agent.py)
**실전 커스텀 Agent**

```bash
python custom_agent.py
```

**학습 내용:**
- 실용적인 도구 (날씨, 번역, 이메일, 상품 검색)
- 개인 비서 Agent
- 쇼핑 도우미 Agent

---

## 🔄 ReAct 패턴

Agent의 사고 과정:

```
Question: 25 + 17은?

Thought: 덧셈 도구를 사용해야겠다
Action: add
Action Input: {"a": 25, "b": 17}
Observation: 42

Thought: 이제 답을 알았다
Final Answer: 42입니다
```

---

## 🛠️ Tool 만들기 가이드

### 1. 기본 구조
```python
from langchain_core.tools import tool

@tool
def my_tool(param: str) -> str:
    """
    도구 설명 (Agent가 이걸 보고 판단!)
    param: 파라미터 설명
    """
    # 구현
    return result
```

### 2. 필수 요소
- **Docstring**: Agent가 도구를 이해하는데 사용
- **타입 힌트**: 입력/출력 타입 명시
- **에러 처리**: 예상 가능한 에러 처리

### 3. 좋은 도구 vs 나쁜 도구

| 좋은 도구 | 나쁜 도구 |
|-----------|-----------|
| 명확한 이름 (`search_weather`) | 모호한 이름 (`process`) |
| 구체적인 설명 | 설명 없음 |
| 하나의 명확한 기능 | 여러 기능 혼재 |
| 에러 처리 | 에러 방치 |

---

## 💡 Agent vs Chain

| 구분 | Chain | Agent |
|------|-------|-------|
| 실행 흐름 | 미리 정의됨 | 동적으로 결정 |
| 도구 선택 | 수동 | 자동 |
| 복잡도 | 낮음 | 높음 |
| 유연성 | 낮음 | 높음 |
| 사용 시점 | 단순 작업 | 복잡한 작업 |

**Chain:** A → B → C (고정)  
**Agent:** A → ? (상황에 따라 B 또는 C 또는 D)

---

## 🎯 실전 활용 사례

### 1. 데이터 분석 Agent
```python
tools = [
    query_database,      # SQL 쿼리
    create_chart,        # 차트 생성
    calculate_stats      # 통계 계산
]
```

### 2. 고객 지원 Agent
```python
tools = [
    search_faq,          # FAQ 검색
    create_ticket,       # 티켓 생성
    check_order_status   # 주문 조회
]
```

### 3. 콘텐츠 생성 Agent
```python
tools = [
    search_web,          # 웹 검색
    generate_image,      # 이미지 생성
    write_blog_post      # 블로그 작성
]
```

---

## ⚠️ Agent 사용 시 주의사항

1. **비용**: 여러 번 LLM 호출 → 비용 증가
2. **속도**: Chain보다 느림
3. **안정성**: 항상 올바르게 동작하지 않을 수 있음
4. **max_iterations**: 무한 루프 방지 필수
5. **도구 설명**: Docstring 명확하게 작성

---

## 🔧 Agent 디버깅

**`verbose=True` 사용:**
```python
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,  # 사고 과정 출력
    handle_parsing_errors=True
)
```

**출력 예시:**
```
> Entering new AgentExecutor chain...
Thought: 날씨 정보가 필요하다
Action: get_weather
Action Input: {"city": "서울"}
Observation: 서울 날씨: 맑음, 15°C
```

---

## 🚀 다음 단계

축하합니다! 🎉  
LangChain 기초~Agent까지 모든 학습을 완료했습니다!

**이제 할 수 있는 것:**
- ✅ 프롬프트 템플릿 관리
- ✅ LLM Chain 구성
- ✅ RAG 시스템 구축
- ✅ Memory로 대화 기억
- ✅ Agent로 복잡한 작업 자동화

**더 나아가기:**
- LangGraph (복잡한 Agent 워크플로우)
- LangSmith (디버깅 & 모니터링)
- 프로덕션 배포
- 자신만의 프로젝트 만들기!
