# Step 3: Memory - 대화 기억하는 챗봇 (03_memory/)

LangChain의 다양한 Memory 유형을 학습하고 실용적인 챗봇을 만듭니다.

## 📚 학습 항목

### 1. [conversation_memory.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/03_memory/conversation_memory.py)
**BufferMemory와 WindowMemory**

```bash
python conversation_memory.py
```

**학습 내용:**
- `ConversationBufferMemory` - 모든 대화 저장
- `ConversationBufferWindowMemory` - 최근 N개만 저장
- 수동 Memory 관리
- 두 Memory 비교

| Memory | 장점 | 단점 | 사용 시점 |
|--------|------|------|-----------|
| Buffer | 전체 문맥 유지 | 토큰 증가 | 짧은 대화 |
| Window | 토큰 제한 | 오래된 정보 손실 | 긴 대화 |

---

### 2. [summary_memory.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/03_memory/summary_memory.py)
**SummaryMemory - 대화 요약**

```bash
python summary_memory.py
```

**학습 내용:**
- `ConversationSummaryMemory` - 대화를 요약하여 저장
- 토큰 절약 효과
- Summary vs Buffer 비교

**핵심:**
- LLM이 대화를 자동으로 요약
- 긴 대화에서 토큰 절약
- 요약 시 LLM 호출 발생 (비용 증가)

---

### 3. [entity_memory.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/03_memory/entity_memory.py)
**EntityMemory - 엔티티 추출**

```bash
python entity_memory.py
```

**학습 내용:**
- `ConversationEntityMemory` - 중요 정보만 추출
- 이름, 장소, 날짜 등 엔티티 저장
- 구조화된 정보 관리

**적합한 사용 사례:**
- 고객 정보 관리
- 프로젝트 추적
- 복잡한 정보 체계화

---

### 4. [chatbot_with_memory.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/03_memory/chatbot_with_memory.py)
**실용 챗봇 구현**

```bash
python chatbot_with_memory.py
```

**주요 기능:**
- 사용자 정보 자동 기억 (이름, 나이, 직업)
- 최근 5개 대화 기억 (WindowMemory)
- 대화 저장/불러오기 (JSON)
- CLI 명령어 지원

**명령어:**
```
/profile  - 내 프로필 보기
/save     - 대화 저장
/load     - 대화 불러오기
/clear    - 초기화
/exit     - 종료
```

---

## 💡 Memory 유형 비교표

| Memory 유형 | 저장 방식 | 토큰 사용 | LLM 호출 | 추천 사용 사례 |
|-------------|-----------|-----------|----------|----------------|
| **Buffer** | 전체 저장 | 많음 | 없음 | 짧은 대화, Q&A |
| **Window** | 최근 N개 | 중간 | 없음 | 일반 챗봇 |
| **Summary** | 요약 저장 | 적음 | 있음 | 긴 대화, 토큰 절약 |
| **Entity** | 엔티티만 | 적음 | 있음 | 정보 관리, CRM |

---

## 🎯 실전 사용 팁

### 1. 짧은 상담 챗봇
```python
memory = ConversationBufferMemory()  # 전체 문맥 유지
```

### 2. 일반 대화 챗봇
```python
memory = ConversationBufferWindowMemory(k=10)  # 최근 10개
```

### 3. 장시간 대화
```python
memory = ConversationSummaryMemory(llm=llm)  # 요약 저장
```

### 4. 고객 정보 관리
```python
memory = ConversationEntityMemory(llm=llm)  # 엔티티 추출
```

---

## 🔧 Memory 커스터마이징

### Window 크기 조정
```python
# 최근 5개만 기억
memory = ConversationBufferWindowMemory(k=5)
```

### 수동 대화 추가
```python
memory.save_context(
    {"input": "안녕하세요"},
    {"output": "안녕하세요!"}
)
```

### Memory 초기화
```python
memory.clear()
```

### Memory 내용 확인
```python
history = memory.load_memory_variables({})
print(history)
```

---

## 📊 예제 대화 (chatbot_with_memory.py)

```
💬 나: 안녕하세요! 제 이름은 김철수입니다.
🤖 봇: 안녕하세요 김철수님! 만나서 반갑습니다.

💬 나: 저는 25살이고 개발자로 일해요.
🤖 봇: 25살에 개발자시라니 멋지네요!

💬 나: /profile
👤 내 프로필:
   name: 김철수
   age: 25
   job: 개발자

💬 나: 제 이름이 뭐였죠?
🤖 봇: 김철수님이세요!
```

---

## ❓ 문제 해결

**Memory가 작동하지 않음**
- `return_messages=True` 설정 확인
- `memory_key` 이름이 프롬프트와 일치하는지 확인

**대화가 기억되지 않음**
- Window 크기(`k`) 확인
- Clear 호출 여부 확인

**한국어 엔티티 인식 안 됨**
- EntityMemory는 영어에 최적화
- 한국어는 수동 추출 권장 (chatbot_with_memory.py 참고)

---

## 🚀 다음 단계

- **Step 4**: Agent ([04_agent/](file:///c:/Users/admin/Desktop/LangChain/langchain_study/04_agent/))
- AI가 스스로 도구를 선택하고 사용하는 방법 배우기!
