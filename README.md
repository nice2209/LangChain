# 🚀 LangChain 학습 프로젝트

RAG와 Ollama 경험이 있는 개발자를 위한 LangChain 체계적 학습 프로젝트입니다.

**학습 시간:** 약 2-3시간  
**난이도:** 초중급 (Python 기초 지식 필요)  
**모델:** Ollama gemma3:4b (로컬 LLM)

---

## 📋 목차

- [LangChain이란?](#-langchain이란)
- [왜 LangChain을 사용하나?](#-왜-langchain을-사용하나)
- [사전 준비](#-사전-준비)
- [학습 로드맵](#-학습-로드맵)
- [빠른 시작](#-빠른-시작)
- [트러블슈팅](#-트러블슈팅)

---

## 🤔 LangChain이란?

> **한 줄 요약: LangChain은 LLM을 쉽게 사용하게 해주는 "껍데기(프레임워크)"다!**

LangChain 자체는 AI가 아닙니다. **다양한 LLM(ChatGPT, Gemma, Llama 등)을 편하게 사용할 수 있게 해주는 도구 모음**입니다.

```
┌─────────────────────────────────────────────────────────┐
│                    LangChain (껍데기)                    │
├─────────────────────────────────────────────────────────┤
│  Prompts   │  프롬프트 템플릿 관리                        │
│  Chains    │  컴포넌트 연결 (| 파이프라인)                 │
│  Memory    │  대화 기억                                  │
│  Agents    │  도구 사용 + 자율 판단                       │
│  RAG       │  검색 + 생성                                │
├─────────────────────────────────────────────────────────┤
│                    ↓ 실제 LLM 호출 ↓                     │
├─────────────────────────────────────────────────────────┤
│   Ollama   │   OpenAI   │   Claude   │   Gemini   │ ... │
│  (gemma)   │   (GPT-4)  │  (Claude)  │  (Gemini)  │     │
└─────────────────────────────────────────────────────────┘
```

### 핵심 포인트

| 구분 | 설명 |
|------|------|
| **LangChain** | LLM을 쉽게 쓰게 해주는 프레임워크 (껍데기) |
| **LLM** | 실제 AI 두뇌 (Ollama, OpenAI 등) |
| **LCEL** | `prompt | llm | parser` 파이프로 연결 |
| **장점** | LLM 교체 쉬움, 코드 재사용, 모듈화 |

---

## 💡 왜 LangChain을 사용하나?

### Before LangChain (직접 구현)
```python
# 프롬프트 하드코딩
prompt = f"다음 질문에 답하세요: {question}"

# LLM 호출
response = ollama.generate(prompt)

# 수동 파싱
answer = response['text'].strip()

# 대화 기록 수동 관리
history.append({"q": question, "a": answer})
```

### After LangChain
```python
# 템플릿 관리
prompt = PromptTemplate.from_template("{question}")

# Chain 구성 (LCEL)
chain = prompt | llm | output_parser

# 메모리 자동 관리
chain_with_memory = chain | memory

# 실행
answer = chain.invoke({"question": question})
```

**장점:**
- ✅ 코드 간결화 (50% 이상 감소)
- ✅ 재사용성 증가
- ✅ 유지보수 용이
- ✅ 검증된 패턴 사용

---

## 🛠️ 사전 준비

### 1. Python 설치
Python 3.9 이상 필요

### 2. Ollama 설치 및 모델 다운로드

```bash
# Ollama 설치: https://ollama.ai

# 모델 다운로드
ollama pull gemma3:4b

# 확인
ollama list
```

### 3. 의존성 설치

```bash
cd langchain_study
pip install -r requirements.txt
```

---

## 🗺️ 학습 로드맵

### [Step 1: 기초](/01_basics/) (20분)
**LangChain 핵심 개념**

- ✅ PromptTemplate - 프롬프트 관리
- ✅ LLM Chain - LCEL패턴
- ✅ Output Parser - 구조화된 출력
- ✅ Document Loader - 문서 로딩

**결과물:** LangChain 기본 문법 이해

---

### [Step 2: RAG 업그레이드](/02_rag_upgrade/) (30분)
**기존 RAG를 LangChain으로**

- ✅ 대화 히스토리 유지
- ✅ 출처 표시 기능
- ✅ 프롬프트 템플릿 관리
- ✅ CLI 인터페이스

**결과물:** 실용적인 대화형 RAG 시스템

**명령어:**
```bash
cd 02_rag_upgrade
python main_langchain.py
```

---

### [Step 3: Memory](/03_memory/) (25분)
**대화 기억하는 챗봇**

- ✅ ConversationBufferMemory (전체 저장)
- ✅ ConversationWindowMemory (최근 N개)
- ✅ ConversationSummaryMemory (요약 저장)
- ✅ ConversationEntityMemory (엔티티 추출)
- ✅ 실용 챗봇 구현

**결과물:** 사용자 정보를 기억하는 챗봇

**명령어:**
```bash
cd 03_memory
python chatbot_with_memory.py
```

---

### [Step 4: Agent](/04_agent/) (30분)
**도구 사용하는 AI**

- ✅ Calculator Agent (도구 만들기)
- ✅ Search Agent (RAG + 검색)
- ✅ Multi-Tool Agent (복잡한 추론)
- ✅ Custom Agent (실전 도구)

**결과물:** 스스로 판단하고 도구를 선택하는 AI

**명령어:**
```bash
cd 04_agent
python calculator_agent.py
python custom_agent.py
```

---

## 🚀 빠른 시작

### 1. 프로젝트 클론 또는 다운로드
```bash
cd langchain_study
```

### 2. 환경 설정
```bash
# 의존성 설치
pip install -r requirements.txt

# Ollama 모델 다운로드
ollama pull gemma3:4b
```

### 3. Step 1부터 순서대로 학습
```bash
cd 01_basics
python prompt_template.py
python llm_chain.py
python output_parser.py
python document_loader.py
```

### 4. 각 단계 완료 후 README.md 확인

---

## 📊 프로젝트 구조

```
langchain_study/
├── 01_basics/              # Step 1: 기초
│   ├── prompt_template.py
│   ├── llm_chain.py
│   ├── output_parser.py
│   ├── document_loader.py
│   └── README.md
│
├── 02_rag_upgrade/         # Step 2: RAG
│   ├── config.py
│   ├── prompts.py
│   ├── utils.py
│   ├── main_langchain.py   # 👈 대화형 RAG 실행
│   ├── documents/          # 문서 폴더
│   └── README.md
│
├── 03_memory/              # Step 3: Memory
│   ├── conversation_memory.py
│   ├── summary_memory.py
│   ├── entity_memory.py
│   ├── chatbot_with_memory.py  # 👈 실용 챗봇
│   └── README.md
│
├── 04_agent/               # Step 4: Agent
│   ├── calculator_agent.py
│   ├── search_agent.py
│   ├── multi_tool_agent.py
│   ├── custom_agent.py     # 👈 실전 Agent
│   └── README.md
│
├── requirements.txt
├── .env.example
└── README.md (이 파일)
```

---

## 🎯 학습 목표별 가이드

### "RAG 시스템을 개선하고 싶어요"
→ **Step 2 (RAG 업그레이드)**로 이동

### "챗봇이 대화를 기억했으면 좋겠어요"
→ **Step 3 (Memory)**로 이동

### "AI가 스스로 도구를 사용했으면 좋겠어요"
→ **Step 4 (Agent)**로 이동

### "처음부터 차근차근 배우고 싶어요"
→ **Step 1 (기초)**부터 순서대로

---

## ❓ 트러블슈팅

### Ollama 연결 실패
```bash
# Ollama 실행 확인
ollama list

# 서비스 재시작
ollama serve

# 모델 다시 다운로드
ollama pull gemma3:4b
```

### 모듈 import 에러
```bash
# 가상환경 재생성
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### ChromaDB 에러
```bash
# ChromaDB 폴더 삭제 후 재생성
rm -rf chroma_db/  # Windows: rmdir /s chroma_db
python main_langchain.py
```

### 한글 인코딩 에러
```bash
# 파일이 UTF-8로 저장되었는지 확인
# 코드에 encoding="utf-8" 명시
```

### Agent가 동작하지 않음
- **원인:** Docstring 누락 또는 불명확
- **해결:** Tool의 Docstring을 명확하게 작성
- `verbose=True`로 Agent 사고 과정 확인

---

## 📚 추가 학습 자료

- [LangChain 공식 문서](https://python.langchain.com/)
- [LangChain GitHub](https://github.com/langchain-ai/langchain)
- [Ollama 문서](https://ollama.ai/)
- [ChromaDB 문서](https://docs.trychroma.com/)

---

## 🎓 학습 완료 후

### 습득한 기술
- ✅ LangChain 핵심 개념 및 패턴
- ✅ RAG 시스템 구축 (대화형)
- ✅ Memory 종류별 활용법
- ✅ Agent 만들기 및 도구 개발

### 다음 단계 제안
1. **프로젝트 만들기**
   - 개인 문서 기반 Q&A 챗봇
   - 업무 자동화 Agent
   - 고객 지원 챗봇

2. **고급 주제**
   - LangGraph (Agent 워크플로우)
   - LangSmith (디버깅/모니터링)
   - Vector DB 최적화

3. **프로덕션 배포**
   - FastAPI로웹 API 구축
   - Docker 컨테이너화
   - 클라우드 배포

---

## 📝 라이센스

이 프로젝트는 학습 목적으로 자유롭게 사용, 수정, 배포 가능합니다.

---

## 🙋 질문 & 피드백

문제가 있거나 개선 제안이 있다면 Issue를 등록해주세요!

**Happy Learning! 🚀**
