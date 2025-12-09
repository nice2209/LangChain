# Step 1: LangChain 기초 학습 (01_basics/)

LangChain의 핵심 개념들을 단계별로 학습합니다.

## 📚 학습 항목

### 1. [prompt_template.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/01_basics/prompt_template.py)
**PromptTemplate 기초**

변수를 포함한 프롬프트를 효율적으로 관리하는 방법을 배웁니다.

```bash
python prompt_template.py
```

**학습 내용:**
- `PromptTemplate` 기본 사용법
- 변수 삽입 (`{variable}` 형식)
- Partial Template (부분 변수 채우기)
- `ChatPromptTemplate` (대화형 프롬프트)
- 실용적인 한글 프롬프트 예제

**핵심 포인트:**
```python
# 기본 사용
template = PromptTemplate.from_template(
    "{topic}에 대해 {style}로 설명해주세요."
)
prompt = template.format(topic="AI", style="쉽게")
```

---

### 2. [llm_chain.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/01_basics/llm_chain.py)
**LLM Chain 만들기**

Ollama LLM과 연결하여 실제로 질문-답변을 수행합니다.

```bash
python llm_chain.py
```

**사전 준비:**
```bash
# Ollama 설치 후
ollama pull gemma3:4b
```

**학습 내용:**
- Ollama LLM 연결 (`ChatOllama`)
- LCEL (LangChain Expression Language) 사용
- Chain 구성: `prompt | llm | output_parser`
- 스트리밍 응답
- 배치 처리

**핵심 포인트:**
```python
# LCEL로 Chain 만들기
chain = prompt | llm | StrOutputParser()
response = chain.invoke({"question": "Python이 뭐야?"})
```

---

### 3. [output_parser.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/01_basics/output_parser.py)
**구조화된 출력 파싱**

LLM의 자유형식 텍스트를 JSON, Pydantic 모델로 변환합니다.

```bash
python output_parser.py
```

**학습 내용:**
- `StrOutputParser` (기본 문자열)
- `JsonOutputParser` (JSON 딕셔너리)
- `PydanticOutputParser` (타입 검증)
- 실용 예제: 상품 리뷰 분석
- 에러 처리

**핵심 포인트:**
```python
# Pydantic으로 구조화
class Person(BaseModel):
    name: str
    age: int
    
parser = PydanticOutputParser(pydantic_object=Person)
chain = prompt | llm | parser
```

---

### 4. [document_loader.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/01_basics/document_loader.py)
**문서 로딩**

파일을 LangChain Document 객체로 로드하고 메타데이터를 관리합니다.

```bash
python document_loader.py
```

**학습 내용:**
- `TextLoader` (단일 파일)
- `DirectoryLoader` (여러 파일)
- Document 객체 구조 (page_content + metadata)
- 커스텀 메타데이터 추가
- 수동으로 Document 생성

**핵심 포인트:**
```python
# 디렉토리 로딩
loader = DirectoryLoader("./docs", glob="*.txt")
documents = loader.load()

# 메타데이터 활용
doc.metadata["category"] = "AI"
```

---

## 🎯 학습 순서

1. **prompt_template.py** → 프롬프트 작성법 익히기
2. **llm_chain.py** → LLM 연결 및 Chain 구성
3. **output_parser.py** → 구조화된 데이터 추출
4. **document_loader.py** → 문서 로딩 (RAG 준비)

---

## 💡 핵심 개념 정리

### LangChain의 주요 구성요소

```
PromptTemplate → LLM → OutputParser
      ↓             ↓          ↓
  프롬프트 관리   모델 실행   결과 파싱
```

### LCEL (LangChain Expression Language)

파이프(`|`) 연산자로 컴포넌트를 쉽게 연결:

```python
chain = template | llm | parser
result = chain.invoke(input_data)
```

### Document 객체

```python
Document(
    page_content="텍스트 내용",  # 실제 문서 내용
    metadata={                   # 추가 정보
        "source": "file.txt",
        "category": "AI"
    }
)
```

---

## 🚀 다음 단계

Step 1를 모두 완료했다면:
- **Step 2**: RAG 업그레이드 ([02_rag_upgrade/](file:///c:/Users/admin/Desktop/LangChain/langchain_study/02_rag_upgrade/))로 이동
- 기초 개념을 실제 RAG 시스템에 적용해봅니다!

---

## ❓ 문제 해결

**Ollama 연결 안 됨**
```bash
# Ollama 실행 확인
ollama list

# 모델 다운로드
ollama pull gemma3:4b
```

**인코딩 에러**
- 파일을 UTF-8로 저장했는지 확인
- `encoding="utf-8"` 파라미터 사용

**파싱 에러**
- LLM의 temperature를 낮춰보세요 (0.1~0.3)
- 프롬프트를 더 명확하게 작성
