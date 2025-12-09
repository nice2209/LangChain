# Step 2: RAG 업그레이드 (02_rag_upgrade/)

기존 RAG를 LangChain으로 리팩토링하여 더 강력하고 유지보수하기 쉬운 시스템으로 만듭니다.

## 🚀 실행 방법

```bash
cd 02_rag_upgrade
python main_langchain.py
```

**데모 모드** (미리 정의된 질문 실행):
```bash
python main_langchain.py --demo
```

## 📁 파일 구조

- [config.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/02_rag_upgrade/config.py) - 모든 설정 관리
- [prompts.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/02_rag_upgrade/prompts.py) - 프롬프트 템플릿
- [utils.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/02_rag_upgrade/utils.py) - 문서 로딩, 벡터 저장소
- [main_langchain.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/02_rag_upgrade/main_langchain.py) - CLI 메인 앱
- `documents/` - 문서 폴더 (자동 생성)
- `chroma_db/` - 벡터 DB (자동 생성)

## ✨ 새로운 기능

### 1. 대화 히스토리 유지
이전 대화를 기억하며 문맥을 이해합니다.

```
User: 인공지능이 뭐야?
Bot: 인공지능은...

User: 그것의 활용 분야는?  ← "그것" = 인공지능
Bot: 인공지능의 활용 분야는...
```

### 2. 출처 표시
답변의 근거가 되는 문서를 자동으로 표시합니다.

```
📚 출처:
1. ai_intro.txt
2. ml_basics.txt (페이지 2)
```

### 3. 여러 파일 형식 지원
- **TXT**: 일반 텍스트
- **MD**: 마크다운 문서
- **PDF**: PDF 문서 (pypdf 설치 필요)

### 4. LCEL 기반 Chain
최신 LangChain 패턴 사용:

```python
chain = (
    RunnableParallel(
        context=retriever | format_docs,
        question=RunnablePassthrough()
    )
    | prompt | llm | parser
)
```

### 5. CLI 명령어
- `/history` - 대화 기록 보기
- `/clear` - 대화 기록 지우기
- `/help` - 도움말
- `/exit` - 종료

## 🆚 기존 RAG와 비교

| 기능 | 기존 RAG | LangChain RAG |
|------|----------|---------------|
| 코드 길이 | 길고 복잡 | **간결하고 명확** |
| 대화 기억 | 직접 구현 필요 | **내장 지원** |
| 출처 표시 | 수동 처리 | **자동 처리** |
| 프롬프트 관리 | 하드코딩 | **템플릿 시스템** |
| 확장성 | 어려움 | **쉬움** |
| 유지보수 | 어려움 | **쉬움** |

## 💡 주요 개념

### ConversationalRAG 클래스

```python
class ConversationalRAG:
    def __init__(self):
        # LLM, 벡터 저장소, Chain 초기화
        
    def ask(self, question):
        # 1. 관련 문서 검색
        # 2. LLM에 질문 + 문서 전달
        # 3. 답변 생성 및 출처 표시
        
    def get_history(self):
        # 대화 기록 반환
```

### Retriever

벡터 저장소에서 관련 문서를 검색:

```python
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}  # 상위 3개 문서
)
```

### LCEL Chain

파이프라인 구성:

```python
# 병렬 실행: context 검색 + question 전달
parallel = RunnableParallel(
    context=retriever | format_docs,
    question=RunnablePassthrough()
)

# 전체 Chain
chain = parallel | prompt | llm | parser
```

## 📝 커스터마이징

### 문서 추가

`documents/` 폴더에 파일을 추가하고, `chroma_db/` 폴더를 삭제 후 재실행:

```bash
rm -r chroma_db/      # 또는 폴더 직접 삭제
python main_langchain.py
```

### 설정 변경

[config.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/02_rag_upgrade/config.py)에서 수정:

```python
CHUNK_SIZE = 500           # 청크 크기
RETRIEVER_K = 3            # 검색 문서 수
MAX_HISTORY_LENGTH = 10    # 최대 대화 기록
```

### 프롬프트 수정

[prompts.py](file:///c:/Users/admin/Desktop/LangChain/langchain_study/02_rag_upgrade/prompts.py)에서 템플릿 변경:

```python
RAG_QA_TEMPLATE = """당신의 커스텀 프롬프트..."""
```

## 🔍 예제 대화

```
💬 질문: RAG가 뭐야?
🤖 답변: RAG(Retrieval-Augmented Generation)는 대규모 언어 모델(LLM)의 
성능을 향상시키는 기술입니다...

📚 출처:
1. rag_concept.txt

💬 질문: 그것의 장점은?
🤖 답변: RAG의 주요 장점은 다음과 같습니다:
- 최신 정보 제공 가능
- 정확성 향상 (환각 감소)
- 출처 제공 가능
...

📚 출처:
1. rag_concept.txt
```

## ❓ 문제 해결

**벡터 저장소 생성 시간이 오래 걸림**
- 정상입니다. 문서가 많으면 시간이 걸릴 수 있습니다
- 한 번 생성되면 `chroma_db/`에 저장되어 재사용됩니다

**검색 결과가 정확하지 않음**
- `CHUNK_SIZE` 조정 (500~1000)
- `RETRIEVER_K` 증가 (3~5)
- 더 구체적인 질문 사용

**대화 문맥을 이해하지 못함**
- 현재 버전은 히스토리를 저장하지만 재구성하지 않습니다
- 더 명확한 질문 사용 권장
- 또는 질문 재구성 Chain 추가 (고급)

## 🚀 다음 단계

- **Step 3**: Memory ([03_memory/](file:///c:/Users/admin/Desktop/LangChain/langchain_study/03_memory/))
- 다양한 Memory 유형을 배우고 더 똑똑한 챗봇 만들기!
