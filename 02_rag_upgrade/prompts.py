"""
prompts.py - RAG 프롬프트 템플릿 관리

RAG 시스템에서 사용하는 모든 프롬프트를 관리합니다.
"""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# ===== RAG 질문-답변 프롬프트 =====
RAG_QA_TEMPLATE = """당신은 문서를 참고하여 정확하게 답변하는 AI 어시스턴트입니다.

다음 규칙을 따라주세요:
1. 주어진 문맥(context)만을 사용하여 답변하세요
2. 문맥에 답이 없으면 "제공된 문서에서 관련 정보를 찾을 수 없습니다"라고 답하세요
3. 한국어로 친절하게 답변하세요
4. 가능하면 구체적인 예시를 들어 설명하세요

문맥:
{context}

질문: {question}

답변:"""


# ===== 대화형 RAG 프롬프트 (히스토리 포함) =====
CONVERSATIONAL_RAG_TEMPLATE = """당신은 문서를 참고하여 정확하게 답변하는 AI 어시스턴트입니다.
이전 대화 내용을 기억하고 자연스럽게 대화를 이어가세요.

다음 규칙을 따라주세요:
1. 주어진 문맥(context)만을 사용하여 답변하세요
2. 이전 대화를 참고하여 "그것", "그 사람" 등의 대명사를 이해하세요
3. 문맥에 답이 없으면 "제공된 문서에서 관련 정보를 찾을 수 없습니다"라고 답하세요
4. 한국어로 친절하고 자연스럽게 답변하세요

문맥:
{context}

현재 질문: {question}

답변:"""


# ===== 질문 재구성 프롬프트 =====
QUESTION_REWRITE_TEMPLATE = """이전 대화를 참고하여 현재 질문을 독립적인 질문으로 재구성하세요.

이전 대화:
{chat_history}

현재 질문: {question}

재구성된 질문 (대명사를 구체적인 명사로 바꾸고, 이전 문맥 없이도 이해 가능하게):"""


# ===== 출처 포맷팅 프롬프트 =====
def format_sources(documents) -> str:
    """
    검색된 문서들을 출처 형식으로 포맷팅합니다.
    
    Args:
        documents: 검색된 Document 객체 리스트
    
    Returns:
        출처 정보 문자열
    """
    if not documents:
        return ""
    
    sources = []
    for idx, doc in enumerate(documents, 1):
        source = doc.metadata.get("source", "Unknown")
        # 경로에서 파일명만 추출
        import os
        filename = os.path.basename(source)
        
        # 페이지 번호가 있으면 포함
        page = doc.metadata.get("page", None)
        if page is not None:
            sources.append(f"{idx}. {filename} (페이지 {page})")
        else:
            sources.append(f"{idx}. {filename}")
    
    return "\n".join(sources)


def get_rag_prompt() -> ChatPromptTemplate:
    """
    기본 RAG 프롬프트를 반환합니다.
    """
    return ChatPromptTemplate.from_template(RAG_QA_TEMPLATE)


def get_conversational_rag_prompt() -> ChatPromptTemplate:
    """
    대화형 RAG 프롬프트를 반환합니다 (히스토리 포함).
    """
    return ChatPromptTemplate.from_messages([
        ("system", CONVERSATIONAL_RAG_TEMPLATE),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])


def get_question_rewrite_prompt() -> ChatPromptTemplate:
    """
    질문 재구성 프롬프트를 반환합니다.
    """
    return ChatPromptTemplate.from_template(QUESTION_REWRITE_TEMPLATE)


if __name__ == "__main__":
    # 프롬프트 테스트
    print("📝 RAG 프롬프트 템플릿 미리보기\n")
    
    print("=" * 50)
    print("1. 기본 RAG 프롬프트")
    print("=" * 50)
    prompt = get_rag_prompt()
    print(prompt.format(
        context="Python은 1991년에 만들어진 프로그래밍 언어입니다.",
        question="Python은 언제 만들어졌나요?"
    ))
    print()
    
    print("=" * 50)
    print("2. 출처 포맷팅 예시")
    print("=" * 50)
    from langchain_core.documents import Document
    sample_docs = [
        Document(page_content="...", metadata={"source": "docs/ai.txt"}),
        Document(page_content="...", metadata={"source": "docs/ml.txt", "page": 3})
    ]
    print(format_sources(sample_docs))
