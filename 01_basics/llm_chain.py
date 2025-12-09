"""
llm_chain.py - LangChain과 Ollama LLM 연동

📌 학습 목표:
    - Ollama LLM 연결 방법
    - LangChain Expression Language (LCEL) 사용
    - Chain 구성 및 실행

📌 사전 요구사항:
    1. Ollama 설치 및 실행
    2. 모델 다운로드: ollama pull gemma3:4b

📌 실행 방법:
    python llm_chain.py

📌 예상 출력:
    LLM이 생성한 답변이 출력됩니다.
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Any


# ===== 설정 =====
MODEL_NAME = "gemma3:4b"
OLLAMA_BASE_URL = "http://localhost:11434"


def get_llm() -> ChatOllama:
    """
    Ollama LLM 인스턴스 생성
    
    ChatOllama 파라미터:
        - model: 사용할 모델명
        - temperature: 창의성 (0=결정적, 1=창의적)
        - base_url: Ollama 서버 주소
    """
    return ChatOllama(
        model=MODEL_NAME,
        temperature=0.7,
        base_url=OLLAMA_BASE_URL
    )


def example_1_simple_call() -> None:
    """
    예제 1: 가장 간단한 LLM 호출
    
    LLM을 직접 호출하여 응답을 받습니다.
    """
    print("=" * 50)
    print("🤖 예제 1: 간단한 LLM 호출")
    print("=" * 50)
    
    llm = get_llm()
    
    # 직접 호출
    response = llm.invoke("안녕하세요! 간단히 자기소개 해주세요.")
    
    print(f"응답:\n{response.content}")
    print()


def example_2_lcel_chain() -> None:
    """
    예제 2: LCEL(LangChain Expression Language)로 Chain 만들기
    
    LCEL은 '|' 연산자로 컴포넌트를 연결합니다:
    prompt | llm | output_parser
    
    이 방식이 LangChain의 최신 권장 방식입니다.
    """
    print("=" * 50)
    print("🔗 예제 2: LCEL Chain")
    print("=" * 50)
    
    llm = get_llm()
    
    # 프롬프트 템플릿 생성
    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 친절한 AI 어시스턴트입니다. 한국어로 답변해주세요."),
        ("human", "{question}")
    ])
    
    # 출력 파서 (문자열 추출)
    output_parser = StrOutputParser()
    
    # LCEL로 Chain 구성: prompt → llm → output_parser
    chain = prompt | llm | output_parser
    
    # Chain 실행
    question = "Python이 인기 있는 이유 3가지를 알려주세요."
    print(f"질문: {question}")
    print()
    
    response = chain.invoke({"question": question})
    print(f"답변:\n{response}")
    print()


def example_3_multiple_variables() -> None:
    """
    예제 3: 여러 변수를 사용하는 Chain
    
    여러 개의 입력 변수를 받아 처리합니다.
    """
    print("=" * 50)
    print("📝 예제 3: 여러 변수 Chain")
    print("=" * 50)
    
    llm = get_llm()
    
    # 여러 변수를 포함한 프롬프트
    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 {role} 입니다."),
        ("human", "{topic}에 대해 {style}로 설명해주세요. {length} 정도로 작성해주세요.")
    ])
    
    chain = prompt | llm | StrOutputParser()
    
    # 변수들을 딕셔너리로 전달
    response = chain.invoke({
        "role": "과학 교사",
        "topic": "블랙홀",
        "style": "초등학생도 이해할 수 있게",
        "length": "3문장"
    })
    
    print("질문: 블랙홀에 대해 초등학생도 이해할 수 있게 설명")
    print(f"\n답변:\n{response}")
    print()


def example_4_streaming() -> None:
    """
    예제 4: 스트리밍 응답
    
    LLM 응답을 실시간으로 스트리밍합니다.
    ChatGPT처럼 글자가 하나씩 나타나는 효과입니다.
    """
    print("=" * 50)
    print("🌊 예제 4: 스트리밍 응답")
    print("=" * 50)
    
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 시인입니다."),
        ("human", "{theme}에 대한 짧은 시를 써주세요.")
    ])
    
    chain = prompt | llm | StrOutputParser()
    
    print("질문: '가을'에 대한 짧은 시")
    print("\n답변 (스트리밍):")
    
    # stream()으로 스트리밍 응답 받기
    for chunk in chain.stream({"theme": "가을"}):
        print(chunk, end="", flush=True)
    
    print("\n")


def example_5_batch_processing() -> None:
    """
    예제 5: 배치 처리
    
    여러 입력을 한 번에 처리합니다.
    """
    print("=" * 50)
    print("📦 예제 5: 배치 처리")
    print("=" * 50)
    
    llm = get_llm()
    
    prompt = PromptTemplate.from_template(
        "{word}의 반대말은 무엇인가요? 한 단어로만 답해주세요."
    )
    
    chain = prompt | llm | StrOutputParser()
    
    # 여러 입력을 리스트로 전달
    words = [
        {"word": "뜨거운"},
        {"word": "밝은"},
        {"word": "기쁜"}
    ]
    
    print("배치 질문:")
    for w in words:
        print(f"  - {w['word']}의 반대말은?")
    
    # batch()로 한 번에 처리
    responses = chain.batch(words)
    
    print("\n답변:")
    for word, response in zip(words, responses):
        print(f"  - {word['word']} → {response.strip()}")
    print()


def main() -> None:
    """메인 함수: 모든 예제 실행"""
    print("\n🚀 LangChain + Ollama LLM Chain 학습 시작!\n")
    print(f"📌 사용 모델: {MODEL_NAME}")
    print(f"📌 Ollama 서버: {OLLAMA_BASE_URL}")
    print()
    
    try:
        example_1_simple_call()
        example_2_lcel_chain()
        example_3_multiple_variables()
        example_4_streaming()
        example_5_batch_processing()
        
        print("=" * 50)
        print("✅ 모든 예제 완료!")
        print("=" * 50)
        print("\n💡 다음 단계: output_parser.py로 구조화된 출력을 배워보세요!")
        
    except ConnectionError:
        print("❌ Ollama 서버에 연결할 수 없습니다.")
        print("   ollama serve 명령어로 Ollama를 실행해주세요.")
    except Exception as e:
        print(f"❌ 에러 발생: {e}")
        print("\n💡 해결 방법:")
        print(f"   1. Ollama가 실행 중인지 확인: ollama list")
        print(f"   2. 모델 다운로드: ollama pull {MODEL_NAME}")
        raise


if __name__ == "__main__":
    main()
