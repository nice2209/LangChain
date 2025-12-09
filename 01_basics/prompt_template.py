"""
prompt_template.py - LangChain PromptTemplate 기초

📌 학습 목표:
    - PromptTemplate의 기본 사용법 이해
    - 변수 삽입 방법 익히기
    - 한글 프롬프트 작성

📌 실행 방법:
    python prompt_template.py

📌 예상 출력:
    각 예제별로 생성된 프롬프트가 출력됩니다.
"""

from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.prompts import SystemMessagePromptTemplate, HumanMessagePromptTemplate


def example_1_basic_template() -> None:
    """
    예제 1: 기본 PromptTemplate 사용
    
    PromptTemplate은 변수를 포함한 프롬프트를 만들 때 사용합니다.
    {변수명} 형식으로 변수 위치를 지정합니다.
    """
    print("=" * 50)
    print("📝 예제 1: 기본 PromptTemplate")
    print("=" * 50)
    
    # 방법 1: from_template() 사용 (가장 간단)
    template = PromptTemplate.from_template(
        "{topic}에 대해 {style} 스타일로 설명해주세요."
    )
    
    # 변수 값을 넣어 프롬프트 생성
    prompt = template.format(topic="인공지능", style="초등학생도 이해할 수 있는")
    print(f"생성된 프롬프트:\n{prompt}")
    print()
    
    # 방법 2: 명시적으로 input_variables 지정
    template_explicit = PromptTemplate(
        input_variables=["name", "job"],
        template="안녕하세요, 저는 {name}입니다. 직업은 {job}입니다."
    )
    
    prompt2 = template_explicit.format(name="홍길동", job="개발자")
    print(f"명시적 변수 지정:\n{prompt2}")
    print()


def example_2_partial_template() -> None:
    """
    예제 2: Partial Template (부분 변수 채우기)
    
    일부 변수만 먼저 채우고, 나머지는 나중에 채울 수 있습니다.
    재사용 가능한 템플릿을 만들 때 유용합니다.
    """
    print("=" * 50)
    print("📝 예제 2: Partial Template (부분 변수)")
    print("=" * 50)
    
    template = PromptTemplate.from_template(
        "{language}로 {task}를 수행하는 코드를 작성해주세요. 난이도는 {level}입니다."
    )
    
    # "Python"만 먼저 채우기
    python_template = template.partial(language="Python")
    
    # 나머지 변수는 나중에 채우기
    prompt = python_template.format(task="파일 읽기", level="초급")
    print(f"Python 템플릿 사용:\n{prompt}")
    print()


def example_3_chat_prompt_template() -> None:
    """
    예제 3: ChatPromptTemplate (대화형 프롬프트)
    
    ChatGPT 스타일의 대화형 프롬프트를 만듭니다.
    system, human, ai 역할을 구분하여 작성합니다.
    """
    print("=" * 50)
    print("📝 예제 3: ChatPromptTemplate (대화형)")
    print("=" * 50)
    
    # 방법 1: from_messages() 사용
    chat_template = ChatPromptTemplate.from_messages([
        ("system", "당신은 {role} 전문가입니다. 친절하게 답변해주세요."),
        ("human", "{question}")
    ])
    
    messages = chat_template.format_messages(
        role="Python 프로그래밍",
        question="리스트와 튜플의 차이점이 뭔가요?"
    )
    
    print("생성된 메시지:")
    for msg in messages:
        print(f"  [{msg.type}]: {msg.content}")
    print()
    
    # 방법 2: MessagePromptTemplate 사용 (더 세밀한 제어)
    system_template = SystemMessagePromptTemplate.from_template(
        "당신은 {specialty} 분야의 전문 상담사입니다."
    )
    human_template = HumanMessagePromptTemplate.from_template(
        "{user_input}"
    )
    
    chat_template2 = ChatPromptTemplate.from_messages([
        system_template,
        human_template
    ])
    
    messages2 = chat_template2.format_messages(
        specialty="심리",
        user_input="요즘 스트레스를 많이 받아요"
    )
    
    print("MessagePromptTemplate 사용:")
    for msg in messages2:
        print(f"  [{msg.type}]: {msg.content}")
    print()


def example_4_korean_prompts() -> None:
    """
    예제 4: 실용적인 한글 프롬프트 예제들
    
    실제 사용할 수 있는 한글 프롬프트 템플릿들입니다.
    """
    print("=" * 50)
    print("📝 예제 4: 실용적인 한글 프롬프트 예제")
    print("=" * 50)
    
    # 1. 요약 프롬프트
    summary_template = PromptTemplate.from_template("""
다음 텍스트를 {length}로 요약해주세요.

텍스트:
{text}

요약:
""")
    
    sample_text = "인공지능(AI)은 인간의 학습능력, 추론능력, 지각능력을 인공적으로 구현한 컴퓨터 시스템입니다."
    prompt1 = summary_template.format(length="한 문장", text=sample_text)
    print(f"1. 요약 프롬프트:\n{prompt1}")
    
    # 2. 번역 프롬프트
    translation_template = PromptTemplate.from_template("""
다음 {source_lang} 문장을 {target_lang}로 번역해주세요.
자연스러운 표현을 사용해주세요.

원문: {text}
번역:
""")
    
    prompt2 = translation_template.format(
        source_lang="한국어",
        target_lang="영어",
        text="오늘 날씨가 정말 좋네요!"
    )
    print(f"2. 번역 프롬프트:\n{prompt2}")
    
    # 3. 코드 설명 프롬프트
    code_explain_template = PromptTemplate.from_template("""
다음 {language} 코드를 분석하고 설명해주세요.

```{language}
{code}
```

설명 수준: {level}
응답 형식: 1) 코드의 목적 2) 주요 로직 3) 사용된 기술/라이브러리
""")
    
    prompt3 = code_explain_template.format(
        language="python",
        code="def hello(): print('Hello, World!')",
        level="초보자"
    )
    print(f"3. 코드 설명 프롬프트:\n{prompt3}")


def main() -> None:
    """메인 함수: 모든 예제 실행"""
    print("\n🚀 LangChain PromptTemplate 학습 시작!\n")
    
    try:
        example_1_basic_template()
        example_2_partial_template()
        example_3_chat_prompt_template()
        example_4_korean_prompts()
        
        print("=" * 50)
        print("✅ 모든 예제 완료!")
        print("=" * 50)
        print("\n💡 다음 단계: llm_chain.py를 실행하여 실제 LLM과 연동해보세요!")
        
    except Exception as e:
        print(f"❌ 에러 발생: {e}")
        raise


if __name__ == "__main__":
    main()
