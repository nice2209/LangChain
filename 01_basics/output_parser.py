"""
output_parser.py - LangChain Output Parser (구조화된 출력)

📌 학습 목표:
    - LLM의 자유형식 출력을 구조화된 데이터로 변환
    - Pydantic 모델로 데이터 검증
    - JSON 파싱 및 에러 처리

📌 실행 방법:
    python output_parser.py

📌 예상 출력:
    구조화된 데이터 (딕셔너리, Pydantic 객체)
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional


# ===== 설정 =====
MODEL_NAME = "gemma3:4b"

def get_llm() -> ChatOllama:
    """Ollama LLM 인스턴스 생성"""
    return ChatOllama(
        model=MODEL_NAME,
        temperature=0.3,  # 구조화된 출력은 낮은 temperature 권장
        base_url="http://localhost:11434"
    )


def example_1_string_parser() -> None:
    """
    예제 1: StrOutputParser (기본 문자열 파싱)
    
    가장 기본적인 파서입니다.
    LLM 응답에서 순수 텍스트만 추출합니다.
    """
    print("=" * 50)
    print("📝 예제 1: StrOutputParser")
    print("=" * 50)
    
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 간결하게 답변하는 AI입니다."),
        ("human", "{question}")
    ])
    
    # StrOutputParser: 문자열만 추출
    chain = prompt | llm | StrOutputParser()
    
    response = chain.invoke({"question": "Python의 창시자는 누구인가요?"})
    
    print(f"응답 타입: {type(response)}")
    print(f"응답 내용: {response}")
    print()


def example_2_json_parser() -> None:
    """
    예제 2: JsonOutputParser (JSON 형식 파싱)
    
    LLM이 JSON을 출력하도록 유도하고 파싱합니다.
    딕셔너리 형태로 데이터를 받을 수 있습니다.
    """
    print("=" * 50)
    print("🔧 예제 2: JsonOutputParser")
    print("=" * 50)
    
    llm = get_llm()
    
    # JsonOutputParser는 자동으로 format instructions를 제공합니다
    parser = JsonOutputParser()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 정보를 JSON 형식으로 반환하는 AI입니다."),
        ("human", """다음 질문에 대해 JSON 형식으로 답변해주세요.

질문: {question}

{format_instructions}

JSON만 출력하세요:""")
    ])
    
    chain = prompt | llm | parser
    
    try:
        response = chain.invoke({
            "question": "Python의 장점 3가지를 알려주세요",
            "format_instructions": parser.get_format_instructions()
        })
        
        print(f"응답 타입: {type(response)}")
        print(f"응답 내용:")
        print(response)
        print()
        
        # 딕셔너리로 접근 가능
        if isinstance(response, dict) and "advantages" in response:
            print("파싱된 장점들:")
            for idx, adv in enumerate(response["advantages"], 1):
                print(f"  {idx}. {adv}")
        
    except Exception as e:
        print(f"⚠️ JSON 파싱 실패: {e}")
        print("   LLM이 항상 완벽한 JSON을 출력하지는 않습니다.")
    
    print()


def example_3_pydantic_parser() -> None:
    """
    예제 3: PydanticOutputParser (Pydantic 모델 파싱)
    
    가장 강력한 파서입니다.
    타입 검증, 필수 필드 체크, 기본값 설정 등이 가능합니다.
    """
    print("=" * 50)
    print("🎯 예제 3: PydanticOutputParser")
    print("=" * 50)
    
    # Pydantic 모델 정의
    class Person(BaseModel):
        """사람 정보 모델"""
        name: str = Field(description="사람의 이름")
        age: int = Field(description="나이")
        occupation: str = Field(description="직업")
        hobbies: List[str] = Field(description="취미 목록")
        email: Optional[str] = Field(default=None, description="이메일 (선택)")
    
    llm = get_llm()
    
    # Pydantic 파서 생성
    parser = PydanticOutputParser(pydantic_object=Person)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 정보를 구조화하는 AI입니다."),
        ("human", """다음 텍스트에서 사람 정보를 추출해주세요.

텍스트: {text}

{format_instructions}

JSON으로만 출력하세요:""")
    ])
    
    chain = prompt | llm | parser
    
    try:
        sample_text = "김철수는 30살이고 개발자로 일하고 있습니다. 취미는 독서, 등산, 프로그래밍입니다."
        
        response = chain.invoke({
            "text": sample_text,
            "format_instructions": parser.get_format_instructions()
        })
        
        print(f"응답 타입: {type(response)}")
        print(f"응답 객체: {response}")
        print()
        
        # Pydantic 모델로 접근
        print("파싱된 정보:")
        print(f"  이름: {response.name}")
        print(f"  나이: {response.age}세")
        print(f"  직업: {response.occupation}")
        print(f"  취미: {', '.join(response.hobbies)}")
        print(f"  이메일: {response.email if response.email else '미제공'}")
        
    except ValidationError as e:
        print(f"⚠️ 데이터 검증 실패: {e}")
    except Exception as e:
        print(f"⚠️ 파싱 실패: {e}")
    
    print()


def example_4_practical_example() -> None:
    """
    예제 4: 실용적인 예제 - 상품 리뷰 분석
    
    실제 사용 사례: 리뷰 텍스트를 분석하여 구조화된 데이터 추출
    """
    print("=" * 50)
    print("🛍️ 예제 4: 상품 리뷰 분석")
    print("=" * 50)
    
    # 리뷰 분석 모델
    class ProductReview(BaseModel):
        """상품 리뷰 분석 결과"""
        product_name: str = Field(description="상품명")
        rating: int = Field(description="평점 (1-5)", ge=1, le=5)
        sentiment: str = Field(description="감정 (긍정/부정/중립)")
        pros: List[str] = Field(description="장점 목록")
        cons: List[str] = Field(description="단점 목록")
        summary: str = Field(description="리뷰 요약 (한 문장)")
    
    llm = get_llm()
    parser = PydanticOutputParser(pydantic_object=ProductReview)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "당신은 상품 리뷰를 분석하는 전문가입니다."),
        ("human", """다음 리뷰를 분석해주세요.

리뷰:
{review}

{format_instructions}

JSON으로만 출력하세요:""")
    ])
    
    chain = prompt | llm | parser
    
    try:
        sample_review = """
        이 노트북은 정말 가볍고 성능도 훌륭합니다. 
        배터리 수명이 길어서 하루 종일 사용 가능하고, 디스플레이도 선명합니다.
        다만 가격이 비싸고, 포트가 부족한 게 아쉽습니다.
        전반적으로 만족스러운 제품입니다. 별 4개 드립니다.
        """
        
        response = chain.invoke({
            "review": sample_review,
            "format_instructions": parser.get_format_instructions()
        })
        
        print("📊 분석 결과:")
        print(f"  상품: {response.product_name}")
        print(f"  평점: {'⭐' * response.rating} ({response.rating}/5)")
        print(f"  감정: {response.sentiment}")
        print(f"\n  장점:")
        for pro in response.pros:
            print(f"    ✅ {pro}")
        print(f"\n  단점:")
        for con in response.cons:
            print(f"    ❌ {con}")
        print(f"\n  요약: {response.summary}")
        
    except Exception as e:
        print(f"⚠️ 분석 실패: {e}")
    
    print()


def example_5_error_handling() -> None:
    """
    예제 5: 에러 처리 및 재시도
    
    LLM이 잘못된 형식을 출력할 때 대처하는 방법
    """
    print("=" * 50)
    print("🔧 예제 5: 에러 처리")
    print("=" * 50)
    
    class SimpleData(BaseModel):
        """간단한 데이터 모델"""
        title: str = Field(description="제목")
        count: int = Field(description="개수")
    
    llm = get_llm()
    parser = PydanticOutputParser(pydantic_object=SimpleData)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "JSON 형식으로만 답변하세요."),
        ("human", "{question}\n\n{format_instructions}")
    ])
    
    chain = prompt | llm
    
    try:
        # 파서 없이 먼저 raw 응답 확인
        raw_response = chain.invoke({
            "question": "Python 학습 자료 3개",
            "format_instructions": parser.get_format_instructions()
        })
        
        print(f"Raw 응답:\n{raw_response.content}\n")
        
        # 이제 파싱 시도
        try:
            parsed = parser.parse(raw_response.content)
            print(f"✅ 파싱 성공:")
            print(f"  제목: {parsed.title}")
            print(f"  개수: {parsed.count}")
        except Exception as parse_error:
            print(f"⚠️ 파싱 실패: {parse_error}")
            print("   💡 해결 방법:")
            print("      1. temperature를 낮추기 (더 일관된 출력)")
            print("      2. 프롬프트를 더 명확하게 작성")
            print("      3. Fallback 값 사용")
        
    except Exception as e:
        print(f"❌ 실행 에러: {e}")
    
    print()


def main() -> None:
    """메인 함수: 모든 예제 실행"""
    print("\n🚀 LangChain Output Parser 학습 시작!\n")
    
    try:
        example_1_string_parser()
        example_2_json_parser()
        example_3_pydantic_parser()
        example_4_practical_example()
        example_5_error_handling()
        
        print("=" * 50)
        print("✅ 모든 예제 완료!")
        print("=" * 50)
        print("\n💡 주요 포인트:")
        print("   - StrOutputParser: 간단한 텍스트 추출")
        print("   - JsonOutputParser: 딕셔너리 형태 데이터")
        print("   - PydanticOutputParser: 타입 검증 + 구조화 (권장)")
        print("\n💡 다음 단계: document_loader.py로 문서 로딩을 배워보세요!")
        
    except Exception as e:
        print(f"❌ 에러 발생: {e}")
        raise


if __name__ == "__main__":
    main()
