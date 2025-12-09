"""
document_loader.py - LangChain Document Loaders

📌 학습 목표:
    - 다양한 형식의 파일을 Document 객체로 로드
    - 메타데이터 추가 및 활용
    - 여러 파일을 한 번에 로드하는 방법

📌 실행 방법:
    python document_loader.py

📌 예상 출력:
    로드된 Document 객체들과 메타데이터
"""

from langchain_core.documents import Document
from pathlib import Path
from typing import List


# ===== 설정 =====
SAMPLE_DIR = Path(__file__).parent / "sample_documents"


def load_text_file(filepath: Path, encoding: str = "utf-8") -> Document:
    """
    텍스트 파일을 Document 객체로 로드합니다.
    
    Args:
        filepath: 파일 경로
        encoding: 인코딩
    
    Returns:
        Document 객체
    """
    with open(filepath, "r", encoding=encoding) as f:
        content = f.read()
    
    return Document(
        page_content=content,
        metadata={"source": str(filepath)}
    )


def load_directory(directory: Path, pattern: str = "*.txt", encoding: str = "utf-8") -> List[Document]:
    """
    디렉토리 내 모든 파일을 Document 객체로 로드합니다.
    
    Args:
        directory: 디렉토리 경로
        pattern: 파일 패턴 (예: "*.txt")
        encoding: 인코딩
    
    Returns:
        Document 객체 리스트
    """
    documents = []
    for filepath in directory.glob(pattern):
        doc = load_text_file(filepath, encoding)
        documents.append(doc)
    return documents


def setup_sample_files() -> None:
    """
    예제용 샘플 파일들 생성
    
    실제 프로젝트에서는 이미 존재하는 파일을 사용합니다.
    """
    # 샘플 디렉토리 생성
    SAMPLE_DIR.mkdir(exist_ok=True)
    
    # 샘플 텍스트 파일 1
    with open(SAMPLE_DIR / "ai_intro.txt", "w", encoding="utf-8") as f:
        f.write("""인공지능(AI) 소개

인공지능(Artificial Intelligence)은 인간의 학습능력, 추론능력, 지각능력을 
인공적으로 구현한 컴퓨터 시스템입니다.

주요 분야:
1. 머신러닝 (Machine Learning)
2. 딥러닝 (Deep Learning)
3. 자연어 처리 (NLP)
4. 컴퓨터 비전 (Computer Vision)

AI는 다양한 산업에서 활용되고 있으며, 미래 기술의 핵심입니다.""")
    
    # 샘플 텍스트 파일 2
    with open(SAMPLE_DIR / "python_intro.txt", "w", encoding="utf-8") as f:
        f.write("""Python 프로그래밍 언어

Python은 1991년 귀도 반 로섬이 개발한 고급 프로그래밍 언어입니다.

특징:
- 읽기 쉬운 문법
- 풍부한 라이브러리
- 다양한 용도 (웹, AI, 데이터 분석 등)
- 활발한 커뮤니티

Python은 초보자도 쉽게 배울 수 있으면서도 강력한 언어입니다.""")
    
    # 샘플 텍스트 파일 3
    with open(SAMPLE_DIR / "langchain_intro.txt", "w", encoding="utf-8") as f:
        f.write("""LangChain 프레임워크

LangChain은 LLM(Large Language Model) 애플리케이션 개발을 위한 프레임워크입니다.

주요 구성요소:
- Prompts: 프롬프트 템플릿 관리
- Models: 다양한 LLM 통합
- Chains: 여러 컴포넌트 연결
- Memory: 대화 기록 저장
- Agents: 자율적 작업 수행

LangChain을 사용하면 복잡한 AI 애플리케이션을 쉽게 만들 수 있습니다.""")
    
    print(f"✅ 샘플 파일 생성 완료: {SAMPLE_DIR}")
    print()


def example_1_single_text_file() -> None:
    """
    예제 1: 단일 텍스트 파일 로드
    
    load_text_file을 사용하여 하나의 텍스트 파일을 로드합니다.
    """
    print("=" * 50)
    print("📄 예제 1: 단일 텍스트 파일 로드")
    print("=" * 50)
    
    doc = load_text_file(SAMPLE_DIR / "ai_intro.txt")
    
    print(f"문서 내용 (처음 200자):")
    print(doc.page_content[:200])
    print()
    
    print(f"메타데이터:")
    for key, value in doc.metadata.items():
        print(f"  {key}: {value}")
    print()


def example_2_directory_loading() -> None:
    """
    예제 2: 디렉토리 내 모든 파일 로드
    
    load_directory로 폴더 안의 모든 파일을 한 번에 로드합니다.
    """
    print("=" * 50)
    print("📁 예제 2: 디렉토리 로딩")
    print("=" * 50)
    
    documents = load_directory(SAMPLE_DIR, "*.txt")
    
    print(f"로드된 문서 개수: {len(documents)}")
    print()
    
    # 각 문서 정보 출력
    for idx, doc in enumerate(documents, 1):
        filename = Path(doc.metadata["source"]).name
        content_preview = doc.page_content[:100].replace("\n", " ")
        print(f"{idx}. {filename}")
        print(f"   내용 미리보기: {content_preview}...")
        print()


def example_3_custom_metadata() -> None:
    """
    예제 3: 커스텀 메타데이터 추가
    
    Document 객체에 직접 메타데이터를 추가할 수 있습니다.
    """
    print("=" * 50)
    print("🏷️ 예제 3: 커스텀 메타데이터")
    print("=" * 50)
    
    # 파일 로드
    doc = load_text_file(SAMPLE_DIR / "ai_intro.txt")
    
    # 메타데이터 추가
    doc.metadata["author"] = "학습자"
    doc.metadata["category"] = "AI"
    doc.metadata["language"] = "ko"
    doc.metadata["difficulty"] = "초급"
    doc.metadata["created_date"] = "2024-01-01"
    
    print("추가된 메타데이터:")
    for key, value in doc.metadata.items():
        print(f"  {key}: {value}")
    print()
    
    print("💡 활용 예시:")
    print("   - RAG에서 특정 카테고리 문서만 검색")
    print("   - 언어별로 필터링")
    print("   - 난이도에 따라 정렬")
    print()


def example_4_create_documents_manually() -> None:
    """
    예제 4: Document 객체 직접 생성
    
    파일이 아닌 코드에서 직접 Document를 만들 수 있습니다.
    API 응답, 데이터베이스 쿼리 결과 등을 Document로 변환할 때 유용합니다.
    """
    print("=" * 50)
    print("🔨 예제 4: Document 직접 생성")
    print("=" * 50)
    
    # 수동으로 Document 생성
    documents = [
        Document(
            page_content="LangChain은 LLM 애플리케이션 개발 프레임워크입니다.",
            metadata={
                "source": "manual",
                "topic": "LangChain",
                "type": "정의"
            }
        ),
        Document(
            page_content="Python은 읽기 쉽고 배우기 쉬운 프로그래밍 언어입니다.",
            metadata={
                "source": "manual",
                "topic": "Python",
                "type": "설명"
            }
        ),
        Document(
            page_content="RAG는 Retrieval-Augmented Generation의 약자입니다.",
            metadata={
                "source": "manual",
                "topic": "RAG",
                "type": "정의"
            }
        )
    ]
    
    print(f"생성된 문서 개수: {len(documents)}\n")
    
    for idx, doc in enumerate(documents, 1):
        print(f"{idx}. [{doc.metadata['topic']}] {doc.page_content}")
    
    print()
    print("💡 활용 사례:")
    print("   - 웹 크롤링 결과를 Document로 변환")
    print("   - 데이터베이스 데이터를 RAG에 사용")
    print("   - API 응답을 벡터 DB에 저장")
    print()


def example_5_practical_workflow() -> None:
    """
    예제 5: 실용적인 워크플로우
    
    실제 RAG 시스템에서 사용할 수 있는 문서 로딩 워크플로우입니다.
    """
    print("=" * 50)
    print("🔄 예제 5: 실용 워크플로우")
    print("=" * 50)
    
    # 1. 여러 파일 로드
    documents = load_directory(SAMPLE_DIR, "*.txt")
    
    # 2. 각 문서에 공통 메타데이터 추가
    for doc in documents:
        doc.metadata["loaded_at"] = "2024-12-09"
        doc.metadata["version"] = "1.0"
        
        # 파일명에서 카테고리 추론
        filename = Path(doc.metadata["source"]).stem
        if "ai" in filename:
            doc.metadata["category"] = "인공지능"
        elif "python" in filename:
            doc.metadata["category"] = "프로그래밍"
        elif "langchain" in filename:
            doc.metadata["category"] = "프레임워크"
        else:
            doc.metadata["category"] = "기타"
    
    # 3. 문서 요약 출력
    print("📚 로드된 문서 요약:\n")
    
    categories = {}
    for doc in documents:
        cat = doc.metadata["category"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(doc)
    
    for category, docs in categories.items():
        print(f"📂 {category}: {len(docs)}개 문서")
        for doc in docs:
            filename = Path(doc.metadata["source"]).name
            word_count = len(doc.page_content.split())
            print(f"   - {filename} ({word_count} 단어)")
    
    print()
    print("💡 다음 단계:")
    print("   1. Text Splitter로 문서 분할")
    print("   2. Embedding으로 벡터화")
    print("   3. Vector Store에 저장")
    print("   4. RAG 시스템 구축")
    print()


def main() -> None:
    """메인 함수: 모든 예제 실행"""
    print("\n🚀 LangChain Document Loader 학습 시작!\n")
    
    try:
        # 샘플 파일 생성
        setup_sample_files()
        
        # 예제 실행
        example_1_single_text_file()
        example_2_directory_loading()
        example_3_custom_metadata()
        example_4_create_documents_manually()
        example_5_practical_workflow()
        
        print("=" * 50)
        print("✅ 모든 예제 완료!")
        print("=" * 50)
        print("\n💡 주요 포인트:")
        print("   - TextLoader: 텍스트 파일 로드")
        print("   - DirectoryLoader: 여러 파일 일괄 로드")
        print("   - Document: page_content + metadata 구조")
        print("   - 메타데이터로 문서 분류/필터링 가능")
        print("\n🎉 Step 1 (기초) 학습 완료!")
        print("   다음: Step 2 (RAG 업그레이드)로 넘어가세요!")
        
    except Exception as e:
        print(f"❌ 에러 발생: {e}")
        raise


if __name__ == "__main__":
    main()
