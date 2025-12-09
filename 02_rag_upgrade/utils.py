"""
utils.py - RAG 시스템 유틸리티 함수들

문서 로딩, 벡터 저장소 생성, 검색 등의 유틸리티 함수를 제공합니다.
"""

from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from pathlib import Path
from typing import List, Optional
import config


def load_text_file(filepath: Path, encoding: str = "utf-8") -> Document:
    """텍스트 파일을 Document로 로드"""
    with open(filepath, "r", encoding=encoding) as f:
        content = f.read()
    return Document(page_content=content, metadata={"source": str(filepath)})


def load_documents(directory: Optional[Path] = None) -> List[Document]:
    """
    지정된 디렉토리에서 문서들을 로드합니다.
    
    Args:
        directory: 문서 디렉토리 경로 (None이면 config.DOCUMENTS_DIR 사용)
    
    Returns:
        로드된 Document 객체 리스트
    """
    if directory is None:
        directory = config.DOCUMENTS_DIR
    
    if not directory.exists():
        print(f"⚠️ 문서 디렉토리가 없습니다: {directory}")
        print("   샘플 문서를 생성합니다...")
        create_sample_documents(directory)
    
    documents = []
    
    # TXT 파일 로드
    for filepath in directory.glob("**/*.txt"):
        try:
            doc = load_text_file(filepath)
            documents.append(doc)
        except Exception as e:
            if config.DEBUG_MODE:
                print(f"⚠️ 파일 로드 실패: {filepath} - {e}")
    
    # MD 파일 로드
    for filepath in directory.glob("**/*.md"):
        try:
            doc = load_text_file(filepath)
            documents.append(doc)
        except Exception as e:
            if config.DEBUG_MODE:
                print(f"⚠️ 파일 로드 실패: {filepath} - {e}")
    
    print(f"✅ 총 {len(documents)}개 문서 로드 완료")
    return documents


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[str]:
    """
    텍스트를 작은 청크로 분할합니다 (간단한 구현).
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - chunk_overlap  # 오버랩
    return chunks


def split_documents(documents: List[Document]) -> List[Document]:
    """
    문서들을 작은 청크로 분할합니다.
    
    Args:
        documents: 분할할 Document 리스트
    
    Returns:
        분할된 Document 리스트
    """
    splits = []
    for doc in documents:
        chunks = split_text(
            doc.page_content, 
            chunk_size=config.CHUNK_SIZE, 
            chunk_overlap=config.CHUNK_OVERLAP
        )
        for chunk in chunks:
            if chunk.strip():  # 빈 청크 제외
                splits.append(Document(
                    page_content=chunk,
                    metadata=doc.metadata.copy()
                ))
    
    print(f"✅ {len(documents)}개 문서 → {len(splits)}개 청크로 분할")
    return splits


def create_vector_store(
    documents: List[Document],
    collection_name: Optional[str] = None,
    persist_directory: Optional[str] = None
) -> Chroma:
    """
    문서들로부터 벡터 저장소를 생성합니다.
    """
    collection_name = collection_name or config.CHROMA_COLLECTION_NAME
    persist_directory = persist_directory or config.CHROMA_PERSIST_DIR
    
    embeddings = OllamaEmbeddings(
        model=config.EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL
    )
    
    print(f"🔄 벡터 저장소 생성 중... ({len(documents)}개 청크)")
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_directory
    )
    
    print(f"✅ 벡터 저장소 생성 완료: {persist_directory}")
    return vectorstore


def load_vector_store(
    collection_name: Optional[str] = None,
    persist_directory: Optional[str] = None
) -> Optional[Chroma]:
    """
    기존 벡터 저장소를 로드합니다.
    """
    collection_name = collection_name or config.CHROMA_COLLECTION_NAME
    persist_directory = persist_directory or config.CHROMA_PERSIST_DIR
    
    if not Path(persist_directory).exists():
        return None
    
    try:
        embeddings = OllamaEmbeddings(
            model=config.EMBEDDING_MODEL,
            base_url=config.OLLAMA_BASE_URL
        )
        
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embeddings,
            persist_directory=persist_directory
        )
        
        print(f"✅ 기존 벡터 저장소 로드: {persist_directory}")
        return vectorstore
    
    except Exception as e:
        if config.DEBUG_MODE:
            print(f"⚠️ 벡터 저장소 로드 실패: {e}")
        return None


def setup_rag_system() -> Chroma:
    """
    RAG 시스템을 초기화합니다.
    """
    print("🚀 RAG 시스템 초기화 중...\n")
    
    vectorstore = load_vector_store()
    
    if vectorstore is not None:
        print("기존 벡터 저장소를 사용합니다.")
        print("💡 새로운 문서를 추가하려면 chroma_db 폴더를 삭제하세요.\n")
        return vectorstore
    
    print("새로운 벡터 저장소를 생성합니다...\n")
    
    documents = load_documents()
    
    if not documents:
        raise ValueError("로드할 문서가 없습니다!")
    
    splits = split_documents(documents)
    vectorstore = create_vector_store(splits)
    
    return vectorstore


def create_sample_documents(directory: Path) -> None:
    """샘플 문서들을 생성합니다."""
    directory.mkdir(parents=True, exist_ok=True)
    
    samples = {
        "ai_intro.txt": """인공지능(AI) 소개

인공지능(Artificial Intelligence, AI)은 인간의 학습능력, 추론능력, 지각능력을 
인공적으로 구현한 컴퓨터 시스템입니다.

주요 분야:
1. 머신러닝 (Machine Learning): 데이터로부터 학습하는 알고리즘
2. 딥러닝 (Deep Learning): 인공신경망을 사용한 학습
3. 자연어 처리 (NLP): 인간의 언어를 이해하고 생성
4. 컴퓨터 비전 (Computer Vision): 이미지와 비디오 분석

AI는 의료, 금융, 교육, 제조 등 다양한 산업에서 활용되고 있습니다.""",

        "ml_basics.txt": """머신러닝 기초

머신러닝(Machine Learning)은 명시적으로 프로그래밍하지 않고도 
컴퓨터가 데이터로부터 학습할 수 있게 하는 인공지능의 한 분야입니다.

머신러닝의 주요 유형:

1. 지도 학습 (Supervised Learning)
   - 레이블이 있는 데이터로 학습
   - 예: 분류, 회귀

2. 비지도 학습 (Unsupervised Learning)
   - 레이블이 없는 데이터에서 패턴 발견
   - 예: 군집화, 차원 축소

3. 강화 학습 (Reinforcement Learning)
   - 시행착오를 통해 최적의 행동 학습
   - 예: 게임, 로봇 제어""",

        "rag_concept.txt": """RAG (Retrieval-Augmented Generation) 개념

RAG는 대규모 언어 모델(LLM)의 성능을 향상시키는 기술입니다.

RAG의 작동 원리:
1. 검색 (Retrieval): 사용자 질문과 관련된 문서를 검색
2. 증강 (Augmentation): 검색된 문서를 프롬프트에 추가
3. 생성 (Generation): LLM이 문서를 참고하여 답변 생성

RAG의 장점:
- 최신 정보 제공 가능
- 환각(hallucination) 감소
- 출처 제공 가능
- 도메인 지식 활용 가능""",

        "langchain_overview.txt": """LangChain 프레임워크

LangChain은 LLM 애플리케이션 개발을 위한 프레임워크입니다.

주요 구성요소:
1. Models - 다양한 LLM 통합 (OpenAI, Ollama 등)
2. Prompts - 프롬프트 템플릿 관리
3. Chains - 컴포넌트 연결
4. Memory - 대화 기록 저장
5. Agents - 도구 사용 및 자율 작업

활용 사례:
- 챗봇 개발
- 문서 질의응답 (RAG)
- 코드 생성
- 자동화 작업"""
    }
    
    for filename, content in samples.items():
        filepath = directory / filename
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
    
    print(f"✅ {len(samples)}개 샘플 문서 생성 완료: {directory}")


if __name__ == "__main__":
    config.ensure_directories()
    print("🧪 RAG 시스템 초기화 테스트\n")
    vectorstore = setup_rag_system()
    
    print("\n🔍 검색 테스트:")
    results = vectorstore.similarity_search("RAG가 뭐야?", k=2)
    for idx, doc in enumerate(results, 1):
        print(f"\n{idx}. {Path(doc.metadata['source']).name}")
        print(f"   {doc.page_content[:150]}...")
