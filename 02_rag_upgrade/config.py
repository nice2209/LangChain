"""
config.py - RAG 시스템 설정

모든 설정 값들을 한 곳에서 관리합니다.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()


# ===== Ollama LLM 설정 =====
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")  # 임베딩 전용 모델
LLM_TEMPERATURE = 0.7


# ===== ChromaDB 설정 =====
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION_NAME = "langchain_rag"


# ===== 문서 설정 =====
DOCUMENTS_DIR = Path(__file__).parent / "documents"
SUPPORTED_EXTENSIONS = [".txt", ".pdf", ".md"]


# ===== Text Splitter 설정 =====
CHUNK_SIZE = 500          # 청크 크기 (토큰 수 아닌 문자 수)
CHUNK_OVERLAP = 50        # 청크 간 겹침


# ===== Retriever 설정 =====
RETRIEVER_K = 3           # 검색할 문서 개수
RETRIEVER_SCORE_THRESHOLD = 0.5  # 유사도 임계값


# ===== 대화 히스토리 설정 =====
MAX_HISTORY_LENGTH = 10   # 최대 대화 기록 수


# ===== 디버그 설정 =====
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"


def ensure_directories() -> None:
    """필요한 디렉토리들을 생성합니다."""
    Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)


def print_config() -> None:
    """현재 설정을 출력합니다."""
    print("🔧 RAG 시스템 설정")
    print("=" * 50)
    print(f"LLM 모델: {OLLAMA_MODEL}")
    print(f"Ollama URL: {OLLAMA_BASE_URL}")
    print(f"ChromaDB 경로: {CHROMA_PERSIST_DIR}")
    print(f"문서 디렉토리: {DOCUMENTS_DIR}")
    print(f"청크 크기: {CHUNK_SIZE} (겹침: {CHUNK_OVERLAP})")
    print(f"검색 문서 수: {RETRIEVER_K}")
    print("=" * 50)
    print()


if __name__ == "__main__":
    ensure_directories()
    print_config()
