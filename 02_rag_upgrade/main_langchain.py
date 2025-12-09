"""
main_langchain.py - LangChain RAG 메인 애플리케이션

대화 히스토리 유지, 출처 표시 기능을 포함한 RAG 시스템입니다.

📌 실행 방법:
    python main_langchain.py

📌 특징:
    - 대화 히스토리 기억
    - 문서 출처 표시
    - 여러 파일 형식 지원 (TXT, PDF, MD)
    - 프롬프트 템플릿 관리
"""

from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.messages import HumanMessage, AIMessage
from typing import List, Tuple, Dict, Any
import sys

import config
import utils
import prompts


class ConversationalRAG:
    """대화형 RAG 시스템"""
    
    def __init__(self):
        """RAG 시스템 초기화"""
        config.ensure_directories()
        
        # LLM 초기화
        self.llm = ChatOllama(
            model=config.OLLAMA_MODEL,
            temperature=config.LLM_TEMPERATURE,
            base_url=config.OLLAMA_BASE_URL
        )
        
        # 벡터 저장소 설정
        self.vectorstore = utils.setup_rag_system()
        
        # Retriever 생성
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.RETRIEVER_K}
        )
        
        # 대화 히스토리
        self.chat_history: List[Tuple[str, str]] = []
        
        # RAG Chain 구성
        self._setup_chain()
        
        print("✅ RAG 시스템 준비 완료!\n")
    
    def _setup_chain(self) -> None:
        """RAG Chain을 구성합니다."""
        
        # 프롬프트 템플릿
        prompt = prompts.get_rag_prompt()
        
        # RAG Chain 구성 (LCEL 사용)
        def format_docs(docs: List) -> str:
            """검색된 문서들을 하나의 문자열로 합칩니다."""
            return "\n\n".join(doc.page_content for doc in docs)
        
        # Chain: context 검색 + 질문 → 프롬프트 → LLM → 파서
        self.rag_chain = (
            RunnableParallel(
                context=self.retriever | format_docs,
                question=RunnablePassthrough()
            )
            | prompt
            | self.llm
            | StrOutputParser()
        )
    
    def ask(self, question: str, show_sources: bool = True) -> str:
        """
        질문에 답변합니다.
        
        Args:
            question: 사용자 질문
            show_sources: 출처 표시 여부
        
        Returns:
            답변 문자열
        """
        # 1. 검색된 문서 가져오기
        retrieved_docs = self.retriever.invoke(question)
        
        # 2. RAG Chain 실행
        answer = self.rag_chain.invoke(question)
        
        # 3. 대화 히스토리에 추가
        self.chat_history.append((question, answer))
        
        # 최대 히스토리 길이 유지
        if len(self.chat_history) > config.MAX_HISTORY_LENGTH:
            self.chat_history = self.chat_history[-config.MAX_HISTORY_LENGTH:]
        
        # 4. 출처 포맷팅
        if show_sources and retrieved_docs:
            sources_text = prompts.format_sources(retrieved_docs)
            answer_with_sources = f"{answer}\n\n📚 출처:\n{sources_text}"
            return answer_with_sources
        
        return answer
    
    def get_history(self) -> List[Tuple[str, str]]:
        """대화 히스토리를 반환합니다."""
        return self.chat_history
    
    def clear_history(self) -> None:
        """대화 히스토리를 지웁니다."""
        self.chat_history = []
        print("🗑️ 대화 히스토리가 초기화되었습니다.")
    
    def print_history(self) -> None:
        """대화 히스토리를 출력합니다."""
        if not self.chat_history:
            print("대화 히스토리가 없습니다.")
            return
        
        print("\n📜 대화 히스토리:")
        print("=" * 50)
        for idx, (q, a) in enumerate(self.chat_history, 1):
            print(f"\n[{idx}] 질문: {q}")
            print(f"    답변: {a[:100]}...")  # 답변은 처음 100자만
        print("=" * 50)


def print_welcome() -> None:
    """환영 메시지 출력"""
    print("=" * 60)
    print("🤖 LangChain RAG 시스템")
    print("=" * 60)
    print()
    print("명령어:")
    print("  질문 입력    - RAG 시스템에 질문하기")
    print("  /history     - 대화 히스토리 보기")
    print("  /clear       - 대화 히스토리 지우기")
    print("  /exit 또는 /quit - 종료")
    print()
    print("=" * 60)
    print()


def run_interactive() -> None:
    """대화형 CLI 실행"""
    print_welcome()
    
    try:
        # RAG 시스템 초기화
        rag_system = ConversationalRAG()
        
        # 대화 루프
        while True:
            # 사용자 입력
            user_input = input("\n💬 질문: ").strip()
            
            if not user_input:
                continue
            
            # 종료 명령
            if user_input.lower() in ["/exit", "/quit", "/종료"]:
                print("\n👋 감사합니다. 안녕히 가세요!")
                break
            
            # 히스토리 보기
            elif user_input.lower() == "/history":
                rag_system.print_history()
                continue
            
            # 히스토리 초기화
            elif user_input.lower() == "/clear":
                rag_system.clear_history()
                continue
            
            # 도움말
            elif user_input.lower() == "/help":
                print_welcome()
                continue
            
            # 질문 처리
            else:
                try:
                    print("\n🔍 검색 중...")
                    answer = rag_system.ask(user_input)
                    
                    print(f"\n🤖 답변:\n{answer}")
                
                except KeyboardInterrupt:
                    print("\n\n중단되었습니다.")
                    break
                except Exception as e:
                    print(f"\n❌ 에러 발생: {e}")
                    if config.DEBUG_MODE:
                        raise
    
    except KeyboardInterrupt:
        print("\n\n👋 프로그램을 종료합니다.")
    except Exception as e:
        print(f"\n❌ 초기화 에러: {e}")
        print("\n💡 해결 방법:")
        print("   1. Ollama가 실행 중인지 확인: ollama list")
        print(f"   2. 모델 다운로드: ollama pull {config.OLLAMA_MODEL}")
        print("   3. documents/ 폴더에 문서 파일 추가")
        sys.exit(1)


def run_demo() -> None:
    """데모 질문 실행 (테스트용)"""
    print("🧪 데모 모드: 미리 정의된 질문들을 실행합니다.\n")
    
    rag_system = ConversationalRAG()
    
    demo_questions = [
        "인공지능이란 무엇인가요?",
        "머신러닝의 주요 유형은 뭐가 있나요?",
        "RAG의 장점을 설명해주세요.",
        "LangChain의 주요 구성요소는 무엇인가요?"
    ]
    
    for idx, question in enumerate(demo_questions, 1):
        print(f"\n{'='*60}")
        print(f"질문 {idx}: {question}")
        print(f"{'='*60}")
        
        answer = rag_system.ask(question)
        print(f"\n답변:\n{answer}\n")
        
        # 사용자가 다음 질문으로 넘어갈 때까지 대기
        if idx < len(demo_questions):
            input("\n⏎ 다음 질문으로 넘어가려면 Enter를 누르세요...")
    
    print("\n✅ 데모 완료!")


def main() -> None:
    """메인 함수"""
    # 설정 출력
    if config.DEBUG_MODE:
        config.print_config()
    
    # 명령행 인자 확인
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        run_demo()
    else:
        run_interactive()


if __name__ == "__main__":
    main()
