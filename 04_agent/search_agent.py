# -*- coding: utf-8 -*-
"""
search_agent.py - Agent with search tools
Run: python search_agent.py
"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate

MODEL_NAME = "gemma3:4b"
OLLAMA_BASE_URL = "http://localhost:11434"


def get_llm():
    return ChatOllama(model=MODEL_NAME, temperature=0.2, base_url=OLLAMA_BASE_URL)


# Define search tools
@tool
def search_knowledge(query: str) -> str:
    """Search for information in knowledge base. Use for general questions."""
    # Simulated knowledge base
    knowledge = {
        "python": "Python is a programming language created by Guido van Rossum in 1991.",
        "langchain": "LangChain is a framework for building LLM applications.",
        "rag": "RAG (Retrieval-Augmented Generation) combines search with LLM generation.",
        "agent": "An Agent is an LLM that can use tools to accomplish tasks."
    }
    
    query_lower = query.lower()
    for key, value in knowledge.items():
        if key in query_lower:
            return value
    
    return f"No information found for: {query}"


@tool
def get_current_time() -> str:
    """Get the current date and time."""
    from datetime import datetime
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")


@tool
def calculate(expression: str) -> str:
    """Calculate a simple math expression. Example: '2 + 2', '10 * 5'"""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except:
        return "Cannot calculate this expression"


def demo_search_agent():
    print("=" * 50)
    print("Search Agent Demo")
    print("=" * 50)
    
    llm = get_llm()
    tools = [search_knowledge, get_current_time, calculate]
    llm_with_tools = llm.bind_tools(tools)
    
    questions = [
        "What is Python?",
        "What is LangChain?",
        "What time is it?",
        "Calculate 15 * 8"
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        
        response = llm_with_tools.invoke(question)
        
        if response.tool_calls:
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                
                print(f"  Using tool: {tool_name}")
                
                if tool_name == "search_knowledge":
                    result = search_knowledge.invoke(tool_args)
                elif tool_name == "get_current_time":
                    result = get_current_time.invoke({})
                elif tool_name == "calculate":
                    result = calculate.invoke(tool_args)
                else:
                    result = "Unknown tool"
                
                print(f"  Result: {result}")
        else:
            print(f"  Direct answer: {response.content[:100]}...")


def main():
    print("\nLangChain Agent - Search Tools\n")
    
    try:
        demo_search_agent()
        
        print("\n" + "=" * 50)
        print("Done!")
        print("=" * 50)
        
        print("\nTools in this demo:")
        print("  - search_knowledge: Find information")
        print("  - get_current_time: Get current time")
        print("  - calculate: Do math")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
