# -*- coding: utf-8 -*-
"""
conversation_memory.py - Memory examples for chatbots
Run: python conversation_memory.py
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

MODEL_NAME = "gemma3:4b"
OLLAMA_BASE_URL = "http://localhost:11434"


def get_llm():
    return ChatOllama(model=MODEL_NAME, temperature=0.7, base_url=OLLAMA_BASE_URL)


def example_buffer_memory():
    print("=" * 50)
    print("Example 1: Buffer Memory (All messages)")
    print("=" * 50)
    
    llm = get_llm()
    history = []
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Respond in Korean."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])
    
    chain = prompt | llm
    
    # Chat 1
    user_input = "Hello! My name is Cheolsu."
    print(f"\nUser: {user_input}")
    response = chain.invoke({"history": history, "input": user_input})
    print(f"AI: {response.content}")
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response.content))
    
    # Chat 2
    user_input = "What is my name?"
    print(f"\nUser: {user_input}")
    response = chain.invoke({"history": history, "input": user_input})
    print(f"AI: {response.content}")
    
    print(f"\n[Total: {len(history)} messages in history]")


def example_window_memory():
    print("\n" + "=" * 50)
    print("Example 2: Window Memory (Last N messages)")
    print("=" * 50)
    
    llm = get_llm()
    WINDOW_SIZE = 4
    history = []
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Respond in Korean."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}")
    ])
    
    chain = prompt | llm
    
    inputs = ["My name is Kim.", "I am 25.", "I am a developer.", "What is my name?"]
    
    for user_input in inputs:
        print(f"\nUser: {user_input}")
        response = chain.invoke({"history": history, "input": user_input})
        print(f"AI: {response.content}")
        
        history.append(HumanMessage(content=user_input))
        history.append(AIMessage(content=response.content))
        
        if len(history) > WINDOW_SIZE:
            history = history[-WINDOW_SIZE:]
        
        print(f"  [Window: {len(history)} messages]")


def main():
    print("\nLangChain Memory Examples\n")
    
    try:
        example_buffer_memory()
        example_window_memory()
        
        print("\n" + "=" * 50)
        print("Done!")
        print("=" * 50)
        print("\nKey Points:")
        print("  - Buffer: keeps ALL messages")
        print("  - Window: keeps last N messages only")
        
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure Ollama is running!")


if __name__ == "__main__":
    main()
