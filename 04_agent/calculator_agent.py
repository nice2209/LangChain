# -*- coding: utf-8 -*-
"""
calculator_agent.py - Agent simulation with calculator tools
Run: python calculator_agent.py

Note: gemma3:4b doesn't support native tools, so we use prompt-based approach.
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import re

MODEL_NAME = "gemma3:4b"
OLLAMA_BASE_URL = "http://localhost:11434"


def get_llm():
    return ChatOllama(model=MODEL_NAME, temperature=0, base_url=OLLAMA_BASE_URL)


# Calculator functions
def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return "Cannot divide by zero"
    return a / b


def parse_and_calculate(question):
    """Extract numbers and operation from question."""
    numbers = re.findall(r'\d+', question)
    
    if len(numbers) >= 2:
        a, b = float(numbers[0]), float(numbers[1])
        
        if '+' in question or 'plus' in question.lower() or 'add' in question.lower():
            return f"{a} + {b} = {add(a, b)}"
        elif '-' in question or 'minus' in question.lower() or 'subtract' in question.lower():
            return f"{a} - {b} = {subtract(a, b)}"
        elif '*' in question or 'times' in question.lower() or 'multiply' in question.lower():
            return f"{a} * {b} = {multiply(a, b)}"
        elif '/' in question or 'divide' in question.lower():
            return f"{a} / {b} = {divide(a, b)}"
    
    return None


def agent_demo():
    print("=" * 50)
    print("Calculator Agent Demo")
    print("=" * 50)
    
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant. When asked math questions,
first calculate the answer, then explain briefly. Respond in Korean."""),
        ("human", "{question}")
    ])
    
    chain = prompt | llm | StrOutputParser()
    
    questions = [
        "What is 25 + 17?",
        "What is 100 - 37?",
        "What is 12 * 8?",
        "What is 144 / 12?"
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        
        # First, calculate locally (simulating tool use)
        calc_result = parse_and_calculate(question)
        if calc_result:
            print(f"  [Calculator Tool]: {calc_result}")
        
        # Then get LLM response
        response = chain.invoke({"question": question})
        print(f"  LLM: {response[:150]}...")


def direct_calculation():
    print("=" * 50)
    print("Direct Calculation Demo")
    print("=" * 50)
    
    print(f"\nadd(5, 3) = {add(5, 3)}")
    print(f"subtract(10, 4) = {subtract(10, 4)}")
    print(f"multiply(6, 7) = {multiply(6, 7)}")
    print(f"divide(20, 4) = {divide(20, 4)}")


def main():
    print("\nLangChain Agent - Calculator\n")
    
    try:
        direct_calculation()
        agent_demo()
        
        print("\n" + "=" * 50)
        print("Done!")
        print("=" * 50)
        
        print("\nKey Concepts:")
        print("  1. Tools are functions that do specific tasks")
        print("  2. Agent decides when to use which tool")
        print("  3. For full tool support, use models like GPT-4 or llama3.1")
        print("\nNote: gemma3:4b doesn't support native tools.")
        print("Using prompt-based approach for demonstration.")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
