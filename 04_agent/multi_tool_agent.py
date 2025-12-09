# -*- coding: utf-8 -*-
"""
multi_tool_agent.py - Agent with multiple tools for complex tasks
Run: python multi_tool_agent.py
"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool

MODEL_NAME = "gemma3:4b"
OLLAMA_BASE_URL = "http://localhost:11434"


def get_llm():
    return ChatOllama(model=MODEL_NAME, temperature=0.1, base_url=OLLAMA_BASE_URL)


# Tools
@tool
def get_person_info(name: str) -> str:
    """Get information about a famous person."""
    database = {
        "einstein": "Albert Einstein (1879-1955): Physicist, Theory of Relativity",
        "jobs": "Steve Jobs (1955-2011): Apple co-founder, iPhone creator",
        "curie": "Marie Curie (1867-1934): Physicist, discovered radioactivity"
    }
    
    name_lower = name.lower()
    for key, value in database.items():
        if key in name_lower:
            return value
    return f"No info for: {name}"


@tool
def calculate_age(birth_year: int, death_year: int) -> str:
    """Calculate age from birth and death year."""
    age = death_year - birth_year
    return f"Lived for {age} years"


@tool
def add_numbers(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@tool
def multiply_numbers(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


def execute_tool(tool_name, tool_args):
    """Execute a tool by name."""
    tools_map = {
        "get_person_info": get_person_info,
        "calculate_age": calculate_age,
        "add_numbers": add_numbers,
        "multiply_numbers": multiply_numbers
    }
    
    if tool_name in tools_map:
        return tools_map[tool_name].invoke(tool_args)
    return f"Unknown tool: {tool_name}"


def demo_multi_tool():
    print("=" * 50)
    print("Multi-Tool Agent Demo")
    print("=" * 50)
    
    llm = get_llm()
    tools = [get_person_info, calculate_age, add_numbers, multiply_numbers]
    llm_with_tools = llm.bind_tools(tools)
    
    questions = [
        "Who was Einstein?",
        "How old was Steve Jobs when he died?",
        "What is 25 + 17?",
        "What is 12 * 8?"
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        
        response = llm_with_tools.invoke(question)
        
        if response.tool_calls:
            for tool_call in response.tool_calls:
                print(f"  Tool: {tool_call['name']}")
                print(f"  Args: {tool_call['args']}")
                result = execute_tool(tool_call['name'], tool_call['args'])
                print(f"  Result: {result}")
        else:
            print(f"  Answer: {response.content[:150]}...")


def main():
    print("\nLangChain Agent - Multi Tool\n")
    
    try:
        demo_multi_tool()
        
        print("\n" + "=" * 50)
        print("Done!")
        print("=" * 50)
        
        print("\nKey Concept:")
        print("  Agent selects the right tool based on the question!")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
