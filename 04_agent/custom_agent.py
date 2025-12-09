# -*- coding: utf-8 -*-
"""
custom_agent.py - Practical custom tools agent
Run: python custom_agent.py
"""

from langchain_ollama import ChatOllama
from langchain_core.tools import tool

MODEL_NAME = "gemma3:4b"
OLLAMA_BASE_URL = "http://localhost:11434"


def get_llm():
    return ChatOllama(model=MODEL_NAME, temperature=0.3, base_url=OLLAMA_BASE_URL)


# Practical tools
@tool
def get_weather(city: str) -> str:
    """Get weather for a city. Example cities: Seoul, Busan, Jeju"""
    weather_data = {
        "seoul": "Seoul: Sunny, 15C, Humidity 60%",
        "busan": "Busan: Cloudy, 18C, Humidity 70%",
        "jeju": "Jeju: Rainy, 20C, Humidity 80%"
    }
    return weather_data.get(city.lower(), f"No weather data for {city}")


@tool
def translate_text(text: str) -> str:
    """Translate Korean to English or English to Korean."""
    translations = {
        "hello": "annyeonghaseyo",
        "thank you": "gamsahamnida",
        "annyeonghaseyo": "hello",
        "gamsahamnida": "thank you"
    }
    return translations.get(text.lower(), f"Translation: {text} (simulated)")


@tool
def search_product(query: str) -> str:
    """Search for products. Keywords: laptop, headphone, phone"""
    products = {
        "laptop": "MacBook Pro: $2500, LG Gram: $1800",
        "headphone": "AirPods Pro: $250, Sony WH-1000: $350",
        "phone": "iPhone 15: $999, Galaxy S24: $899"
    }
    
    for key, value in products.items():
        if key in query.lower():
            return value
    return "No products found"


@tool
def create_reminder(task: str, time: str) -> str:
    """Create a reminder. task: what to do, time: when"""
    return f"Reminder set: '{task}' at {time}"


def execute_tool(tool_name, tool_args):
    tools_map = {
        "get_weather": get_weather,
        "translate_text": translate_text,
        "search_product": search_product,
        "create_reminder": create_reminder
    }
    if tool_name in tools_map:
        return tools_map[tool_name].invoke(tool_args)
    return f"Unknown tool: {tool_name}"


def demo_custom_agent():
    print("=" * 50)
    print("Custom Agent Demo")
    print("=" * 50)
    
    llm = get_llm()
    tools = [get_weather, translate_text, search_product, create_reminder]
    llm_with_tools = llm.bind_tools(tools)
    
    questions = [
        "What's the weather in Seoul?",
        "Search for laptops",
        "Translate 'hello' to Korean",
        "Set a reminder for meeting at 3pm"
    ]
    
    for question in questions:
        print(f"\nQuestion: {question}")
        
        response = llm_with_tools.invoke(question)
        
        if response.tool_calls:
            for tool_call in response.tool_calls:
                print(f"  Tool: {tool_call['name']}")
                result = execute_tool(tool_call['name'], tool_call['args'])
                print(f"  Result: {result}")
        else:
            print(f"  Answer: {response.content[:100]}...")


def main():
    print("\nLangChain Agent - Custom Tools\n")
    
    try:
        demo_custom_agent()
        
        print("\n" + "=" * 50)
        print("All demos completed!")
        print("=" * 50)
        
        print("\nPractical Tool Ideas:")
        print("  - Weather API (OpenWeatherMap)")
        print("  - Translation API (Google Translate)")
        print("  - Database queries (SQL)")
        print("  - Email sending (SendGrid)")
        print("  - Web scraping (BeautifulSoup)")
        
        print("\nCongratulations! You've completed the Agent tutorial!")
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
