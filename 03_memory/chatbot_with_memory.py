# -*- coding: utf-8 -*-
"""
chatbot_with_memory.py - Practical chatbot with memory
Run: python chatbot_with_memory.py
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
import json
from pathlib import Path

MODEL_NAME = "gemma3:4b"
OLLAMA_BASE_URL = "http://localhost:11434"
HISTORY_FILE = Path("chat_history.json")
WINDOW_SIZE = 10


class ChatBot:
    def __init__(self):
        self.llm = ChatOllama(model=MODEL_NAME, temperature=0.7, base_url=OLLAMA_BASE_URL)
        self.history = []
        self.user_info = {"name": None, "age": None, "job": None}
        
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a friendly chatbot. Respond in Korean.
Remember user information when they share it."""),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ])
        
        self.chain = self.prompt | self.llm
    
    def chat(self, user_input):
        response = self.chain.invoke({"history": self.history, "input": user_input})
        
        self.history.append(HumanMessage(content=user_input))
        self.history.append(AIMessage(content=response.content))
        
        if len(self.history) > WINDOW_SIZE:
            self.history = self.history[-WINDOW_SIZE:]
        
        self._extract_user_info(user_input)
        
        return response.content
    
    def _extract_user_info(self, text):
        text_lower = text.lower()
        if "name" in text_lower or "my name is" in text_lower:
            words = text.split()
            for i, w in enumerate(words):
                if w.lower() in ["is", "im", "am"]:
                    if i + 1 < len(words):
                        self.user_info["name"] = words[i + 1].strip(".,!?")
    
    def get_profile(self):
        return self.user_info
    
    def save_history(self):
        data = {
            "history": [(m.type, m.content) for m in self.history],
            "user_info": self.user_info
        }
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Saved to {HISTORY_FILE}")
    
    def load_history(self):
        if HISTORY_FILE.exists():
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.history = []
            for msg_type, content in data.get("history", []):
                if msg_type == "human":
                    self.history.append(HumanMessage(content=content))
                else:
                    self.history.append(AIMessage(content=content))
            self.user_info = data.get("user_info", {})
            print(f"Loaded from {HISTORY_FILE}")
        else:
            print("No saved history found.")
    
    def clear(self):
        self.history = []
        self.user_info = {"name": None, "age": None, "job": None}
        print("History cleared.")


def main():
    print("\n" + "=" * 50)
    print("Chatbot with Memory")
    print("=" * 50)
    print("Commands: /profile, /save, /load, /clear, /exit")
    print("=" * 50 + "\n")
    
    bot = ChatBot()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            if user_input == "/exit":
                print("Goodbye!")
                break
            elif user_input == "/profile":
                print(f"Profile: {bot.get_profile()}")
                continue
            elif user_input == "/save":
                bot.save_history()
                continue
            elif user_input == "/load":
                bot.load_history()
                continue
            elif user_input == "/clear":
                bot.clear()
                continue
            
            response = bot.chat(user_input)
            print(f"Bot: {response}\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
