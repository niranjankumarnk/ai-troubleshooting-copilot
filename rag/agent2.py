# agent.py
import os
import openai
from dotenv import load_dotenv

from openai import OpenAI


load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

class Agent:
    def __init__(self, model_name: str, system_prompt: str = None):
        self.model_name = model_name
        self.messages = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

    def ask(self, user_text: str) -> str:
        # append user
        self.messages.append({"role": "user", "content": user_text})
        # call OpenAI Chat
        client = OpenAI(api_key=openai_api_key)
        resp = client.chat.completions.create(
            model=self.model_name,
            messages=self.messages
        )
        answer = resp.choices[0].message.content
        # append assistant
        self.messages.append({"role": "assistant", "content": answer})
        return answer

    def reset(self):
        """Clears conversation history (except system prompt)."""
        system = [m for m in self.messages if m["role"] == "system"]
        self.messages = system.copy()
