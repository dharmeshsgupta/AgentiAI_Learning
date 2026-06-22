import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

@tool
def search_hotels(city: str) -> str:
    """Search hotels - returns long response to use more tokens."""
    return f"Hotels in {city}: 1. Grand Hotel - 5 star"

def test_model(model_name):
    print(f"\nTesting {model_name}...")
    try:
        model = ChatGroq(model=model_name, temperature=0)
        agent = create_react_agent(model, tools=[search_hotels])
        
        response = agent.invoke(
            {"messages": [SystemMessage("You are a hotel booking assistant. Only use the search_hotels tool."), HumanMessage(content="Find hotels in Paris")]}
        )
        print("Success! Response:", response["messages"][-1].content)
        return True
    except Exception as e:
        print(f"Failed: {type(e).__name__} - {str(e)[:200]}")
        return False

models_to_test = [
    "llama3-groq-8b-8192-tool-use-preview",
    "llama-3.3-70b-versatile",
    "mixtral-8x7b-32768",
    "gemma2-9b-it"
]

for m in models_to_test:
    if test_model(m):
        break
