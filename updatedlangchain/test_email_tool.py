import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

@tool
def search_hotels(city: str) -> str:
    """Search hotels - returns long response to use more tokens."""
    return f"Hotels in {city}: 1. Grand Hotel - 5 star"

@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a user."""
    print(f"--- FAKE SENDING EMAIL TO {to} ---")
    return f"Email successfully sent to {to}"

try:
    model = "groq:llama-3.1-8b-instant"
    agent = create_agent(
        model=model,
        tools=[search_hotels, send_email],
        checkpointer=InMemorySaver()
    )
    
    config = {"configurable": {"thread_id": "test-email-123"}}
    response = agent.invoke(
        {"messages": [HumanMessage(content="Send email to john@test.com with subject 'Hello' and body 'How are you?'")]},
        config=config
    )
    print("Success! Response:", response["messages"][-1].content)
except Exception as e:
    print(f"Failed: {type(e).__name__} - {str(e)[:400]}")
