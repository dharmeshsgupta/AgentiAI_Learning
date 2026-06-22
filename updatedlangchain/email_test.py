import os
from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware

@tool
def search_hotels(city: str) -> str:
    """Search hotels - returns long response to use more tokens."""
    return f"Hotels in {city}: 1. Grand Hotel - 5 star"

@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email to a user."""
    print(f"--- FAKE SENDING EMAIL TO {to} ---")
    return f"Email successfully sent to {to}"

def main():
    agent = create_agent(
        model="groq:llama-3.1-8b-instant",
        tools=[search_hotels, send_email], 
        checkpointer=InMemorySaver(),
        middleware=[
            SummarizationMiddleware(
                model="openai:gpt-4o-mini",
                trigger=("tokens",550),
                keep=("tokens",200),
            ),
        ]
    )

    config = {"configurable": {"thread_id": "test-email-thread-999"}} 

    result = agent.invoke(
        {"messages": [HumanMessage(content="Send email to john@test.com with subject 'Hello' and body 'How are you?'")]},
        config=config
    )
    print("AI Response:", result["messages"][-1].content)

if __name__ == "__main__":
    main()
