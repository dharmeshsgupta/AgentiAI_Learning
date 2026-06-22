from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq

from dotenv import load_dotenv
load_dotenv()

import asyncio 
import os

async def main():
    os.environ['GROQ_API_KEY']=os.getenv("GROQ_API_KEY")
    
    client=MultiServerMCPClient(
        {
            'math':{
                "command": "python",
                "args": ["mathserver.py"],
                "transport": "stdio"       # launched as a subprocess automatically
            },

            'weather':{
                "command": "python",
                "args": ["weather.py"],
                "transport": "stdio"
            }
        }
    )
        
    tools=await client.get_tools()
    model=ChatGroq(model="llama-3.1-8b-instant")
    agent=create_react_agent(
        model,tools
    )

    math_response=await agent.ainvoke(
        {"messages":[{"role":"user","content":"what is (4*5) add with 3"}]}
    )
    print("math response:",math_response["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())