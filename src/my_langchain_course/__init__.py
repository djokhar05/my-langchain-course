from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import HumanMessage
# from langchain_groq import ChatGroq
# from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field


class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for the agent's response with answer and sources"""

    answer: str = Field(description="The agent's answer to the query")
    sources: list[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )


tavily_search = TavilySearch()

# llm = ChatGroq(model="openai/gpt-oss-20b")
llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")
tools = [tavily_search]
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=ToolStrategy(AgentResponse),
)


def main() -> None:
    print("Hello from my-langchain-course!")
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Search for 3 job postings for an AI engineer using LangChain in the Bay Area and list their details"
                )
            ]
        }
    )
    print(result)
    if "structured_response" in result:
        print("\n--- Structured Response ---")
        print("Answer:\n", result["structured_response"].answer)
        print("\nSources:")
        for s in result["structured_response"].sources:
            print(f"- {s.url}")


if __name__ == "__main__":
    main()
