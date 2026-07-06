from dotenv import load_dotenv
from pydantic import BaseModel

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from langchain.agents import AgentExecutor, create_tool_calling_agent

from tools import search_tool

load_dotenv()


class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: str
    tools_used: list[str]


llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

parser = PydanticOutputParser(
    pydantic_object=ResearchResponse
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a research assistant.

Answer the user's question.

Use the available tools whenever necessary.

Return ONLY the output in the following format.

{format_instructions}
"""
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}")
    ]
).partial(
    format_instructions=parser.get_format_instructions()
)

tools = [search_tool]

agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

query = input("What can I help you research? ")

response = agent_executor.invoke(
    {
        "query": query
    }
)

print(response["output"])
