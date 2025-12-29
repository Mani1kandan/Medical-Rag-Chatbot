from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.format_scratchpad import format_to_tool_messages
from langchain_core.runnables import RunnablePassthrough
from langchain_classic.agents.output_parsers import ToolsAgentOutputParser

from app.core.config import GOOGLE_API_KEY
from app.agents.prompt import company_data_prompt
from app.agents.tools import TOOLS

llm = ChatGoogleGenerativeAI(
    api_key=GOOGLE_API_KEY,
    model="gemini-2.5-flash"
)

llm_with_tools = llm.bind_tools(TOOLS, tool_choice="auto")

agent = (
    RunnablePassthrough.assign(
        agent_scratchpad=lambda x: format_to_tool_messages(x["intermediate_steps"])
    )
    | company_data_prompt
    | llm_with_tools
    | ToolsAgentOutputParser()
)

memory = ConversationBufferWindowMemory(
    k=2,
    memory_key="chat_history",
    return_messages=True
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=TOOLS,
    memory=memory,
    verbose=True,
    return_intermediate_steps=True
)
