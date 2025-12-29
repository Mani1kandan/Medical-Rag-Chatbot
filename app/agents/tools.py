from langchain_core.tools import StructuredTool, Tool
from langchain_tavily import TavilySearch
from pydantic import BaseModel

from app.rag.retriever import get_relevant_chunks



class RetrieverInput(BaseModel):
    query: str


retriever_tool = StructuredTool.from_function(
    func=get_relevant_chunks,
    name="retriever_tool",
    description="Retrieve relevant medical device information from internal PDFs",
    args_schema=RetrieverInput,
)



online_search = TavilySearch(
    max_results=2
)

search_tool = Tool(
    name="online_search",  
    func=online_search.run,
    description="Search the web for medical device information if not found internally"
)



TOOLS = [
    retriever_tool,
    search_tool
]
