from valyu import Valyu
from agents import Agent, WebSearchTool, trace, Runner, gen_trace_id, function_tool
import os
from dotenv import load_dotenv

load_dotenv()

valyu = Valyu(api_key=os.getenv("VALYU_API_KEY"))


@function_tool
def valyu_search(query: str, max_num_results: int = 5) -> str:
    """Search for drug info using Valyu.ai."""
    try:
        response = valyu.search(
            query,
            max_num_results=max_num_results
        )
        
        # Format results for the LLM
        output = []
        for result in response.results:
            output.append(f"Title: {result.title}\nContent: {result.content}\nSource: {result.url}\n---")
        
        return "\n".join(output)
        
    except Exception as e:
        return f"Error searching Valyu: {str(e)}"





