from openai import AsyncOpenAI
from functools import lru_cache
import os
from dotenv import load_dotenv
from valyu import Valyu
from agents import function_tool
from tools.rlm import ProductionRLM

load_dotenv()

valyu = Valyu(api_key=os.getenv("VALYU_API_KEY"))
openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

@function_tool
# @lru_cache(maxsize=512)  # ← re-enable when stable; disable during debug
async def valyu_search(query: str, max_num_results: int = 1) -> str:
    print(f"╔══════════════════════════════════════╗")
    print(f"║ valyu_search STARTED - query: {query!r} ║")
    print(f"╚══════════════════════════════════════╝")

    try:
        print("→ Calling Valyu.search() …")
        response = valyu.search(
            query,
            max_num_results=max_num_results,
            response_length="short",
            fast_mode=True,
            relevance_threshold=1,
            is_tool_call=True,
            search_type="all"
        )
        print(f"→ Valyu returned {len(response.results or [])} results")

        if not response.results:
            print("→ No results → early return")
            return "No sufficiently relevant results found."

        print("→ Building raw_content …")
        raw_output = []
        for result in response.results:
            content = str(result.content or "").strip()
            title   = str(result.title or "(no title)")
            url     = str(result.url or "(no url)")

            raw_output.append(
                f"Title: {title}\n"
                f"{content}\n"
                f"Source: {url}\n"
                "─" * 60
            )
        raw_content = "\n\n".join(raw_output)
        # print(f"→ raw_content length: {len(raw_content):,} chars")

        # rlm = ProductionRLM()
        # summarization_query = """summarize this document"""
        # answer = rlm.run(raw_content, summarization_query)
        # print("→ CLEANED FINAL SUMMARY:")
        # print(answer)
        # print("→ END OF FINAL SUMMARY")

        # sources = "\n".join(f"- {r.url}" for r in response.results)
        # final_text = f"{answer}\n\n**Sources:**\n{sources}"

        # print("╭──────────────────────────────────────╮")
        # print("│ valyu_search FINISHED successfully   │")
        # print("╰──────────────────────────────────────╯")

        return raw_output

    except Exception as e:
        print(f"!!! EXCEPTION in valyu_search !!!")
        print(f"Type: {type(e).__name__}")
        print(f"Message: {str(e)}")
        print(f"Query was: {query!r}")
        return f"Valyu / summarization error: {str(e)} (query: {query!r})"