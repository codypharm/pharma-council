from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Dict, Any
import hashlib
from dotenv import load_dotenv


load_dotenv()

@dataclass
class RLMConfig:
    root_model: str
    sub_model: str
    max_depth: int = 2
    max_subcalls: int = 100
    max_cost: float = 10.0  # dollars
    timeout_seconds: int = 300


class LLMProvider(ABC):
    """Abstract base for any LLM provider"""

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int) -> str:
        pass

    @abstractmethod
    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        pass


class OpenAIProvider(LLMProvider):
    """For GPT-5.2, GPT-5, GPT-4o (January 2026)"""

    def __init__(self, model: str = "gpt-4o-mini"):
        import openai
        self.client = openai.OpenAI()
        self.model = model

    def generate(self, prompt: str, max_tokens: int = 4000) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens
        )
        return response.choices[0].message.content

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        # GPT-4o pricing (adjust as needed)
        return (input_tokens * 0.005 + output_tokens * 0.015) / 1000


class AnthropicProvider(LLMProvider):
    """For Claude Opus 4.5, Sonnet 4.5, Haiku 4.5 (January 2026)"""

    def __init__(self, model: str = "claude-opus-4.5-20251115"):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def generate(self, prompt: str, max_tokens: int = 4000) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * 0.003 + output_tokens * 0.015) / 1000


class QwenProvider(LLMProvider):
    """For Qwen3 via OpenAI-compatible API (January 2026)"""

    def __init__(self, model: str = "Qwen/Qwen3-235B-A22B-Instruct"):
        import openai
        self.client = openai.OpenAI(
            base_url="https://api.together.xyz/v1",  # or fireworks, hyperbolic
            api_key=os.environ["TOGETHER_API_KEY"]
        )
        self.model = model

    def generate(self, prompt: str, max_tokens: int = 4000) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens
        )
        return response.choices[0].message.content

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens + output_tokens) * 0.0002 / 1000  # Approx


class OllamaProvider(LLMProvider):
    """For local models via Ollama — FREE! (Llama 4, Qwen3, Mistral 3)"""

    def __init__(self, model: str = "llama4-scout:70b"):
        import ollama
        self.model = model

    def generate(self, prompt: str, max_tokens: int = 4000) -> str:
        import ollama
        response = ollama.generate(
            model=self.model,
            prompt=prompt,
            options={"num_predict": max_tokens}
        )
        return response["response"]

    def get_cost(self, input_tokens: int, output_tokens: int) -> float:
        return 0.0  # Local = free!


class ProductionRLM:
    """Production-ready RLM with any LLM provider"""

    def __init__(self, 
                 root_provider: LLMProvider=OpenAIProvider(),
                 sub_provider: LLMProvider=OpenAIProvider(),
                 config: RLMConfig=RLMConfig(root_model="gpt-4o-mini", sub_model="gpt-4o-mini")):
        self.root = root_provider
        self.sub = sub_provider
        self.config = config
        self.total_cost = 0.0
        self.subcall_count = 0
    
    def _format_history(self, history):
        return "\n".join(f"{role}: {text}" for role, text in history) + "\n"

    def _extract_code(self, text):
        if "```python" in text and "```" in text[text.index("```python"):]:
            return text.split("```python", 1)[1].split("```", 1)[0].strip()
        return text.strip() 

    def _extract_final(self, text, state):
        text = text.strip()
        if text.startswith("FINAL("):
            return text[6:-1].strip()
        if "FINAL_VAR(" in text:
            var = text.split("FINAL_VAR(",1)[1].split(")",1)[0].strip()
            return state.get(var, f"[VAR {var} NOT FOUND]")
        return text

    def run(self, context: str, query: str) -> Dict[str, Any]:
        """Run RLM analysis with full telemetry."""
        
        repl_state = {
            "context": context,
            "context_hash": hashlib.sha256(context.encode()).hexdigest()[:16]
        }
        history = []
        iterations = 0
        max_iterations = 50

        system_prompt = self._build_system_prompt(context, query)

        while iterations < max_iterations:
            iterations += 1

            # Check budget
            if self.total_cost >= self.config.max_cost:
                return {"error": "Budget exceeded", "cost": self.total_cost}

            # Get next action
            full_prompt = system_prompt + self._format_history(history)
            action = self.root.generate(full_prompt)
            history.append(("assistant", action))

            # Check for final
            if "FINAL(" in action or "FINAL_VAR(" in action:
                return {
                    "answer": self._extract_final(action, repl_state),
                    "iterations": iterations,
                    "subcalls": self.subcall_count,
                    "cost": self.total_cost
                }

            # Execute
            output = self._safe_execute(action, repl_state)
            history.append(("user", f"Execution output:\n{output}"))

        return {"error": "Max iterations reached", "iterations": iterations}

    def _safe_execute(self, code: str, state: dict) -> str:
        """Sandboxed code execution with sub-LM support."""

        # Extract code
        code = self._extract_code(code)

        # Define safe llm_query
        def llm_query(prompt: str) -> str:
            if self.subcall_count >= self.config.max_subcalls:
                return "[ERROR: Max subcalls reached]"

            self.subcall_count += 1
            result = self.sub.generate(prompt)
            self.total_cost += self.sub.get_cost(len(prompt)//4, len(result)//4)
            return result

        # Sandbox with allowed builtins only
        safe_builtins = {
            'len': len, 'str': str, 'int': int, 'float': float,
            'list': list, 'dict': dict, 'set': set, 'tuple': tuple,
            'range': range, 'enumerate': enumerate, 'zip': zip,
            'sorted': sorted, 'reversed': reversed, 'sum': sum,
            'min': min, 'max': max, 'abs': abs, 'round': round,
            'print': print, 'isinstance': isinstance, 'type': type,
        }

        # Allow safe imports
        import re
        import json
        allowed_modules = {'re': re, 'json': json}

        namespace = {
            **state,
            "llm_query": llm_query,
            "__builtins__": safe_builtins,
            **allowed_modules
        }

        # Capture output
        import io, sys
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()

        try:
            exec(code, namespace)
            output = buffer.getvalue()

            # Update state with new variables
            for k, v in namespace.items():
                if k not in ["__builtins__", "llm_query", "context"]:
                    if isinstance(v, (str, int, float, list, dict)):
                        state[k] = v

        except Exception as e:
            output = f"Error: {type(e).__name__}: {e}"
        finally:
            sys.stdout = old_stdout

        return output[:10000]  # Truncate

    def _build_system_prompt(self, context: str, query: str) -> str:
        return f"""# RLM Environment

        You are a Recursive Language Model operating in a Python REPL.

        ## Available Resources
        - `context`: string variable with {len(context):,} characters
        - `llm_query(prompt)`: call sub-LLM for semantic analysis (max {self.config.max_subcalls} calls)
        - Python code execution with: re, json, basic builtins

        ## Your Task
        {query}

        ## Instructions
        1. Explore the context using Python (slicing, regex, splitting)
        2. Use llm_query() for semantic understanding of chunks
        3. Build up your answer in variables
        4. Return with FINAL(answer) or FINAL_VAR(variable_name)

        ## Example
        Severity: major
        Mechanism: 
        risk_factors: 
        management_recommendations: 
        absolute_contraindications: 
        """