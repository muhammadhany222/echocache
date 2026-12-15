"""LLM client (OpenAI-compatible: Ollama on the VM now, Azure OpenAI later). Owner: Mohamed."""
import time
from dataclasses import dataclass
from openai import OpenAI
from . import config

@dataclass
class LLMResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

_client = OpenAI(base_url=config.LLM_BASE_URL, api_key="ollama")

def ask_llm(prompt: str, max_tokens: int = config.LLM_MAX_TOKENS,
            system: str | None = None, model: str | None = None) -> LLMResult:
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    t0 = time.perf_counter()
    r = _client.chat.completions.create(model=model or config.LLM_MODEL, messages=messages,
                                        max_tokens=max_tokens, temperature=config.LLM_TEMPERATURE)
    latency = (time.perf_counter() - t0) * 1000
    u = r.usage
    return LLMResult(r.choices[0].message.content or "",
                     u.prompt_tokens if u else 0, u.completion_tokens if u else 0, latency)

def api_equivalent_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens * config.API_PRICE_INPUT_PER_1M +
            completion_tokens * config.API_PRICE_OUTPUT_PER_1M) / 1e6

if __name__ == "__main__":
    r = ask_llm("What is a semantic cache? One sentence.")
    print(r)
