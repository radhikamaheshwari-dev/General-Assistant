
import sys
import time

from agent.config import load_settings
from agent.graph import build_agent

settings = load_settings()
agent = build_agent(settings)
question = " ".join(sys.argv[1:]) or "Explain in about 150 words how a LangGraph agent loop works."
model = settings.llm.groq_model if settings.llm.provider == "groq" else settings.llm.gemini_model
print(f"{settings.llm.provider} / {model}  (thinking: {settings.llm.gemini_thinking or 'model default'})\n> {question}\n")

start, count = time.time(), 0
for event in agent.stream(f"check-{int(start)}", question):
    now = time.time() - start
    if event["type"] == "token":
        count += 1
        print(f"{now:6.2f}s  piece {count:3d}  ({len(event['text']):4d} characters)  {event['text'][:50]!r}")
    elif event["type"] != "done":
        print(f"{now:6.2f}s  {event['type']}: {str(event)[:120]}")
print(f"\n{time.time() - start:.2f}s in total, {count} pieces")
