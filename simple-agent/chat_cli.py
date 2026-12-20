"""Chat in the terminal (same agent, no browser).
   python chat_cli.py                 start a new conversation
   python chat_cli.py <thread-id>     continue an earlier one
   /upload path/to/file.pdf           inside the chat: add a file (small: read by the model; large: indexed in Qdrant)
"""
import sys
import uuid
from pathlib import Path

from agent import documents
from agent.config import load_settings
from agent.documents import DocumentStore
from agent.graph import build_agent
from agent.models import make_embeddings


def main():
    settings = load_settings()
    documents.set_store(DocumentStore(settings, make_embeddings(settings)))
    agent = build_agent(settings)
    thread_id = sys.argv[1] if len(sys.argv) > 1 else uuid.uuid4().hex[:12]
    print(f"conversation {thread_id}  (Ctrl+C to quit; continue later with: python chat_cli.py {thread_id})")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text.startswith("/upload "):
            path = Path(text[8:].strip())
            try:
                pages, content = documents.read_file(path.name, path.read_bytes())
                if len(content) <= settings.documents.direct_max_chars:          # same two routes as the web app
                    agent.add_document(thread_id, path.name, content)
                    print(f"{path.name} is small: the model will read all of it")
                else:
                    print(f"indexed {documents.get_store().add_pages(thread_id, path.name, pages)} chunks from {path.name}")
            except Exception as e:
                print(f"  [error] {e}")
            continue
        for event in agent.stream(thread_id, text):
            if event["type"] == "token":
                print(event["text"], end="", flush=True)
            elif event["type"] == "tool_call":
                print(f"\n  [tool] {event['name']}({event['args']})")
            elif event["type"] == "tool_result":
                print(f"  [result{' ERROR' if event['error'] else ''}] {event['content'][:150]!r}")
            elif event["type"] == "log":
                print(f"  [log] {event['text']}")
            elif event["type"] == "error":
                print(f"\n  [error] {event['message']}")
        print()


if __name__ == "__main__":
    main()
