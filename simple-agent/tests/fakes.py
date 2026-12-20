"""Stand-ins that let the whole agent run in tests without internet, API keys or Ollama."""
import json
import re
import uuid
import zlib
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


def says(text: str) -> AIMessage:
    return AIMessage(content=text)


def calls(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "tool_call"}])


class ScriptedModel(BaseChatModel):
    """A fake chat model. `script(messages)` returns the next reply (use says(...) or calls(...)).
    Text replies are streamed word by word, like a real model."""
    script: Any
    bound: list = []                               # names of the tools the agent offered to the model

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        self.bound = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self.script(messages))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self.script(messages)
        if reply.tool_calls:
            chunks = [{"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                      for i, c in enumerate(reply.tool_calls)]
            yield ChatGenerationChunk(message=AIMessageChunk(content="", tool_call_chunks=chunks, usage_metadata=reply.usage_metadata))
            return
        words = reply.content.split(" ")
        for i, word in enumerate(words):
            last = i == len(words) - 1                      # a real provider reports the token counts with the last chunk
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + ("" if last else " "),
                                                             usage_metadata=reply.usage_metadata if last else None))


class HashEmbeddings(Embeddings):
    """Embeddings without Ollama: each word adds to one of 256 buckets, so texts that share words are close."""

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * 256
        for word in re.findall(r"\w+", text.lower()):
            v[zlib.crc32(word.encode()) % 256] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


def make_pdf(pages: list[str]) -> bytes:
    """A tiny valid PDF with one line of text per page (text must not contain parentheses)."""
    n = len(pages)
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(n))}] /Count {n} >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 50 750 Td ({text}) Tj ET"
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out
