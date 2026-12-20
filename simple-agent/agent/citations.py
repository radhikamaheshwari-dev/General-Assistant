"""Citation check for answers that use the knowledge bases.

The search_knowledge tool labels every passage  [file > section].  The answer must cite what it uses in exactly that form,
and may only cite passages that the search really returned in this answer. Anything else is an invented source.
"""
import re

CITATION = re.compile(r"\[([^\[\]>]+?)\s>\s([^\[\]]+?)\]")


def norm(text: str) -> str:
    return " ".join(text.lower().split())


def check_citations(answer: str, sources) -> dict:
    """sources: the (file, section) pairs the search returned. Returns {cited, invalid, ok}.
    ok means: the answer cites at least one source, and every citation is one the search returned."""
    allowed = {(norm(d), norm(s)) for d, s in sources}
    cited = list(dict.fromkeys(f"{d.strip()} > {s.strip()}" for d, s in CITATION.findall(answer)))
    invalid = [c for c in cited if tuple(norm(p) for p in c.split(" > ", 1)) not in allowed]
    return {"cited": cited, "invalid": invalid, "ok": bool(cited) and not invalid}


def fix_request(check: dict, sources) -> str:
    """The message sent back to the model when the check fails."""
    labels = "\n".join(f"- [{d} > {s}]" for d, s in dict.fromkeys(tuple(x) for x in sources))
    if check["invalid"]:
        problem = "these citations were not in the search results: " + "; ".join(check["invalid"])
    else:
        problem = "the answer cites no source"
    return (f"Citation check failed: {problem}. Rewrite your answer. Cite every fact that comes from the knowledge base as "
            f"[file > section], using only these labels exactly as written:\n{labels}\nDo not cite anything else.")
