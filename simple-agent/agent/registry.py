"""Plug-in loader. To add a capability you never touch the agent:
   - a TOOL  = a Python file in tools/ with a function decorated by @tool, then list its name in config.yaml
   - a SKILL = a folder in skills/ with a SKILL.md (instructions for the model), then list its name in config.yaml
"""
import importlib.util
from pathlib import Path

from langchain_core.tools import BaseTool

from .config import ROOT, Settings

TOOLS_DIR = ROOT / "tools"
SKILLS_DIR = ROOT / "skills"


def discover_tools(folder: Path = TOOLS_DIR) -> dict[str, BaseTool]:
    """Import every tools/*.py and collect the objects made with @tool, keyed by tool name."""
    found = {}
    for file in sorted(folder.glob("*.py")):
        if file.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(f"agent_tool_{file.stem}", file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for obj in vars(module).values():
            if isinstance(obj, BaseTool):
                found[obj.name] = obj
    return found


def load_tools(names: list[str], folder: Path = TOOLS_DIR) -> list[BaseTool]:
    available = discover_tools(folder)
    missing = [n for n in names if n not in available]
    if missing:
        raise ValueError(f"config.yaml lists unknown tool(s) {missing}. Tools found in {folder.name}/: {sorted(available)}")
    return [available[n] for n in names]


def load_skills(names: list[str], folder: Path = SKILLS_DIR) -> str:
    """A skill is plain instructions. Its text (minus the --- header) is added to the system prompt."""
    parts = []
    for name in names:
        file = folder / name / "SKILL.md"
        if not file.exists():
            raise ValueError(f"config.yaml lists skill '{name}' but {file} does not exist")
        text = file.read_text()
        body = text.split("---", 2)[2] if text.startswith("---") else text
        parts.append(f"## Skill: {name}\n{body.strip()}")
    return "\n\n".join(parts)


def build_system_prompt(s: Settings, skills_dir: Path = SKILLS_DIR) -> str:
    skills = load_skills(s.agent.skills, skills_dir)
    return s.agent.system_prompt.strip() + ("\n\n" + skills if skills else "")
