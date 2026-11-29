"""Default minimal single-step orchestration entrypoint for an Inner-Harness bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def solve(task: Any, compiled_context: Any, bundle: Any, workdir: Path) -> dict[str, Any]:
    """Minimal single-step runner. Evolve via code_orchestra for multi-stage control flow."""
    lib_modules = bundle.list_lib_modules()
    tools = [t.name for t in bundle.load_tools_index()]
    loaded = list(getattr(compiled_context, "loaded_artifact_ids", ()))
    return {
        "task_id": getattr(task, "task_id", ""),
        "domain": getattr(task, "domain", ""),
        "answer": None,
        "compiled_prompt": getattr(compiled_context, "rendered_prompt", ""),
        "available_lib_modules": lib_modules,
        "tools_available": tools,
        "artifacts_used": loaded,
    }
