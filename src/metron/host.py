"""Host project adapter exporting `.mcp.json` and Skills for Claude Code or Codex."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from metron.core.spi import DomainPack
from metron.mcp.server import SKILLS_ROOT


def export_host_project(
    *,
    target: str | Path,
    host: str,
    domain_pack: DomainPack,
    python_executable: str | None = None,
) -> Path:
    """Create a fresh host project wired to the domain-agnostic Metron MCP server and Skills.

    Refuses to overwrite an existing target directory.
    """
    if host not in ("claude", "codex"):
        raise ValueError(f"Unsupported host '{host}'. Choose 'claude' or 'codex'.")
    target_path = Path(target).resolve()
    if target_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing target directory: {target_path}"
        )

    target_path.mkdir(parents=True)
    workspace_dir = target_path / "workspace"
    workspace_dir.mkdir()

    py = python_executable or sys.executable
    mcp_cfg = {
        "mcpServers": {
            "metron": {
                "command": py,
                "args": [
                    "-m",
                    "metron.cli",
                    "mcp",
                    "--workspace",
                    str(workspace_dir),
                    "--domain",
                    domain_pack.pack_id,
                ],
            }
        }
    }

    if host == "claude":
        (target_path / ".mcp.json").write_text(
            json.dumps(mcp_cfg, indent=2) + "\n", encoding="utf-8"
        )
        skills_dest = target_path / ".claude" / "skills"
    else:
        (target_path / ".mcp.json").write_text(
            json.dumps(mcp_cfg, indent=2) + "\n", encoding="utf-8"
        )
        codex_dir = target_path / ".codex"
        codex_dir.mkdir(parents=True, exist_ok=True)
        args_toml = ", ".join(json.dumps(a) for a in mcp_cfg["mcpServers"]["metron"]["args"])
        (codex_dir / "config.toml").write_text(
            f"[mcp_servers.metron]\ncommand = {json.dumps(py)}\nargs = [{args_toml}]\n",
            encoding="utf-8",
        )
        skills_dest = codex_dir / "skills"

    skills_dest.mkdir(parents=True)
    for src_root in [SKILLS_ROOT, domain_pack.initial_skills_dir()]:
        if src_root and src_root.is_dir():
            for sk in src_root.iterdir():
                if sk.is_dir() and (sk / "SKILL.md").is_file():
                    shutil.copytree(sk, skills_dest / sk.name)

    return target_path
