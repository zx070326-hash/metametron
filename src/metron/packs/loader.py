"""Asymmetric Progressive-Disclosure Domain Pack Loader (`metron.packs.loader`, <= 180 lines)."""
from __future__ import annotations
from dataclasses import dataclass, field
import importlib.util, json, re, shutil, sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from metron.generator.schema import GoldenSeed

DEFAULT_PACKS_ROOT = Path(__file__).resolve().parents[3] / "packs"
_SCRIPT_CACHE: dict[Path, ModuleType] = {}


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), 0)
    meta: dict[str, Any] = {}
    for raw in (ln.strip() for ln in lines[1:end]):
        if raw and not raw.startswith("#") and ":" in raw:
            k, vs = (p.strip() for p in raw.split(":", 1))
            try:
                val: Any = json.loads(vs.replace("'", '"') if vs.startswith("'") else vs) if (vs.startswith(("[", "{", '"', "'")) or vs in ("true", "false", "null")) else vs
            except json.JSONDecodeError:
                val = vs.strip("\"'")
            meta[k] = val
    return meta, ("\n".join(lines[end + 1 :]).strip() if end else text.strip())


def _load_yaml_file(path: Path) -> Any:
    raw = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-not-found]
        return yaml.safe_load(raw)
    except ImportError:
        cleaned = "\n".join(ln for ln in raw.splitlines() if not ln.lstrip().startswith("#")).strip()
        return json.loads(cleaned) if cleaned else {}


@dataclass(frozen=True)
class PackMetadata:
    """Tier 1 YAML frontmatter from `public/PACK.md` (~80 tokens/pack)."""
    domain_id: str
    name: str
    summary: str
    allowed_solvers: tuple[str, ...] = ("numpy", "scipy")
    auditor_role: str = ""
    synthesizer_role: str = ""
    pack_dir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"domain_id": self.domain_id, "name": self.name, "summary": self.summary,
                "allowed_solvers": list(self.allowed_solvers), "pack_dir": str(self.pack_dir) if self.pack_dir else None}


@dataclass(frozen=True)
class PublicDomainPack:
    """Tier 2/3 Solver-safe view of `packs/<domain>/public/`. Zero reference to `private/`."""
    metadata: PackMetadata
    pack_md: str
    public_dir: Path | None
    assets_dir: Path | None
    scripts_dir: Path | None
    asset_files: tuple[str, ...] = ()
    script_files: tuple[str, ...] = ()

    def load_asset_json(self, filename: str) -> dict[str, Any]:
        if self.assets_dir is None or any(b in filename for b in ("/", "\\", "..")):
            raise FileNotFoundError(f"Asset {filename!r} unavailable in {self.metadata.domain_id!r}")
        return json.loads((self.assets_dir / filename).read_text(encoding="utf-8"))

    def load_primary_constants(self) -> dict[str, Any]:
        for name in ("materials.json", "constants.json"):
            if self.assets_dir is not None and (self.assets_dir / name).is_file():
                return json.loads((self.assets_dir / name).read_text(encoding="utf-8"))
        return {}

    def load_script(self, script_name: str) -> ModuleType:
        if self.scripts_dir is None or any(b in script_name for b in ("/", "\\", "..")):
            raise FileNotFoundError(f"Script {script_name!r} unavailable in {self.metadata.domain_id!r}")
        sp = (self.scripts_dir / script_name).resolve()
        if sp not in _SCRIPT_CACHE:
            spec = importlib.util.spec_from_file_location(f"_metron_pack_{self.metadata.domain_id}_{sp.stem}", str(sp))
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load pack script: {sp}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            _SCRIPT_CACHE[sp] = mod
        return _SCRIPT_CACHE[sp]

    def mount_into(self, dest_dir: str | Path) -> list[str]:
        dst = Path(dest_dir).resolve()
        if self.public_dir is None or not self.public_dir.is_dir():
            return []
        dst.mkdir(parents=True, exist_ok=True)
        mounted: list[str] = []
        for item in sorted(self.public_dir.rglob("*")):
            rel = item.relative_to(self.public_dir)
            if item.is_file() and item.suffix != ".pyc" and not any(p in ("__pycache__", ".pytest_cache") for p in rel.parts):
                (dst / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dst / rel)
                mounted.append(rel.as_posix())
        return mounted


@dataclass(frozen=True)
class GeneratorDomainPack:
    """Generator-only asymmetric domain view combining `public/` + `private/`."""
    public: PublicDomainPack
    seeds: tuple[GoldenSeed, ...] = ()
    rubric_md: str = ""
    engine_ids: tuple[str, ...] = ()
    governing_physics_hint: str = ""
    public_constants: dict[str, Any] = field(default_factory=dict)

    domain_id = property(lambda self: self.public.metadata.domain_id)
    display_name = property(lambda self: self.public.metadata.name)
    auditor_role = property(lambda self: self.public.metadata.auditor_role or f"senior computational {self.display_name.lower()} scientist")
    synthesizer_role = property(lambda self: self.public.metadata.synthesizer_role or f"computational {self.display_name.lower()} benchmark author")
    allowed_solvers = property(lambda self: self.public.metadata.allowed_solvers)
    def get_seed(self, seed_id: str) -> GoldenSeed | None: return next((s for s in self.seeds if s.seed_id == seed_id), None)
    def to_dict(self) -> dict[str, Any]:
        return {"domain_id": self.domain_id, "display_name": self.display_name, "summary": self.public.metadata.summary,
                "auditor_role": self.auditor_role, "synthesizer_role": self.synthesizer_role, "governing_physics_hint": self.governing_physics_hint,
                "has_public_constants": bool(self.public_constants), "allowed_solvers": list(self.allowed_solvers),
                "seed_ids": [s.seed_id for s in self.seeds], "engine_ids": list(self.engine_ids), "has_rubric": bool(self.rubric_md.strip())}

def discover_packs(packs_root: str | Path | None = None) -> list[PackMetadata]:
    """Tier 1 discovery: parse ONLY YAML frontmatter from `packs/*/public/PACK.md`."""
    root, out = (Path(packs_root).resolve() if packs_root is not None else DEFAULT_PACKS_ROOT), []
    if root.is_dir():
        for pdir in sorted(p for p in root.iterdir() if p.is_dir() and (p / "public" / "PACK.md").is_file()):
            fm, _ = _parse_frontmatter((pdir / "public" / "PACK.md").read_text(encoding="utf-8"))
            dom = str(fm.get("domain_id") or pdir.name).strip()
            out.append(PackMetadata(dom, str(fm.get("name") or dom), str(fm.get("summary") or ""),
                                    tuple(str(s) for s in (fm.get("allowed_solvers") or ("numpy", "scipy"))),
                                    str(fm.get("auditor_role") or ""), str(fm.get("synthesizer_role") or ""), pdir.resolve()))
    return out

def load_public_pack(domain_id: str, packs_root: str | Path | None = None) -> PublicDomainPack:
    """Load Tier 2/3 Solver-safe `PublicDomainPack` from `packs/<domain>/public/` ONLY."""
    meta = next((m for m in discover_packs(packs_root) if m.domain_id.lower() == str(domain_id).strip().lower()), None)
    if meta is None or meta.pack_dir is None:
        raise KeyError(f"Unknown public domain pack {domain_id!r}. Available: {[m.domain_id for m in discover_packs(packs_root)]}")
    pub = meta.pack_dir / "public"
    _, body = _parse_frontmatter((pub / "PACK.md").read_text(encoding="utf-8"))
    ad, sd = pub / "assets", pub / "scripts"
    return PublicDomainPack(meta, body, pub, ad if ad.is_dir() else None, sd if sd.is_dir() else None,
                            tuple(sorted(p.name for p in ad.iterdir() if p.is_file())) if ad.is_dir() else (),
                            tuple(sorted(p.name for p in sd.iterdir() if p.is_file() and not p.name.startswith("_"))) if sd.is_dir() else ())

def load_generator_pack(domain_id: str, packs_root: str | Path | None = None) -> GeneratorDomainPack:
    """Load Generator-only `GeneratorDomainPack` combining `public/` + `private/`."""
    from metron.generator.schema import GoldenSeed
    pub = load_public_pack(domain_id, packs_root=packs_root)
    priv = pub.metadata.pack_dir / "private" if pub.metadata.pack_dir is not None else None
    seeds, rubric_md, eng = [], "", ()
    if priv is not None and priv.is_dir():
        if (priv / "seeds.yaml").is_file():
            raw_s = _load_yaml_file(priv / "seeds.yaml")
            seeds = [GoldenSeed.from_dict(x) for x in (raw_s.get("seeds", []) if isinstance(raw_s, dict) else raw_s or []) if isinstance(x, dict)]
        rubric_md = (priv / "rubric.md").read_text(encoding="utf-8").strip() if (priv / "rubric.md").is_file() else ""
        if (priv / "oracles" / "manifest.json").is_file():
            eng = tuple(str(e) for e in (json.loads((priv / "oracles" / "manifest.json").read_text(encoding="utf-8")).get("engine_ids") or ()))
    return GeneratorDomainPack(pub, tuple(seeds), rubric_md, eng, pub.metadata.summary, pub.load_primary_constants())

def generic_generator_pack(domain_id: str, description: str = "", *, allowed_solvers: tuple[str, ...] = ("numpy", "scipy", "torch", "torcwa", "skfem")) -> GeneratorDomainPack:
    raw = str(domain_id or "open_scientific_domain").strip()
    slug = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_") or "open_scientific_domain"
    disp = raw if (" " in raw or any(ch.isupper() for ch in raw)) else raw.replace("_", " ").title()
    hint = f"First-principles modeling, conservation laws, passivity/stability bounds, and tolerance corners for {disp}" + (f": {description.strip()}" if description.strip() else ".")
    meta = PackMetadata(slug, disp, hint, tuple(allowed_solvers), f"senior computational {disp.lower()} scientist", f"computational {disp.lower()} benchmark author", None)
    return GeneratorDomainPack(PublicDomainPack(meta, f"# {disp}\n\n{hint}\n", None, None, None), governing_physics_hint=hint)

def load_pack_script(domain_id: str, script_name: str, packs_root: str | Path | None = None) -> ModuleType:
    return load_public_pack(domain_id, packs_root=packs_root).load_script(script_name)
