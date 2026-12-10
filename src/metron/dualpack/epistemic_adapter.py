"""Non-Parametric / Discrete Open-Science EpistemicAdapter & Verified Lemma Registry (`<= 220` lines)."""
from __future__ import annotations

from dataclasses import dataclass
import math, re
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable
import metron.core  # noqa: F401  # initialize core before verifier.safe_expr on fresh import
from metron.dualpack.laws import LawBook
from metron.dualpack.poset import AxisRule, PosetSpec, poset_antichain, poset_dominates
from metron.verifier.safe_expr import eval_safe_expression, validate_safe_expression

LEMMA_KINDS: tuple[str, ...] = ("red_line", "reduction", "invariant_bound")
_SMI_TOK = re.compile(r"(\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops]|[=#:-]|\(|\)|\.|%[0-9]{2}|[0-9])")
_BRK_RE = re.compile(r"^\[(?:\d+)?([A-Za-z][a-z]?)(?:@{1,2})?(H(\d*))?([+-]\d*|[+-]+)?\]$")
_BO, _SUBS = {"-": 1.0, "=": 2.0, "#": 3.0, ":": 1.5}, ("metadata", "spec", "descriptors", "metrics")
_ATOM = {"H": (1.008, 1, 1, 0.0), "B": (10.81, 3, 3, 0.0), "C": (12.011, 4, 4, 0.45), "N": (14.007, 3, 3, -0.7), "O": (15.999, 2, 2, -0.8),
         "F": (18.998, 1, 1, 0.3), "Si": (28.085, 4, 4, 0.0), "P": (30.974, 5, 3, 0.0), "S": (32.06, 6, 2, 0.4), "Cl": (35.45, 1, 1, 0.65), "Br": (79.904, 1, 1, 0.85), "I": (126.904, 1, 1, 1.0)}

def _flatten(raw: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for sub in _SUBS if isinstance(raw.get(sub), Mapping) for k, v in raw[sub].items()}
    return {**out, **{k: v for k, v in raw.items() if k not in _SUBS}}

def _collect_premises(*sources: Mapping[str, Any] | None) -> set[str]:
    return {str(v) for src in sources if isinstance(src, Mapping) for flat in (_flatten(src),)
            for k in ("premises", "assumptions") if isinstance(vs := flat.get(k), (list, tuple, set, frozenset)) for v in vs if str(v)}

@dataclass(frozen=True)
class VerifiedLemma:
    """Machine-checkable premise-gated lemma evaluated via AST-whitelisted safe expressions."""
    lemma_id: str; domain_family: str; kind: str  # noqa: E702  # "red_line" | "reduction" | "invariant_bound"
    premises: tuple[str, ...]; predicate: str; conclusion: str; commons_hash: str = ""  # noqa: E702

    def __post_init__(self) -> None:
        if self.kind not in LEMMA_KINDS: raise ValueError(f"Unsupported lemma kind {self.kind!r}")  # noqa: E701
        validate_safe_expression(self.predicate)
    def check_spec(self, invariants: Mapping[str, Any], active_premises: set[str] | frozenset[str] = frozenset()) -> bool:
        if self.premises and not set(self.premises).issubset(active_premises): return False  # noqa: E701
        try: return bool(eval_safe_expression(self.predicate, invariants))  # noqa: E701
        except (KeyError, TypeError, ValueError, ZeroDivisionError): return False  # noqa: E701
    def to_dict(self) -> dict[str, Any]:
        return {"lemma_id": self.lemma_id, "domain_family": self.domain_family, "kind": self.kind, "premises": list(self.premises),
                "predicate": self.predicate, "conclusion": self.conclusion, "commons_hash": self.commons_hash}
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerifiedLemma:
        prem = data.get("premises", data.get("assumptions")) or ()
        return cls(str(data.get("lemma_id") or data.get("id") or ""), str(data.get("domain_family") or ""), str(data.get("kind") or "red_line"),
                   tuple(str(p) for p in prem), str(data["predicate"]), str(data.get("conclusion") or ""), str(data.get("commons_hash") or data.get("commons") or ""))

@runtime_checkable
class EpistemicAdapter(Protocol):
    domain_family: str; poset: PosetSpec  # noqa: E702
    def extract_invariants(self, raw_spec: Mapping[str, Any]) -> dict[str, Any]: ...
    def extract_premises(self, raw_spec: Mapping[str, Any], candidate: Mapping[str, Any] | None = None) -> frozenset[str]: ...
    def default_lemmas(self) -> tuple[VerifiedLemma, ...]: ...

class BaseEpistemicAdapter:
    """Shared poset dominance, antichain reduction, LawBook sync, and 0-call lemma screening."""
    domain_family: str = "generic"; poset: PosetSpec; POSET_SPEC: PosetSpec; SPEC_HINTS: tuple[str, ...] = ()  # noqa: E702

    def extract_invariants(self, raw_spec: Mapping[str, Any]) -> dict[str, Any]: raise NotImplementedError  # noqa: E701
    def extract_premises(self, raw_spec: Mapping[str, Any], candidate: Mapping[str, Any] | None = None) -> frozenset[str]: return frozenset(_collect_premises(raw_spec, candidate))  # noqa: E701
    def default_lemmas(self) -> tuple[VerifiedLemma, ...]: return ()  # noqa: E701
    def dominates(self, witness_raw: Mapping[str, Any], target_raw: Mapping[str, Any]) -> bool: return poset_dominates(self.extract_invariants(witness_raw), self.extract_invariants(target_raw), self.poset)  # noqa: E701
    def antichain(self, witnesses_raw: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if not witnesses_raw: return []  # noqa: E701
        keys = {k for ax in self.poset.axes for k in (ax.spec_key, ax.hi_spec_key, ax.witness_key) if k}
        return [c["_raw"] for c in poset_antichain([{"spec": {k: v for k, v in self.extract_invariants(w).items() if k in keys}, "_raw": dict(w)} for w in witnesses_raw], self.poset)]
    def seed_lawbook(self, book: LawBook) -> int:
        seen = {c.get("lemma_id") for c in book.active("red_line", domain_family=self.domain_family)}
        return sum(book.add("red_line", {**l.to_dict(), "commons_hash": book.commons, "assumptions": list(l.premises), "law_id": l.lemma_id}, check=lambda p: bool(validate_safe_expression(p["predicate"]))) is not None for l in self.default_lemmas() if l.kind == "red_line" and l.lemma_id not in seen)
    def load_lawbook_lemmas(self, book: LawBook) -> tuple[VerifiedLemma, ...]: return tuple(VerifiedLemma.from_dict({**c, "kind": "red_line"}) for c in book.active("red_line", domain_family=self.domain_family) if c.get("predicate"))  # noqa: E701
    def screen_lemmas(self, raw_spec: Mapping[str, Any], candidate: Mapping[str, Any] | None = None, extra_lemmas: Sequence[VerifiedLemma] = (), *, lawbook: LawBook | None = None) -> dict[str, Any]:
        merged = {**_flatten(raw_spec), **(_flatten(candidate) if isinstance(candidate, Mapping) else {})}
        inv, prem = self.extract_invariants(merged), self.extract_premises(raw_spec, candidate)
        lemmas = {l.lemma_id: l for l in (*self.default_lemmas(), *(self.load_lawbook_lemmas(lawbook) if lawbook else ()), *extra_lemmas)}
        hits = [l for l in lemmas.values() if l.check_spec(inv, prem)]
        if reds := [l for l in hits if l.kind == "red_line"]: return {"allowed": False, "triggered_lemmas": [l.to_dict() for l in reds], "action": "red_line_block"}  # noqa: E701
        if redc := [l for l in hits if l.kind == "reduction"]: return {"allowed": True, "triggered_lemmas": [l.to_dict() for l in redc], "action": "verified_reduction"}  # noqa: E701
        return {"allowed": True, "triggered_lemmas": [l.to_dict() for l in hits], "action": "pass"}

class AlgorithmicKernelAdapter(BaseEpistemicAdapter):
    """Discrete algorithmic complexity & resource-budget adapter (sorting, graph, array kernels)."""
    domain_family = "algorithmic_kernel"
    poset = POSET_SPEC = PosetSpec("algorithmic_kernel", ("problem_class", "input_size_n", "max_ops_budget", "memory_kb"), (
        AxisRule("slice_eq", "problem_class", default="comparison_sort"), AxisRule("slice_eq", "exact_precision", default=True),
        AxisRule("interval_sub", "min_input_size_n", hi_spec_key="input_size_n"),
        AxisRule("budget_lower", "max_ops_budget", witness_key="measured_ops"), AxisRule("budget_lower", "memory_kb", witness_key="measured_memory_kb")), scaling_mode="none")
    SPEC_HINTS = ("problem_class", "input_size_n", "max_ops_budget", "memory_kb", "key_range", "num_edges", "ops_over_nlogn")

    def extract_invariants(self, raw_spec: Mapping[str, Any]) -> dict[str, Any]:
        s = _flatten(raw_spec); n = float(s.get("input_size_n", s.get("n", s.get("num_nodes", s.get("array_len", 1)))) or 1)  # noqa: E702
        ops, mem, nlog = float(s.get("max_ops_budget", s.get("ops_budget", s.get("max_ops", 0.0))) or 0.0), float(s.get("memory_kb", s.get("max_memory_kb", 1024.0)) or 1024.0), n * math.log2(max(n, 2.0))
        edges = int(s["num_edges"]) if "num_edges" in s else (len(s["edges"]) if isinstance(s.get("edges"), Sequence) and not isinstance(s.get("edges"), (str, bytes)) else 0)
        return {"problem_class": str(s.get("problem_class") or s.get("task_type") or "comparison_sort"), "exact_precision": bool(s.get("exact_precision", True)),
                "min_input_size_n": 0.0, "input_size_n": n, "max_ops_budget": ops, "memory_kb": mem, "n_log2_n": nlog, "ops_per_n": ops / max(n, 1e-9), "ops_over_nlogn": ops / max(nlog, 1e-9),
                "num_edges": edges, "data_structure": str(s.get("data_structure") or ("graph" if (edges or "directed" in s) else "array")),
                **{k: float(s[k]) for k in ("key_range", "measured_ops", "measured_memory_kb") if s.get(k) is not None}}
    def extract_premises(self, raw_spec: Mapping[str, Any], candidate: Mapping[str, Any] | None = None) -> frozenset[str]:
        s, prem = _flatten(raw_spec), _collect_premises(raw_spec, candidate)
        n = float(s.get("input_size_n", s.get("n", 1)) or 1)
        if s.get("small_integer_keys") or str(s.get("key_type", "")).lower() in ("int", "integer", "uint") or (s.get("key_range") is not None and float(s["key_range"]) <= n): prem.add("small_integer_keys")  # noqa: E701
        if str(s.get("problem_class") or "comparison_sort") == "comparison_sort" and "small_integer_keys" not in prem:
            if s.get("comparison_model", True): prem.add("comparison_model")  # noqa: E701
            if s.get("general_order", True): prem.add("general_order")  # noqa: E701
        return frozenset(prem)
    def default_lemmas(self) -> tuple[VerifiedLemma, ...]:
        return (VerifiedLemma("LEM-ALG-001", self.domain_family, "red_line", ("comparison_model", "general_order"), "problem_class == 'comparison_sort' and ops_over_nlogn < 0.99", "Comparison sort requires >= n log2 n ops; budget infeasible."),
                VerifiedLemma("LEM-ALG-002", self.domain_family, "reduction", ("small_integer_keys",), "problem_class == 'comparison_sort' and key_range <= input_size_n", "Bounded integer keys reduce sort to O(n + k) counting/radix."))

def _parse_smiles_graph(smiles: str) -> dict[str, Any]:
    atoms: list[tuple[str, bool, int, int, bool]] = []; bonds: list[tuple[int, int, float]] = []  # noqa: E702
    stack: list[int] = []; rings: dict[str, tuple[int, float]] = {}; prev: int | None = None; pbo: float | None = None  # noqa: E702
    for tok in _SMI_TOK.findall(smiles):
        if tok == "(": (stack.append(prev) if prev is not None else None)  # noqa: E701
        elif tok == ")": prev = stack.pop() if stack else prev  # noqa: E701
        elif tok == ".": prev = pbo = None  # noqa: E701
        elif tok in _BO: pbo = _BO[tok]  # noqa: E701
        elif tok.isdigit() or tok.startswith("%"):
            if prev is None: continue  # noqa: E701
            if tok in rings: u, ubo = rings.pop(tok); bonds.append((u, prev, pbo or ubo or (1.5 if atoms[u][1] and atoms[prev][1] else 1.0)))  # noqa: E701,E702
            else: rings[tok] = (prev, pbo or 0.0)  # noqa: E701
            pbo = None
        else:
            if tok.startswith("["):
                if not (m := _BRK_RE.match(tok)): continue  # noqa: E701
                rs, hg, hn, cg = m.group(1), m.group(2), m.group(3), m.group(4)
                arom, sym, eh, br = rs[0].islower(), rs[0].upper() + rs[1:], ((int(hn) if hn else 1) if hg else 0), True
                chg = (1 if cg[0] == "+" else -1) * (int(cg[1:]) if len(cg) > 1 and cg[1:].isdigit() else len(cg)) if cg else 0
            else: arom, sym, eh, chg, br = tok[0].islower(), tok[0].upper() + tok[1:], 0, 0, False  # noqa: E701
            idx = len(atoms); atoms.append((sym, arom, eh, chg, br))  # noqa: E702
            if prev is not None: bonds.append((prev, idx, pbo if pbo is not None else (1.5 if arom and atoms[prev][1] else 1.0)))  # noqa: E701
            prev, pbo = idx, None
    adj: list[list[int]] = [[] for _ in atoms]; b_non, k_arom = [0.0] * len(atoms), [0] * len(atoms)  # noqa: E702
    for u, v, bo in bonds:
        adj[u].append(v); adj[v].append(u)  # noqa: E702
        if bo == 1.5: k_arom[u] += 1; k_arom[v] += 1  # noqa: E701,E702
        else: b_non[u] += bo; b_non[v] += bo  # noqa: E701,E702
    mw, hbd, hba, defect, logp_s, rot = 0.0, 0, 0, len(rings), 0.0, 0
    for i, (sym, _ar, eh, chg, br) in enumerate(atoms):
        aw, mv, iv0, lw = _ATOM.get(sym, (12.011, 4, 0, 0.0))
        defect += max(0, int(math.ceil(b_non[i] + k_arom[i] + eh - max(0, mv + (-abs(chg) if sym == "C" else chg)))))
        occ = (int(1.5 * k_arom[i]) + b_non[i]) if (k_arom[i] and b_non[i] < 2) else (k_arom[i] + b_non[i])
        iv = (4 if occ <= 4 else 6) if (sym == "S" and occ > 2) else (5 if (sym == "P" and occ > 3) else iv0)
        tot_h = eh + (0 if br else max(0, int(iv - occ))); mw += aw + tot_h * _ATOM["H"][0]; logp_s += lw  # noqa: E702
        if sym in ("N", "O"): hba += 1; hbd += int(tot_h > 0)  # noqa: E701,E702
    for u, v, bo in bonds:
        if bo == 1.0 and len(adj[u]) > 1 and len(adj[v]) > 1:
            vis, q = {u}, [u]
            while q and v not in vis:
                cur = q.pop(); nbs = [nb for nb in adj[cur] if not (cur == u and nb == v) and nb not in vis]; vis.update(nbs); q.extend(nbs)  # noqa: E702
            rot += int(v not in vis)
    pen = max(0.0, (mw - 350.0) / 300.0) + max(0.0, (abs(logp_s - 2.2) - 1.5) / 5.0) + 0.06 * max(0, hbd - 3) + 0.04 * max(0, rot - 5)
    return {"heavy_atoms": sum(1 for a in atoms if a[0] != "H"), "h_bond_donors": hbd, "h_bond_acceptors": hba, "rotatable_bonds": rot, "mw_da": round(mw, 3),
            "net_valence_defect": int(defect), "logp": round(logp_s, 3), "qed": round(max(0.05, min(0.95, 0.9 * math.exp(-pen))), 4), "net_charge": sum(a[3] for a in atoms)}

class MolecularGraphAdapter(BaseEpistemicAdapter):
    """Discrete molecular-graph & medicinal-chemistry adapter over SMILES or descriptors."""
    domain_family = "molecular_graph"
    poset = POSET_SPEC = PosetSpec("molecular_graph", ("scaffold_class", "max_heavy_atoms", "max_rotatable_bonds", "logp_lo", "logp_hi"), (
        AxisRule("slice_eq", "scaffold_class", default="generic"), AxisRule("budget_lower", "max_heavy_atoms", witness_key="heavy_atoms"),
        AxisRule("budget_lower", "max_rotatable_bonds", witness_key="rotatable_bonds"),
        AxisRule("interval_sub", "logp_lo", hi_spec_key="logp_hi"), AxisRule("interval_sub", "qed_floor", hi_spec_key="min_qed")), scaling_mode="none")
    SPEC_HINTS = ("scaffold_class", "smiles", "heavy_atoms", "max_heavy_atoms", "mw_da", "logp", "logp_lo", "min_qed", "qed", "h_bond_donors", "net_valence_defect")

    def extract_invariants(self, raw_spec: Mapping[str, Any]) -> dict[str, Any]:
        s = _flatten(raw_spec); g = _parse_smiles_graph(str(s["smiles"])) if s.get("smiles") else {}  # noqa: E702
        ha, rb = float(s.get("heavy_atoms", g.get("heavy_atoms", s.get("max_heavy_atoms", 0)))), float(s.get("rotatable_bonds", g.get("rotatable_bonds", s.get("max_rotatable_bonds", 0))))
        has_band = s.get("logp_lo") is not None and s.get("logp_hi") is not None
        logp = float(s.get("logp", g.get("logp", 0.5 * (float(s["logp_lo"]) + float(s["logp_hi"])) if has_band else 2.0)))
        logp_lo, logp_hi = (float(s["logp_lo"]), float(s["logp_hi"])) if has_band else (logp, logp)
        qed = float(s["qed"]) if s.get("qed") is not None else float(s["min_qed"]) if s.get("min_qed") is not None else float(g.get("qed", 0.5))
        return {"scaffold_class": str(s.get("scaffold_class") or "generic"), "heavy_atoms": int(round(ha)), "max_heavy_atoms": float(s.get("max_heavy_atoms", ha)),
                "rotatable_bonds": int(round(rb)), "max_rotatable_bonds": float(s.get("max_rotatable_bonds", rb)), "h_bond_donors": int(s.get("h_bond_donors", g.get("h_bond_donors", 0))),
                "h_bond_acceptors": int(s.get("h_bond_acceptors", g.get("h_bond_acceptors", 0))), "mw_da": float(s.get("mw_da", g.get("mw_da", ha * 13.5))),
                "net_valence_defect": int(s.get("net_valence_defect", g.get("net_valence_defect", 0))), "logp": logp, "logp_lo": logp_lo, "logp_hi": logp_hi, "qed_floor": 0.0, "qed": qed, "min_qed": qed}
    def extract_premises(self, raw_spec: Mapping[str, Any], candidate: Mapping[str, Any] | None = None) -> frozenset[str]:
        m, prem = {**_flatten(raw_spec), **(_flatten(candidate) if isinstance(candidate, Mapping) else {})}, _collect_premises(raw_spec, candidate)
        chg = _parse_smiles_graph(str(m["smiles"]))["net_charge"] if m.get("smiles") else int(m.get("net_charge", 0) or 0)
        if m.get("neutral_closed_shell", True) is not False and chg == 0: prem.add("neutral_closed_shell")  # noqa: E701
        if m.get("oral_drug_like") is True or str(m.get("route", "")).lower() == "oral" or "oral" in str(m.get("scaffold_class", "")).lower(): prem.add("oral_drug_like")  # noqa: E701
        return frozenset(prem)
    def default_lemmas(self) -> tuple[VerifiedLemma, ...]:
        return (VerifiedLemma("LEM-MOL-001", self.domain_family, "red_line", ("neutral_closed_shell",), "net_valence_defect > 0", "Neutral closed-shell molecular graph violates valence conservation."),
                VerifiedLemma("LEM-MOL-002", self.domain_family, "red_line", ("oral_drug_like",), "mw_da > 500.0 and h_bond_donors > 5", "Oral drug-like candidate violates Lipinski MW > 500 & HBD > 5."))

class EpistemicAdapterRegistry:
    """Registry mapping domain families and task specs to concrete `EpistemicAdapter` instances."""
    def __init__(self, adapters: Sequence[EpistemicAdapter] = ()) -> None:
        self._adapters: dict[str, EpistemicAdapter] = {}
        for ad in adapters: self.register(ad)  # noqa: E701
    def register(self, adapter: EpistemicAdapter) -> EpistemicAdapter:
        if not (fam := str(getattr(adapter, "domain_family", "") or "").strip()): raise ValueError("Empty domain_family.")  # noqa: E701
        self._adapters[fam] = adapter; return adapter  # noqa: E702
    def get(self, domain_family: str) -> EpistemicAdapter | None: return self._adapters.get(str(domain_family))  # noqa: E701
    def list_families(self) -> list[str]: return sorted(self._adapters)  # noqa: E701
    def resolve_for_spec(self, spec: Mapping[str, Any]) -> EpistemicAdapter | None:
        s = _flatten(spec)
        for fk in ("domain_family", "domain_id"):
            if (fam := str(s.get(fk) or "")) in self._adapters: return self._adapters[fam]  # noqa: E701
        best: tuple[int, str, EpistemicAdapter | None] = (0, "", None)
        for fam, ad in sorted(self._adapters.items()):
            req = set(ad.poset.required_keys)
            if req and req.issubset(s): return ad  # noqa: E701
            if (sc := len((set(getattr(ad, "SPEC_HINTS", ())) | req | {ax.spec_key for ax in ad.poset.axes}) & set(s))) > best[0]: best = (sc, fam, ad)  # noqa: E701
        return best[2]

DEFAULT_EPISTEMIC_REGISTRY = EpistemicAdapterRegistry((AlgorithmicKernelAdapter(), MolecularGraphAdapter()))
__all__ = ["LEMMA_KINDS", "VerifiedLemma", "EpistemicAdapter", "BaseEpistemicAdapter", "AlgorithmicKernelAdapter",
           "MolecularGraphAdapter", "EpistemicAdapterRegistry", "DEFAULT_EPISTEMIC_REGISTRY"]
