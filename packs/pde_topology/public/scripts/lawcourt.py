"""Law court (v4.4): how a derivation becomes a commons law, how a law is used as an anchor, and how a wrong law leaves.

Commons institution, domain-neutral: this file is byte-identical in every commons (`public/scripts/lawcourt.py`), next to
`quad.py`. Everything domain-specific comes from the domain's adapter (`public/scripts/court_adapter.py`): the
evaluator-backed observables, the court's own assumption checkers, a design/setting sampler, a vector encoding for
attacks, and the map from a public task spec to court terms. Self-contained (stdlib + numpy + scipy), so anyone who can
read commons -- solver or generator -- can run the court on their own claims first (`python lawcourt.py check <claim.py>`).
The orchestrator runs the same code with a sandboxed loader for every module it did not write (pipelines/v44_court.py).

Objects
  claim  an executable assertion in commons vocabulary, written by either side. A module with
           CLAIM = {"kind": "bound" | "sum_rule" | "approximation" | "counterexample", "name": str, "statement": str,
                    "observable": <adapter observable>, "assumptions": [ontology names], "setting_space": {...},
                    "parents": [law ids it was derived from], "new_assumptions": {name: "meaning"}}
           applies(setting, design) -> bool   the claimant's own domain predicate; the court ANDs its checkers
           rhs(setting, design) -> float      bound / sum_rule: observable(setting, design) <= rhs
           weight(setting, layer) -> float    optional: rhs = sum_i weight(layer_i) * thickness_i (makes the law an anchor)
         approximation: CLAIM["quantity"], approx(setting, design, x) -> float, err(setting, design, x) -> float on the
                        adapter's grid x; the court checks |approx - exact| <= err where applies() holds.
         counterexample: CLAIM["target"] = law id, CLAIM["setting"], CLAIM["design"]; refutes the target if admissible
                        under the target's assumptions and observable > rhs.
  law    an admitted claim: module copied into `public/laws/`, a registry entry (provisional -> established -> retired),
         corroborations (independent equivalent claims), the court record, provenance, parents, the evaluator hash.

The court never trusts a claimant's left-hand side: observables are computed by the commons evaluator. A bound that is
true but loose is admitted (it is true); it becomes `dominated` when a tighter law with at least its domain arrives.
Verdict reasons: interface | vacuous | falsified | equivalent | redundant | admitted (| retired for challenges).
A falsified bound carries `narrowed`: the first commons term whose addition makes it survive (see Court._narrow).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

KINDS = ("bound", "sum_rule", "approximation", "counterexample")
TOL = 3e-3          # relative slack for quadrature error: a bound is falsified only if observable > rhs * (1 + TOL)
EQ_TOL = 2e-2       # a sum rule must be attained: sup observable / rhs >= 1 - EQ_TOL on the sample
EQUIV_TOL = 5e-3    # two laws are equivalent if their rhs agree within this relative tolerance where both apply
MIN_ADMISSIBLE = 30  # fewer admissible samples than this: vacuous (the claim says nothing the court can test)


# ------------------------------------------------------------------ loading ------------------------------------------------------------------
def load_module(path: str | Path, name: str | None = None) -> Any:
    """In-process loader (the default for a claimant checking its own claims). Metron's court passes a sandboxed loader."""
    p = Path(path)
    spec = importlib.util.spec_from_file_location(name or f"_claim_{p.stem.replace('-', '_')}", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def find_adapter(commons: str | Path) -> Any:
    return load_module(Path(commons) / "scripts" / "court_adapter.py", "_court_adapter")


def sha256_file(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ------------------------------------------------------------------ registry ------------------------------------------------------------------
class Registry:
    """`public/laws/REGISTRY.json` (current state) + `public/laws/LEDGER.jsonl` (append-only events) + one module per law.
    Laws are never deleted: retirement is a status plus a ledger event with the counterexample."""

    def __init__(self, commons: str | Path):
        self.dir = Path(commons) / "laws"
        self.path = self.dir / "REGISTRY.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {"schema": "metron.commons.laws/v1", "laws": {}}

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")

    def event(self, rec: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with (self.dir / "LEDGER.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": round(time.time(), 3), **rec}, ensure_ascii=False, sort_keys=True) + "\n")

    def laws(self, status: tuple[str, ...] = ("provisional", "established"), observable: str | None = None) -> list[dict]:
        return [v for _, v in sorted(self.data["laws"].items()) if v["status"] in status and (observable is None or v["observable"] == observable)]

    def get(self, lid: str) -> dict:
        return self.data["laws"][lid]

    def next_id(self) -> str:
        return f"L-{len(self.data['laws']) + 1:04d}"

    def module_path(self, lid: str) -> Path:
        return self.dir / self.get(lid)["module"]

    def admit(self, claim_path: Path, claim: dict, record: dict, provenance: dict) -> str:
        lid = self.next_id()
        slug = "".join(ch if ch.isalnum() else "_" for ch in str(claim.get("name", "law")).lower())[:32].strip("_") or "law"
        mod = f"{lid}-{slug}.py"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / mod).write_text(Path(claim_path).read_text(encoding="utf-8"), encoding="utf-8")
        self.data["laws"][lid] = {
            "id": lid, "name": claim.get("name"), "kind": record.get("kind_admitted", claim["kind"]), "observable": claim["observable"],
            "statement": claim.get("statement", ""), "assumptions": list(claim.get("assumptions", [])),
            "new_assumptions": dict(claim.get("new_assumptions", {})), "setting_space": claim.get("setting_space", {}),
            "parents": list(claim.get("parents", [])), "module": mod, "sha256": sha256_file(self.dir / mod),
            **({"narrowed_from": claim["narrowed_from"]} if claim.get("narrowed_from") else {}),
            "status": "provisional", "origin": provenance.get("side", "unknown"), "provenance": [provenance],
            "corroborations": [], "court": record, "anchor": bool(record.get("has_weight")),
        }
        for name, meaning in dict(claim.get("new_assumptions", {})).items():
            if name not in self.data.setdefault("terms", {}) and record.get("term_fns", {}).get(name):
                self.data["terms"][name] = {"law": lid, "fn": f"assume_{name}", "meaning": meaning}
        self.save()
        self.event({"event": "admit", "law": lid, "claim": provenance.get("claim"), "side": provenance.get("side"), "court": record,
                    "new_terms": sorted(claim.get("new_assumptions", {}))})
        return lid

    def corroborate(self, lid: str, provenance: dict, establish_at: int = 2) -> str:
        law = self.get(lid)
        law["corroborations"].append(provenance)
        authors = {p.get("author") for p in law["provenance"] + law["corroborations"]}
        if law["status"] == "provisional" and len(authors) >= establish_at:
            law["status"] = "established"
        self.save()
        self.event({"event": "corroborate", "law": lid, "by": provenance, "status": law["status"]})
        return law["status"]

    def retire(self, lid: str, why: str, counterexample: dict | None = None) -> list[str]:
        """Retire a law; return the ids of laws that named it as a parent (flagged for re-hearing, not retired: a derivation
        that used a false premise may still be true, and only the court can say)."""
        law = self.get(lid)
        law["status"] = "retired"
        law["retired"] = {"why": why, "counterexample": counterexample, "ts": round(time.time(), 3)}
        dependents = [k for k, v in self.data["laws"].items() if lid in v.get("parents", []) and v["status"] != "retired"]
        for k in dependents:
            self.data["laws"][k].setdefault("flags", []).append(f"parent {lid} retired")
        self.save()
        self.event({"event": "retire", "law": lid, "why": why, "counterexample": counterexample, "flag_dependents": dependents})
        return dependents

    def dominate(self, lid: str, by: str) -> None:
        law = self.get(lid)
        if law["status"] != "retired":
            law.setdefault("dominated_by", []).append(by)
            self.save()
            self.event({"event": "dominated", "law": lid, "by": by})

    def update_frontier(self, lid: str, s_star: float, provenance: dict) -> dict:
        law = self.get(lid)
        s_val = round(float(s_star), 6)
        cur = float((law.get("frontier") or {}).get("s_star") or 0.0)
        if not math.isfinite(s_val) or s_val <= cur:
            return {"law": lid, "updated": False, "prev_s_star": cur or None, "s_star": cur or None, "frontier": law.get("frontier")}
        prov = dict(provenance or {})
        law["frontier"] = {"s_star": s_val, "provenance": prov}
        self.save()
        self.event({"event": "frontier", "law": lid, "prev_s_star": cur or None, "s_star": s_val, "provenance": prov})
        return {"law": lid, "updated": True, "prev_s_star": cur or None, "s_star": s_val, "frontier": law["frontier"]}


# ------------------------------------------------------------------ the court ------------------------------------------------------------------
class Court:
    def __init__(self, commons: str | Path, *, adapter: Any = None, loader: Callable[[Path], Any] = load_module,
                 seed: int = 0, n_samples: int = 400, n_starts: int = 4, max_iter: int = 150, narrow_tries: int = 2):
        self.commons = Path(commons)
        self.A = adapter or find_adapter(self.commons)
        self.registry = Registry(self.commons)
        self.loader, self.seed, self.n_samples, self.n_starts, self.max_iter = loader, seed, n_samples, n_starts, max_iter
        self.narrow_tries = narrow_tries
        self._law_mods: dict[str, Any] = {}

    def close(self) -> None:
        for m in self._law_mods.values():
            if callable(getattr(type(m), "close", None)):
                m.close()
        self._law_mods.clear()

    # ---------- helpers ----------
    def law_module(self, lid: str) -> Any:
        if lid not in self._law_mods:
            self._law_mods[lid] = self.loader(self.registry.module_path(lid))
        return self._law_mods[lid]

    def checkers(self) -> dict[str, Callable]:
        """The court's executable vocabulary: the adapter's built-in checkers plus every term an admitted law introduced
        (the law's own `assume_<name>` predicate, which became commons vocabulary when the law was admitted)."""
        chk = dict(self.A.assumption_checkers())
        for name, t in self.registry.data.get("terms", {}).items():
            if name not in chk and self.registry.get(t["law"])["status"] != "retired":
                lm = self.law_module(t["law"])
                chk[name] = (lambda fn: (lambda s, d: bool(fn(s, d))))(getattr(lm, t["fn"]))
        return chk

    def _court_holds(self, assumptions: list[str], setting: dict, design: list, mod: Any = None) -> tuple[bool, list[str]]:
        """Every named assumption must hold. Names the commons cannot check yet fall back to the claim's own
        `assume_<name>` predicate (recorded as unchecked); a name with neither is unchecked and left to applies()."""
        chk, unchecked = self.checkers(), []
        for a in assumptions:
            f = chk.get(a)
            if f is None and mod is not None and callable(getattr(mod, f"assume_{a}", None)):
                f = getattr(mod, f"assume_{a}")
                unchecked.append(a)
            if f is None:
                unchecked.append(a)
            elif not self._safe(f, setting, design, default=False):
                return False, unchecked
        return True, unchecked

    @staticmethod
    def _safe(fn: Callable, *a: Any, default: Any = None) -> Any:
        try:
            return fn(*a)
        except Exception:  # noqa: BLE001
            return default

    def _admissible(self, mod: Any, claim: dict, setting: dict, design: list) -> bool:
        ok, _ = self._court_holds(claim.get("assumptions", []), setting, design, mod)
        return bool(ok and self._safe(mod.applies, setting, design, default=False))

    def _ratio(self, mod: Any, claim: dict, setting: dict, design: list) -> float | None:
        """Scale-free excess, reported as 1 + (observable - rhs) / max(|rhs|, scale), where scale = ∫ |integrand| (the
        adapter's `observable_full`) so that a law whose right side is near zero is not "falsified" by quadrature noise.
        For a nonnegative integrand and rhs > 0 this is observable / rhs whenever the law holds."""
        rhs = self._safe(mod.rhs, setting, design)
        if rhs is None or isinstance(rhs, bool) or not isinstance(rhs, (int, float)) or not math.isfinite(float(rhs)):
            return None
        full = getattr(self.A, "observable_full", None)
        res = self._safe(full, claim["observable"], setting, design) if full else None
        if res is None:
            obs = self._safe(self.A.observable, claim["observable"], setting, design)
            res = None if obs is None else (obs, abs(obs))
        if res is None or not math.isfinite(res[0]):
            return None
        obs, scale = float(res[0]), float(res[1])
        den = max(abs(float(rhs)), scale, 1e-12)
        return 1.0 + (obs - float(rhs)) / den

    def _laws_on(self, observable: str, exclude: str | None = None) -> list[tuple[str, dict, Any]]:
        out = []
        for law in self.registry.laws(observable=observable):
            if law["id"] != exclude:
                out.append((law["id"], law, self.law_module(law["id"])))
        return out

    # ---------- hearing ----------
    def hear(self, claim_path: str | Path, provenance: dict | None = None, *, write: bool = True) -> dict:
        prov = dict(provenance or {})
        prov.setdefault("claim", str(claim_path))
        try:
            mod = self.loader(Path(claim_path))
            claim = dict(mod.CLAIM)
        except Exception as e:  # noqa: BLE001
            return {"claim": str(claim_path), "verdict": "interface", "why": f"load failed: {type(e).__name__}: {str(e)[:300]}"}
        try:
            kind = claim.get("kind")
            if kind not in KINDS:
                return {"claim": str(claim_path), "verdict": "interface", "why": f"kind {kind!r} not in {KINDS}"}
            if kind == "counterexample":
                return self.challenge_with(mod, claim, prov, write=write)
            if claim.get("observable") not in self.A.OBSERVABLES:
                return {"claim": str(claim_path), "name": claim.get("name"), "verdict": "interface",
                        "why": f"observable {claim.get('observable')!r} not in commons vocabulary {list(self.A.OBSERVABLES)}"}
            if kind == "approximation":
                return self._hear_approx(mod, claim, claim_path, prov, write)
            return self._hear_bound(mod, claim, claim_path, prov, write)
        finally:
            if callable(getattr(type(mod), "close", None)):   # a sandboxed claim's worker ends with its hearing
                mod.close()

    def _sample(self, claim: dict, seed_offset: int = 0) -> list[tuple[dict, list]]:
        rng = np.random.default_rng([self.seed, seed_offset, 4404])
        return self.A.sample(rng, claim.get("setting_space", {}), self.n_samples)

    def _hear_bound(self, mod: Any, claim: dict, claim_path: Any, prov: dict, write: bool, narrow: bool = True) -> dict:
        rec: dict[str, Any] = {"claim": str(claim_path), "name": claim.get("name"), "kind": claim["kind"], "observable": claim["observable"]}
        missing = [f for f in ("applies", "rhs") if not callable(getattr(mod, f, None))]
        if missing:
            return {**rec, "verdict": "interface", "why": f"missing {missing}"}
        unknown = sorted(set(claim.get("assumptions", [])) - set(self.checkers()))
        rec["unchecked_assumptions"] = unknown
        samples = self._sample(claim)
        adm, ratios = [], []
        for s, d in samples:
            if self._admissible(mod, claim, s, d):
                r = self._ratio(mod, claim, s, d)
                if r is not None:
                    adm.append((s, d)); ratios.append(r)
        rec["n_samples"], rec["n_admissible"] = len(samples), len(adm)
        rec["n_divergent"] = sum(1 for s, d in samples if self._admissible(mod, claim, s, d)) - len(adm)
        rec["court_admissible_share"] = round(sum(self._court_holds(claim.get("assumptions", []), s, d, mod)[0] for s, d in samples) / max(1, len(samples)), 3)
        if len(adm) < MIN_ADMISSIBLE:
            return {**rec, "verdict": "vacuous", "why": f"{len(adm)} admissible samples < {MIN_ADMISSIBLE}"}
        order = np.argsort(ratios)[::-1]
        worst, worst_at = float(ratios[order[0]]), adm[order[0]]
        # adversarial push from the worst few and from the most typical: maximize observable / rhs over the encoding
        for idx in list(order[: self.n_starts]):
            r, at = self._attack(mod, claim, *adm[idx])
            if r > worst:
                worst, worst_at = r, at
        rec["worst_ratio"] = round(worst, 5)
        rec["sup_ratio_sampled"] = round(float(ratios[order[0]]), 5)
        rec["median_ratio"] = round(float(np.median(ratios)), 5)
        if worst > 1 + TOL:
            s, d = worst_at
            out = {**rec, "verdict": "falsified", "why": f"1 + excess = {worst:.4f} > 1 + {TOL}",
                   "counterexample": {"setting": s, "design": d, "ratio": round(worst, 5)}}
            if narrow and self.narrow_tries > 0:
                out["narrowed"] = self._narrow(mod, claim, claim_path, prov, write, samples, worst_at)
            return out
        rec["kind_admitted"] = claim["kind"]
        if claim["kind"] == "sum_rule" and worst < 1 - EQ_TOL:
            rec["kind_admitted"] = "bound"
            rec["note"] = f"claimed sum rule never attained on the sample (sup {worst:.4f}); admitted as a bound"
        rec["has_weight"] = callable(getattr(mod, "weight", None))
        rec["term_fns"] = {a: callable(getattr(mod, f"assume_{a}", None)) for a in claim.get("new_assumptions", {})}
        nov = self._novelty(mod, claim, adm)
        rec["novelty"] = nov
        if nov["equivalent_to"]:
            if write:
                rec["status"] = self.registry.corroborate(nov["equivalent_to"], {**prov, "court": {k: rec[k] for k in ("worst_ratio", "n_admissible")}})
            return {**rec, "verdict": "equivalent", "law": nov["equivalent_to"]}
        if nov["f_new"] == 0 and nov["f_tighter"] == 0:
            return {**rec, "verdict": "redundant", "why": f"implied by {nov['implied_by']} everywhere it applies"}
        rec["verdict"] = "admitted"
        if write:
            lid = self.registry.admit(Path(claim_path), claim, {k: v for k, v in rec.items() if k not in ("claim",)}, prov)
            rec["law"] = lid
            for other in nov.get("dominates", []):
                self.registry.dominate(other, lid)
        return rec

    def _narrow(self, mod: Any, claim: dict, claim_path: Any, prov: dict, write: bool, samples: list, cx: tuple[dict, list]) -> dict | None:
        """A falsified claim may be true on a smaller domain the commons can already name. Candidates: every commons term
        the claim does not assume that is FALSE at the counterexample, ordered by how much of the claim's admissible
        sample it keeps; each is re-heard (full sampling and attack) as `claim + term`. The first that is not falsified
        and not vacuous is the narrowing; if that hearing admits it, it is written as a law (or corroborates one) with
        `narrowed_from` in its record. This is how a term introduced by one law repairs another law's statement."""
        chk, have = self.checkers(), set(claim.get("assumptions", []))
        s0, d0 = cx
        base = [(s, d) for s, d in samples if self._admissible(mod, claim, s, d)]
        cands = []
        for name, f in chk.items():
            if name in have or self._safe(f, s0, d0, default=True):
                continue
            keep = sum(bool(self._safe(f, s, d, default=False)) for s, d in base)
            if keep >= MIN_ADMISSIBLE:
                cands.append((keep, name))
        cands.sort(reverse=True)
        tried = []
        for keep, name in cands[: self.narrow_tries]:
            c2 = {**claim, "assumptions": list(claim.get("assumptions", [])) + [name], "narrowed_from": claim.get("name")}
            v = self._hear_bound(mod, c2, claim_path, {**prov, "narrowed_by": name}, write, narrow=False)
            tried.append({"term": name, "kept_share": round(keep / max(1, len(base)), 3), "verdict": v["verdict"], "worst_ratio": v.get("worst_ratio")})
            if v["verdict"] not in ("falsified", "vacuous", "interface"):
                return {"term": name, "verdict": v["verdict"], "law": v.get("law"), "worst_ratio": v.get("worst_ratio"), "tried": tried}
        return {"term": None, "tried": tried, "candidates": [n for _, n in cands]}

    @staticmethod
    def _halton(index: int, dim: int) -> np.ndarray:
        primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
        out = np.zeros(dim, dtype=float)
        for j in range(dim):
            b = primes[j % len(primes)]
            f, i, r = 1.0 / b, index + 1, 0.0
            while i > 0:
                r += f * (i % b)
                i //= b
                f /= b
            out[j] = r
        return out

    def _attack(self, mod: Any, claim: dict, setting: dict, design: Any) -> tuple[float, tuple[dict, Any]]:
        from scipy.optimize import minimize
        x0, decode = self.A.encode(setting, design, claim.get("setting_space", {}))
        x_init = np.asarray(x0, float)
        r0 = self._ratio(mod, claim, setting, design) if self._admissible(mod, claim, setting, design) else None
        best: list[Any] = [float(r0) if r0 is not None else -math.inf, (setting, design), x_init]
        if x_init.size == 0:
            return float(best[0]), best[1]

        def neg(x: np.ndarray) -> float:
            s, d = decode(x)
            if not self._admissible(mod, claim, s, d):
                return 0.0
            r = self._ratio(mod, claim, s, d)
            if r is None:
                return 0.0
            if r > best[0]:
                best[0], best[1], best[2] = float(r), (s, d), np.asarray(x, float).copy()
            return -float(r)

        # Phase A: Low-discrepancy Halton quasi-Monte-Carlo probes to escape flat valleys / local traps
        n_qmc = min(8, max(2, self.max_iter // 8))
        radii = (0.18, 0.55, 1.10)
        for k in range(n_qmc):
            u = 2.0 * self._halton(k + self.seed * 7, x_init.size) - 1.0
            neg(x_init + radii[k % len(radii)] * u)

        # Phase B1: Smooth finite-difference quasi-Newton L-BFGS-B ascent along differentiable ridges
        bfgs_iter = max(4, self.max_iter // 3)
        try:
            minimize(neg, best[2], method="L-BFGS-B", options={"maxiter": bfgs_iter, "eps": 1e-3, "ftol": 1e-7})
        except Exception:  # noqa: BLE001
            pass

        # Phase B2: Non-smooth Nelder-Mead simplex polish into admissibility boundaries and min/max kinks
        nm_iter = max(8, self.max_iter - bfgs_iter)
        try:
            minimize(neg, best[2], method="Nelder-Mead", options={"maxiter": nm_iter, "xatol": 1e-4, "fatol": 1e-7})
        except Exception:  # noqa: BLE001
            pass
        return float(best[0]), best[1]

    def _novelty(self, mod: Any, claim: dict, adm: list[tuple[dict, list]]) -> dict:
        """On the claim's admissible sample: share with no applicable commons law (new domain), share where the claim is
        strictly tighter than every applicable law, equivalence to one law, and laws the claim dominates."""
        laws = self._laws_on(claim["observable"])
        n = len(adm)
        none_apply, tighter, per_law = 0, 0, {lid: {"both": 0, "agree": 0, "claim_tighter": 0, "law_tighter": 0, "law_only": 0} for lid, _, _ in laws}
        claim_rhs = [self._safe(mod.rhs, s, d) for s, d in adm]
        for (s, d), cr in zip(adm, claim_rhs):
            applicable = []
            for lid, law, lm in laws:
                if self._admissible(lm, law, s, d):
                    lr = self._safe(lm.rhs, s, d)
                    if lr is not None and math.isfinite(float(lr)):
                        applicable.append((lid, float(lr)))
                        st = per_law[lid]; st["both"] += 1
                        scale = max(abs(float(cr)), abs(float(lr)), 1e-12)
                        if abs(float(cr) - float(lr)) <= EQUIV_TOL * scale:
                            st["agree"] += 1
                        elif float(cr) < float(lr):
                            st["claim_tighter"] += 1
                        else:
                            st["law_tighter"] += 1
            if not applicable:
                none_apply += 1
            elif float(cr) < min(r for _, r in applicable) * (1 - EQUIV_TOL) - 1e-12:
                tighter += 1
        # laws applying where the claim does not (domain comparison from the law's side, on the law's own sample)
        equivalent, implied_by, dominates = None, [], []
        for lid, law, lm in laws:
            st = per_law[lid]
            if st["both"] == 0:
                continue
            if st["both"] == n and st["agree"] == n:
                law_sample = self._sample(law, seed_offset=17)[: max(60, self.n_samples // 4)]
                law_adm = [(s, d) for s, d in law_sample if self._admissible(lm, law, s, d)]
                same_domain = sum(self._admissible(mod, claim, s, d) for s, d in law_adm) >= 0.98 * max(1, len(law_adm))
                if same_domain:
                    equivalent = lid
            if st["law_tighter"] + st["agree"] == st["both"] and st["both"] == n:
                implied_by.append(lid)
            if st["claim_tighter"] + st["agree"] == st["both"] and st["claim_tighter"] > 0:
                law_sample = self._sample(law, seed_offset=17)[: max(60, self.n_samples // 4)]
                law_adm = [(s, d) for s, d in law_sample if self._admissible(lm, law, s, d)]
                if law_adm and all(self._admissible(mod, claim, s, d) for s, d in law_adm):
                    dominates.append(lid)
        return {"f_new": round(none_apply / n, 3), "f_tighter": round(tighter / n, 3), "equivalent_to": equivalent,
                "implied_by": implied_by, "dominates": dominates,
                "vs": {lid: st for lid, st in per_law.items() if st["both"]}}

    def _hear_approx(self, mod: Any, claim: dict, claim_path: Any, prov: dict, write: bool) -> dict:
        rec: dict[str, Any] = {"claim": str(claim_path), "name": claim.get("name"), "kind": "approximation", "observable": claim["observable"]}
        missing = [f for f in ("applies", "approx", "err") if not callable(getattr(mod, f, None))]
        if missing:
            return {**rec, "verdict": "interface", "why": f"missing {missing}"}
        samples = self._sample(claim)
        worst, n_adm, worst_at = 0.0, 0, None
        for s, d in samples:
            if not self._admissible(mod, claim, s, d):
                continue
            x = self.A.grid(claim["observable"], s, d)
            exact = self._safe(self.A.quantity, claim["observable"], s, d, x)
            ap = self._safe(mod.approx, s, d, list(map(float, x)))
            er = self._safe(mod.err, s, d, list(map(float, x)))
            if exact is None or ap is None or er is None:
                continue
            n_adm += 1
            ex, ap, er = np.asarray(exact, float), np.asarray(ap, float), np.maximum(np.asarray(er, float), 1e-15)
            v = float(np.max(np.abs(ap - ex) / er))
            if v > worst:
                worst, worst_at = v, (s, d)
        rec.update(n_samples=len(samples), n_admissible=n_adm, worst_error_ratio=round(worst, 4))
        if n_adm < MIN_ADMISSIBLE:
            return {**rec, "verdict": "vacuous", "why": f"{n_adm} admissible samples"}
        if worst > 1 + TOL:
            return {**rec, "verdict": "falsified", "counterexample": {"setting": worst_at[0], "design": worst_at[1]}}
        rec["verdict"] = "admitted"
        if write:
            rec["law"] = self.registry.admit(Path(claim_path), claim, {k: v for k, v in rec.items() if k != "claim"}, prov)
        return rec

    # ---------- challenges ----------
    def challenge_with(self, mod: Any, claim: dict, prov: dict, *, write: bool = True) -> dict:
        target = claim.get("target")
        rec = {"claim": prov.get("claim"), "name": claim.get("name"), "kind": "counterexample", "target": target}
        if target not in self.registry.data["laws"]:
            return {**rec, "verdict": "interface", "why": f"unknown target law {target!r}"}
        law = self.registry.get(target)
        if law["status"] == "retired":
            return {**rec, "verdict": "redundant", "why": "target already retired"}
        return {**rec, **self.challenge(target, claim.get("setting", {}), claim.get("design", []), prov, write=write)}

    def challenge(self, lid: str, setting: dict, design: list, prov: dict | None = None, *, write: bool = True) -> dict:
        law, lm = self.registry.get(lid), self.law_module(lid)
        if not self._admissible(lm, law, setting, design):
            return {"verdict": "rejected", "why": "design/setting not admissible under the law's assumptions"}
        r = self._ratio(lm, law, setting, design)
        if r is None or r <= 1 + TOL:
            return {"verdict": "rejected", "why": f"1 + excess = {r} within the law", "ratio": r}
        out = {"verdict": "retired", "ratio": round(r, 5)}
        if write:
            out["flagged_dependents"] = self.registry.retire(lid, f"counterexample observable/rhs = {r:.4f}",
                                                             {"setting": setting, "design": design, "by": prov or {}})
        return out

    # ---------- anchors and coordinates ----------
    def record_attainment(self, setting: dict, design: Any, provenance: dict) -> list[dict]:
        """Independently compute observable and rhs across active applicable (k == 0) laws and advance s* when beaten."""
        d = design.get("layers", design.get("design", design)) if isinstance(design, dict) else design
        if not isinstance(d, (list, dict)) or not d:
            return []
        prov = dict(provenance or {})
        obs_cache: dict[str, float | None] = {}
        updates: list[dict] = []
        for law in self.registry.laws():
            if law.get("kind") not in ("bound", "sum_rule"):
                continue
            lid = law["id"]
            lm = self.law_module(lid)
            if not callable(getattr(lm, "rhs", None)) or not self._admissible(lm, law, setting, d):
                continue
            oname = law["observable"]
            if oname not in obs_cache:
                v = self._safe(self.A.observable, oname, setting, d)
                obs_cache[oname] = float(v) if (v is not None and not isinstance(v, bool) and math.isfinite(float(v))) else None
            obs = obs_cache[oname]
            rhs = self._safe(lm.rhs, setting, d)
            if obs is None or rhs is None or isinstance(rhs, bool) or not isinstance(rhs, (int, float)) or not math.isfinite(float(rhs)) or float(rhs) <= 0:
                continue
            ratio = obs / float(rhs)
            if 0.0 < ratio <= 1.0 + TOL:
                res = self.registry.update_frontier(lid, ratio, prov)
                if res["updated"]:
                    updates.append({**res, "observable": round(obs, 6), "rhs": round(float(rhs), 6), "ratio": round(ratio, 6)})
        return updates

    def anchor(self, spec: dict) -> dict:
        """Coordinates of a public task relative to the current commons laws.
        k    = fewest assumptions the task violates over laws on its observable (0: some commons law decides it)
        eta  = required / available under the TIGHTEST applicable anchor law (max over laws with k = 0 and a weight)"""
        try:
            tv = self.A.task_view(spec)
        except Exception as e:  # noqa: BLE001  (not a task the commons laws speak about, e.g. attribution)
            return {"observable": None, "k": None, "eta": None, "anchor": None, "s_star": None, "eta_frontier": None,
                    "why": f"task_view: {type(e).__name__}: {e}"}
        chk = self.checkers()
        names = {a for law in self.registry.laws(observable=tv["observable"]) for a in law["assumptions"]}
        holds = {a: (a in chk and all(self._safe(chk[a], tv["setting"], p, default=False) for p in tv["probes"])) for a in names}
        out = {"observable": tv["observable"], "required": tv["required"], "holds": holds, "per_law": {}}
        k_best, eta_best, anchor = math.inf, None, None
        for lid, law, lm in self._laws_on(tv["observable"]):
            viol = [a for a in law["assumptions"] if not holds.get(a, False)]
            ok_dom = all(self._safe(lm.applies, tv["setting"], [layer], default=False) for layer in tv["layers"]) if tv["layers"] else False
            if not ok_dom:
                viol = viol + ["<domain>"]
            k_best = min(k_best, len(viol))
            row: dict[str, Any] = {"violates": viol}
            if not viol and callable(getattr(lm, "weight", None)) and tv["required"] is not None:
                ws = [self._safe(lm.weight, tv["setting"], layer, default=None) for layer in tv["layers"]]
                ws = [float(w) for w in ws if w is not None]
                wmax = max(ws) if ws else 0.0
                eta = math.inf if wmax <= 0 else tv["required"] / (wmax * tv["d_allowed"])
                row["eta"] = eta
                if eta_best is None or eta > eta_best:
                    eta_best, anchor = eta, lid
            out["per_law"][lid] = row
        s_star = float(fr["s_star"]) if (anchor is not None and isinstance((fr := self.registry.get(anchor).get("frontier")), dict) and fr.get("s_star")) else None
        eta_fr = (eta_best / s_star) if (eta_best is not None and math.isfinite(eta_best) and s_star and s_star > 0) else None
        out.update(k=k_best if k_best != math.inf else None, eta=eta_best, anchor=anchor, s_star=s_star, eta_frontier=eta_fr)
        return out


# ------------------------------------------------------------------ CLI (local check) ------------------------------------------------------------------
def _main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Run the commons law court on a claim without writing anything (local check).")
    ap.add_argument("cmd", choices=["check", "anchor", "laws"])
    ap.add_argument("path", nargs="?", help="claim .py (check) or task spec .json (anchor)")
    ap.add_argument("--commons", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--samples", type=int, default=300)
    a = ap.parse_args()
    court = Court(a.commons, n_samples=a.samples, seed=12345)
    if a.cmd == "laws":
        print(json.dumps([{k: v[k] for k in ("id", "name", "kind", "observable", "assumptions", "status", "statement")} for v in court.registry.laws()], indent=1, ensure_ascii=False))
    elif a.cmd == "check":
        print(json.dumps(court.hear(a.path, {"side": "local"}, write=False), indent=1, ensure_ascii=False, default=str))
    else:
        print(json.dumps(court.anchor(json.loads(Path(a.path).read_text(encoding="utf-8"))), indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    _main()
