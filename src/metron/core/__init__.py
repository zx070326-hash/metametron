"""Core epistemological primitives, hashing, Codex utils, and Harbor v1.0 contracts (`metron.core`)."""

from metron.core.codex_utils import (
    DEFAULT_CODEX_BIN,
    default_codex_env,
    eval_rank_key,
    is_valid_physics_eval,
    parse_codex_jsonl_events,
    resolve_codex_bin,
)
from metron.core.digest import canonical_json, content_digest, files_digest, sha256_bytes
from metron.core.harbor import (
    BudgetedHarborOracle,
    HarborTaskSpec,
    extract_harbor_oracle_source,
    extract_harbor_verifier_source,
    harbor_report_to_candidate_record,
    load_harbor_task,
)
from metron.core.types import (
    CORE_F01_HANDOFF_DIGEST_MISMATCH,
    CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL,
    CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL,
    CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE,
    CORE_F05_ROBUSTNESS_COLLAPSE,
    CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT,
    FIDELITY_TIER_RANK,
    EvidenceSource,
    fidelity_tier_rank,
    utc_now_iso,
)

__all__ = [
    "BudgetedHarborOracle",
    "CORE_F01_HANDOFF_DIGEST_MISMATCH",
    "CORE_F02_DOMAIN_HARD_FEASIBILITY_FAIL",
    "CORE_F03_TIER0_AXIOM_OR_GRAD_FAIL",
    "CORE_F04_UNQUALIFIED_OR_OUT_OF_ENVELOPE",
    "CORE_F05_ROBUSTNESS_COLLAPSE",
    "CORE_F06_UNEXPLAINED_ORACLE_DISAGREEMENT",
    "DEFAULT_CODEX_BIN",
    "EvidenceSource",
    "FIDELITY_TIER_RANK",
    "HarborTaskSpec",
    "canonical_json",
    "content_digest",
    "default_codex_env",
    "eval_rank_key",
    "extract_harbor_oracle_source",
    "extract_harbor_verifier_source",
    "fidelity_tier_rank",
    "files_digest",
    "harbor_report_to_candidate_record",
    "is_valid_physics_eval",
    "load_harbor_task",
    "parse_codex_jsonl_events",
    "resolve_codex_bin",
    "sha256_bytes",
    "utc_now_iso",
]
