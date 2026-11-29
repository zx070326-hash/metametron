"""Resolve explicit lattice node tables without inventing geometry or changing IDs.

Call resolve_lattice_model(task_data) before accessing ['nodes']. For multiple
models, supply a tuple path, e.g. ('payload', 'model'). The returned mapping
owns the nodes and preserves its associated connectivity.
"""
import json
from collections.abc import Mapping


class LatticeSchemaError(ValueError):
    """Missing, malformed, or ambiguous lattice data."""


def _valid_nodes(value):
    return isinstance(value, (Mapping, list, tuple)) and len(value) > 0


def resolve_lattice_model(document, path=None):
    """Find exactly one mapping with a nonempty explicit nodes table.

    An explicit path selects among multiple models. No coordinate aliases,
    implicit geometry, or connectivity changes are inferred. Missing geometry
    raises a diagnostic error; this helper cannot reconstruct absent nodes.
    """
    root = json.loads(document) if isinstance(document, (str, bytes, bytearray)) else document
    if path is not None:
        if not isinstance(path, (tuple, list)):
            raise LatticeSchemaError('path must be a tuple/list of keys or indices')
        current = root
        try:
            for key in path:
                current = current[key]
        except (KeyError, IndexError, TypeError) as exc:
            raise LatticeSchemaError('Explicit lattice path does not exist') from exc
        if not isinstance(current, Mapping) or not _valid_nodes(current.get('nodes')):
            raise LatticeSchemaError('Selected model needs a nonempty nodes mapping or sequence')
        return current
    candidates, visited = [], set()
    stack = [((), root)]
    while stack:
        location, value = stack.pop()
        if not isinstance(value, (Mapping, list, tuple)) or id(value) in visited:
            continue
        visited.add(id(value))
        if isinstance(value, Mapping):
            if _valid_nodes(value.get('nodes')):
                candidates.append((location, value))
            children = ((key, item) for key, item in value.items() if key != 'nodes')
        else:
            children = enumerate(value)
        stack.extend((location + (key,), item) for key, item in children)
    if len(candidates) == 1:
        return candidates[0][1]
    if not candidates:
        raise LatticeSchemaError('No explicit nonempty nodes table found; inspect task schema or supply geometry')
    raise LatticeSchemaError('Multiple lattice models found at %r; provide an explicit path' %
                             [location for location, _ in candidates])


def require_nodes(document, path=None):
    """Return the original node table with IDs and ordering unchanged."""
    return resolve_lattice_model(document, path)['nodes']


def self_test():
    nodes = {'n0': [0, 0], 'n1': [1, 0]}
    model = {'nodes': nodes, 'edges': [('n0', 'n1')]}
    wrapped = {'payload': {'model': model}}
    assert resolve_lattice_model(wrapped) is model
    assert require_nodes(wrapped) is nodes
    assert require_nodes(json.dumps(wrapped)) == nodes
    multiple = {'designs': [model, {'nodes': [[0, 1]]}]}
    assert resolve_lattice_model(multiple, ('designs', 0)) is model
    cycle = {'model': model}
    cycle['self'] = cycle
    assert resolve_lattice_model(cycle) is model
    for invalid in ({}, {'nodes': []}, {'nodes': 3}, multiple):
        try:
            resolve_lattice_model(invalid)
        except LatticeSchemaError:
            pass
        else:
            raise AssertionError('Missing, invalid, or ambiguous nodes accepted')
    try:
        resolve_lattice_model(wrapped, ('missing',))
    except LatticeSchemaError:
        pass
    else:
        raise AssertionError('Invalid explicit path accepted')
