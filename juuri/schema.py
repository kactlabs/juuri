"""Lightweight ontology: classes, typed relations, subclasses, rules, constraints and disjoint classes.

Target profile: OWL 2 RL. Every construct here has a rule-based, in-memory
reading in OWL 2 RL, so the exported Turtle stays inside that profile.
"""

from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

_SIMPLE_RULES = {"transitive", "symmetric"}
_PARAM_RULES = {"implies", "inverse"}
_SIMPLE_CONSTRAINTS = {"functional", "inverse_functional"}
_COUNT_CONSTRAINTS = {"min", "max"}


class SchemaError(ValueError):
    """Raised when a schema is malformed or a triple violates it."""


class Schema:
    """Declares allowed classes and relations.

    relations: {name: (domain_class, range_class)}
    rules: {relation: "transitive" | "symmetric" | "implies:OTHER" | "inverse:OTHER"}
    subclasses: {child_class: parent_class}
    constraints: {relation: constraint or list of constraints}, used by
        TripleStore.conflicts() to find contradicting facts:
        "functional"          a subject has at most one object (BORN_IN)
        "inverse_functional"  an object has at most one subject (HEADQUARTERED_AT is not, FOUNDED_BY_ONLY is)
        "exclusive:OTHER"     the relation and OTHER cannot both hold between the same pair
        "min:N" / "max:N"     an entity of the relation's domain class has at least / at most N
                              distinct objects (N is a whole number >= 0)
    disjoint: pairs of classes that share no entities, e.g. [("Person", "Team")].
        A class and its subclasses count as the same side. A pair where one
        class is the same as or a subclass of the other is rejected.
    Constraints are checked on demand: conflicts() for the first three kinds,
    validate() for min/max. add() does not reject facts that break them.
    Cardinality is not checked on insert because min cannot be judged until
    the facts are in, and a max depends on the facts' validity dates.
    """

    def __init__(
        self,
        classes: Iterable[str],
        relations: Mapping[str, Tuple[str, str]],
        rules: Optional[Mapping[str, str]] = None,
        subclasses: Optional[Mapping[str, str]] = None,
        constraints: Optional[Mapping[str, Union[str, Sequence[str]]]] = None,
        disjoint: Optional[Iterable[Sequence[str]]] = None,
    ) -> None:
        self.classes = set(classes)
        self.relations: Dict[str, Tuple[str, str]] = dict(relations)
        self.rules: Dict[str, str] = dict(rules or {})
        self.subclasses: Dict[str, str] = dict(subclasses or {})
        self.constraints: Dict[str, Tuple[str, ...]] = {}
        self.disjoint: Tuple[Tuple[str, str], ...] = ()
        self._validate()
        self._validate_constraints(constraints or {})
        self._validate_disjoint(disjoint or ())

    def _validate_constraints(self, constraints: Mapping[str, Union[str, Sequence[str]]]) -> None:
        for name, value in constraints.items():
            if name not in self.relations:
                raise SchemaError(f"constraint for undeclared relation '{name}'")
            items = [value] if isinstance(value, str) else list(value)
            if not items:
                raise SchemaError(f"empty constraint list for relation '{name}'")
            for item in items:
                kind, _, arg = item.partition(":") if isinstance(item, str) else ("", "", "")
                if kind in _SIMPLE_CONSTRAINTS and not arg:
                    continue
                if kind == "exclusive" and arg in self.relations and arg != name:
                    continue
                if kind in _COUNT_CONSTRAINTS and arg.isascii() and arg.isdigit():
                    continue
                raise SchemaError(f"invalid constraint '{item}' for relation '{name}'")
            unique = tuple(dict.fromkeys(items))
            limits: Dict[str, set] = {"min": set(), "max": set()}
            for item in unique:
                kind, _, arg = item.partition(":")
                if kind in limits:
                    limits[kind].add(int(arg))
            if len(limits["min"]) > 1 or len(limits["max"]) > 1:
                raise SchemaError(f"more than one min or max constraint for relation '{name}'")
            if limits["min"] and limits["max"] and next(iter(limits["min"])) > next(iter(limits["max"])):
                raise SchemaError(f"min is above max for relation '{name}'")
            self.constraints[name] = unique

    def cardinality(self, relation: str) -> Tuple[Optional[int], Optional[int]]:
        """The (min, max) object count for a relation, None where unset."""
        bounds: Dict[str, Optional[int]] = {"min": None, "max": None}
        for item in self.constraints.get(relation, ()):
            kind, _, arg = item.partition(":")
            if kind in bounds:
                bounds[kind] = int(arg)
        return bounds["min"], bounds["max"]

    def _validate_disjoint(self, pairs: Iterable[Sequence[str]]) -> None:
        found = set()
        for pair in pairs:
            if isinstance(pair, str) or len(pair) != 2 or not all(isinstance(c, str) for c in pair):
                raise SchemaError(f"disjoint entry must be a pair of class names, got {pair!r}")
            a, b = pair
            for cls in (a, b):
                if cls not in self.classes:
                    raise SchemaError(f"disjoint references undeclared class '{cls}'")
            if self.is_a(a, b) or self.is_a(b, a):
                raise SchemaError(f"classes '{a}' and '{b}' cannot be disjoint: one is the same as or a subclass of the other")
            found.add(tuple(sorted((a, b))))
        self.disjoint = tuple(sorted(found))

    def are_disjoint(self, a: str, b: str) -> bool:
        """True if class a and class b, or any of their ancestors, are declared disjoint."""
        return any(
            (self.is_a(a, x) and self.is_a(b, y)) or (self.is_a(a, y) and self.is_a(b, x))
            for x, y in self.disjoint
        )

    def _validate(self) -> None:
        for child, parent in self.subclasses.items():
            for cls in (child, parent):
                if cls not in self.classes:
                    raise SchemaError(f"subclass references undeclared class '{cls}'")
            seen = {child}
            while parent in self.subclasses:
                parent = self.subclasses[parent]
                if parent in seen:
                    raise SchemaError(f"subclass cycle involving '{child}'")
                seen.add(parent)
        for name, (domain, rng) in self.relations.items():
            for cls in (domain, rng):
                if cls not in self.classes:
                    raise SchemaError(f"relation '{name}' references undeclared class '{cls}'")
        for name, rule in self.rules.items():
            if name not in self.relations:
                raise SchemaError(f"rule for undeclared relation '{name}'")
            kind, _, arg = rule.partition(":")
            if kind in _SIMPLE_RULES and not arg:
                continue
            if kind in _PARAM_RULES and arg in self.relations:
                continue
            raise SchemaError(f"invalid rule '{rule}' for relation '{name}'")

    def to_dict(self) -> Dict[str, object]:
        """The schema as plain data (dicts and lists of strings), sorted so the output is stable."""
        return {
            "classes": sorted(self.classes),
            "relations": {n: list(self.relations[n]) for n in sorted(self.relations)},
            "rules": {n: self.rules[n] for n in sorted(self.rules)},
            "subclasses": {n: self.subclasses[n] for n in sorted(self.subclasses)},
            "constraints": {n: list(self.constraints[n]) for n in sorted(self.constraints)},
            "disjoint": [list(p) for p in self.disjoint],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Schema":
        """Rebuild a schema from to_dict() output. Raises SchemaError if the data is malformed."""
        if not isinstance(data, Mapping):
            raise SchemaError("schema data must be an object")
        unknown = set(data) - {"classes", "relations", "rules", "subclasses", "constraints", "disjoint"}
        if unknown:
            raise SchemaError(f"unknown schema keys: {sorted(unknown)}")

        def strings(value: object, label: str) -> list:
            if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
                raise SchemaError(f"'{label}' must be a list of strings")
            return list(value)

        def string_map(value: object, label: str) -> Dict[str, str]:
            if not isinstance(value, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
                raise SchemaError(f"'{label}' must map names to strings")
            return dict(value)

        relations = data.get("relations")
        if not isinstance(relations, Mapping) or not all(
            isinstance(k, str) and isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, str) for x in v)
            for k, v in relations.items()
        ):
            raise SchemaError("'relations' must map names to [domain, range]")
        constraints = data.get("constraints", {})
        if not isinstance(constraints, Mapping) or not all(
            isinstance(k, str) and isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v)
            for k, v in constraints.items()
        ):
            raise SchemaError("'constraints' must map relation names to lists of strings")
        disjoint = data.get("disjoint", [])
        if not isinstance(disjoint, (list, tuple)) or not all(
            isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(c, str) for c in p) for p in disjoint
        ):
            raise SchemaError("'disjoint' must be a list of [class, class] pairs")
        return cls(
            strings(data.get("classes"), "classes"),
            {k: (v[0], v[1]) for k, v in relations.items()},
            string_map(data.get("rules", {}), "rules"),
            string_map(data.get("subclasses", {}), "subclasses"),
            {k: list(v) for k, v in constraints.items()},
            [tuple(p) for p in disjoint],
        )

    def is_a(self, cls: str, ancestor: str) -> bool:
        """True if cls equals ancestor or is a (transitive) subclass of it."""
        while True:
            if cls == ancestor:
                return True
            if cls not in self.subclasses:
                return False
            cls = self.subclasses[cls]

    def check(self, subject_type: Optional[str], predicate: str, object_type: Optional[str]) -> None:
        """Raise SchemaError unless the triple's relation and types are allowed."""
        if predicate not in self.relations:
            raise SchemaError(f"undeclared relation '{predicate}'")
        domain, rng = self.relations[predicate]
        for label, actual, expected in (
            ("subject", subject_type, domain),
            ("object", object_type, rng),
        ):
            if actual is None:
                raise SchemaError(f"{label} type is required for relation '{predicate}'")
            if actual not in self.classes:
                raise SchemaError(f"undeclared class '{actual}'")
            if not self.is_a(actual, expected):
                raise SchemaError(
                    f"{label} of '{predicate}' must be '{expected}', got '{actual}'"
                )
