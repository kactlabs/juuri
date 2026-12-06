"""Lightweight ontology: classes, typed relations, subclasses, rules, constraints and disjoint classes.

Target profile: OWL 2 RL. Every construct here has a rule-based, in-memory
reading in OWL 2 RL, so the exported Turtle stays inside that profile.
"""

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

_SIMPLE_RULES = {"transitive", "symmetric"}
_PARAM_RULES = {"implies", "inverse"}
_SIMPLE_CONSTRAINTS = {"functional", "inverse_functional"}
_COUNT_CONSTRAINTS = {"min", "max"}
KEEP = object()  # default for `version` in rename_class / merge_classes / split_class: keep the current version


class SchemaError(ValueError):
    """Raised when a schema is malformed or a triple violates it."""


class SchemaViolation(SchemaError):
    """A triple that breaks the schema. Subclasses name the kind of problem.

    kind: as in the quarantine ("domain", "range", ...). reason: what is
    wrong. hint: how to fix it, or None. details: the names involved
    (relation, expected, actual, entity, ...). str() is the reason plus the hint.
    """

    kind = "violation"

    def __init__(self, reason: str, hint: Optional[str] = None, **details: object) -> None:
        self.reason = reason
        self.hint = hint
        self.details = details
        super().__init__(f"{reason}. Hint: {hint}" if hint else reason)


class UndeclaredRelationError(SchemaViolation):
    """The predicate is not a relation in the schema."""
    kind = "undeclared_relation"


class UndeclaredClassError(SchemaViolation):
    """A type is not a class in the schema."""
    kind = "undeclared_class"


class MissingTypeError(SchemaViolation):
    """An entity has no type, given or known."""
    kind = "missing_type"


class DomainError(SchemaViolation):
    """The subject's type does not fit the relation."""
    kind = "domain"


class RangeError(SchemaViolation):
    """The object's type does not fit the relation."""
    kind = "range"


class TypeConflictError(SchemaViolation):
    """The entity is already typed differently."""
    kind = "type_conflict"


class DisjointClassError(TypeConflictError):
    """The entity is already typed with a class disjoint from the new one."""
    kind = "disjoint"


VIOLATIONS = {c.kind: c for c in (UndeclaredRelationError, UndeclaredClassError, MissingTypeError,
                                  DomainError, RangeError, TypeConflictError, DisjointClassError)}


def _close(name: str, options: Iterable[str]) -> Optional[str]:
    from difflib import get_close_matches

    options = sorted(options)
    found = get_close_matches(name, options, n=1, cutoff=0.6)
    if not found:
        lower = {o.casefold(): o for o in options}
        found = [lower[name.casefold()]] if name.casefold() in lower else []
    return found[0] if found else None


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
    version: an optional label for this version of the ontology, e.g. "2024-06" or "v3".
        Every fact added under the schema records it. juuri does not order versions.
    modules: Module layers on top of the classes and relations given here (the
        base layer). The schema's attributes show the combined result, and
        `modules` keeps each layer so it can be removed again. See Module.
    """

    def __init__(
        self,
        classes: Iterable[str],
        relations: Mapping[str, Tuple[str, str]],
        rules: Optional[Mapping[str, str]] = None,
        subclasses: Optional[Mapping[str, str]] = None,
        constraints: Optional[Mapping[str, Union[str, Sequence[str]]]] = None,
        disjoint: Optional[Iterable[Sequence[str]]] = None,
        version: Optional[str] = None,
        modules: Optional[Sequence["Module"]] = None,
    ) -> None:
        if version is not None and (not isinstance(version, str) or not version.strip()):
            raise SchemaError("version must be a non-empty string or None")
        self.version = version
        layers = list(modules or ())
        for layer in layers:
            if not isinstance(layer, Module):
                raise SchemaError(f"modules must be Module objects, got {type(layer).__name__}")
        self.modules: Dict[str, "Module"] = {m.name: m for m in layers}
        self._base: Optional["Schema"] = None
        if layers:
            self._base = Schema(classes, relations, rules, subclasses, constraints, disjoint)
            classes, relations, rules, subclasses, constraints, disjoint = _combine(self._base, layers)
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
        """The schema as plain data (dicts and lists of strings), sorted so the output is stable.

        With modules, the top-level keys hold the base layer only and
        "modules" holds each module, in load order.
        """
        if self._base is not None:
            data = self._base.to_dict()
            data["version"] = self.version
            data["modules"] = [m.to_dict() for m in self.modules.values()]
            return data
        return {
            "classes": sorted(self.classes),
            "relations": {n: list(self.relations[n]) for n in sorted(self.relations)},
            "rules": {n: self.rules[n] for n in sorted(self.rules)},
            "subclasses": {n: self.subclasses[n] for n in sorted(self.subclasses)},
            "constraints": {n: list(self.constraints[n]) for n in sorted(self.constraints)},
            "disjoint": [list(p) for p in self.disjoint],
            "version": self.version,
            "modules": [],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Schema":
        """Rebuild a schema from to_dict() output. Raises SchemaError if the data is malformed."""
        if not isinstance(data, Mapping):
            raise SchemaError("schema data must be an object")
        unknown = set(data) - {"classes", "relations", "rules", "subclasses", "constraints", "disjoint", "version", "modules"}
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
        version = data.get("version")
        if version is not None and not isinstance(version, str):
            raise SchemaError("'version' must be a string or null")
        modules = data.get("modules", [])
        if not isinstance(modules, (list, tuple)):
            raise SchemaError("'modules' must be a list")
        return cls(
            strings(data.get("classes"), "classes"),
            {k: (v[0], v[1]) for k, v in relations.items()},
            string_map(data.get("rules", {}), "rules"),
            string_map(data.get("subclasses", {}), "subclasses"),
            {k: list(v) for k, v in constraints.items()},
            [tuple(p) for p in disjoint],
            version,
            [Module.from_dict(m) for m in modules],
        )

    # -- layering: each returns a new Schema and leaves this one unchanged --

    def _layer_args(self) -> tuple:
        base = self._base if self._base is not None else self
        return (base.classes, base.relations, base.rules, base.subclasses,
                {n: list(c) for n, c in base.constraints.items()}, base.disjoint)

    def with_module(self, module: "Module", version=KEEP) -> "Schema":
        """A copy with `module` added on top. A schema without modules becomes the base layer."""
        if not isinstance(module, Module):
            raise SchemaError("module must be a Module")
        if module.name in self.modules:
            raise SchemaError(f"module '{module.name}' is already loaded: remove it first to replace it")
        return Schema(*self._layer_args(), version=self.version if version is KEEP else version,
                      modules=list(self.modules.values()) + [module])

    def without_module(self, name: str, version=KEEP) -> "Schema":
        """A copy without module `name`. Raises SchemaError if it is not loaded or another module requires it."""
        if name not in self.modules:
            raise SchemaError(f"module '{name}' is not loaded")
        dependents = sorted(m.name for m in self.modules.values() if name in m.requires)
        if dependents:
            raise SchemaError(f"module '{name}' is required by {dependents}: remove those first")
        rest = [m for m in self.modules.values() if m.name != name]
        return Schema(*self._layer_args(), version=self.version if version is KEEP else version, modules=rest)

    def extend(
        self,
        classes: Iterable[str] = (),
        relations: Optional[Mapping[str, Tuple[str, str]]] = None,
        subclasses: Optional[Mapping[str, str]] = None,
        version=KEEP,
    ) -> "Schema":
        """A copy with new classes, relations and parent classes added. Nothing is removed.

        Without modules they are added to the schema itself. With modules
        they go into a module named "learned", created or replaced as
        needed, which requires the modules whose classes it uses.
        Raises SchemaError if a name already exists with a different meaning.
        """
        classes = set(classes)
        relations = dict(relations or {})
        subclasses = dict(subclasses or {})
        for name in classes:
            if name in self.classes:
                raise SchemaError(f"class '{name}' already exists")
        for name in relations:
            if name in self.relations:
                raise SchemaError(f"relation '{name}' already exists")
        for child in subclasses:
            if child not in classes:
                raise SchemaError(f"extend() can only give a parent to a class it adds, not '{child}'")
        new_version = self.version if version is KEEP else version
        if not self.modules:
            return Schema(self.classes | classes, {**self.relations, **relations}, self.rules,
                          {**self.subclasses, **subclasses}, {n: list(c) for n, c in self.constraints.items()},
                          self.disjoint, new_version)
        old = self.modules.get("learned")
        learned_classes = set(old.classes if old else ()) | classes
        learned_relations = {**(old.relations if old else {}), **relations}
        learned_subclasses = {**(old.subclasses if old else {}), **subclasses}
        used = {c for pair in learned_relations.values() for c in pair} | set(learned_subclasses.values())
        base = self._base.classes if self._base is not None else set()
        requires: List[str] = []
        for cls in sorted(used - learned_classes - base):
            for module in self.modules.values():  # the first module, in load order, that declares it
                if module.name != "learned" and cls in module.classes:
                    if module.name not in requires:
                        requires.append(module.name)
                    break
        module = Module("learned", learned_classes, learned_relations,
                        old.rules if old else None, learned_subclasses,
                        {n: list(c) for n, c in old.constraints.items()} if old else None,
                        old.disjoint if old else None, requires)
        start = self.without_module("learned") if old else self
        return start.with_module(module, new_version)

    def with_constraints(self, constraints: Mapping[str, Union[str, Sequence[str]]], version=KEEP) -> "Schema":
        """A copy with extra constraints on existing relations, added to the ones already there.

        Without modules they are added to the schema itself. With modules
        they go into a module named "shapes", created or replaced as needed,
        which requires the modules that declare those relations.
        """
        for rel in constraints:
            if rel not in self.relations:
                raise SchemaError(f"constraint for undeclared relation '{rel}'")
        new_version = self.version if version is KEEP else version
        if not self.modules:
            merged = {n: list(c) for n, c in self.constraints.items()}
            for rel, items in constraints.items():
                for item in [items] if isinstance(items, str) else items:
                    if item not in merged.setdefault(rel, []):
                        merged[rel].append(item)
            return Schema(self.classes, self.relations, self.rules, self.subclasses, merged, self.disjoint, new_version)
        old = self.modules.get("shapes")
        merged = {n: list(c) for n, c in (old.constraints.items() if old else ())}
        for rel, items in constraints.items():
            for item in [items] if isinstance(items, str) else items:
                if item not in merged.setdefault(rel, []):
                    merged[rel].append(item)
        base = self._base.relations if self._base is not None else {}
        requires: List[str] = []
        used = set(merged) | {i.split(":", 1)[1] for items in merged.values() for i in items if i.startswith("exclusive:")}
        for rel in sorted(used - set(base)):
            for module in self.modules.values():
                if module.name != "shapes" and rel in module.relations:
                    if module.name not in requires:
                        requires.append(module.name)
                    break
        module = Module("shapes", constraints=merged, requires=requires)
        start = self.without_module("shapes") if old else self
        return start.with_module(module, new_version)

    def to_shacl(self, path: Optional[str] = None, base: str = "http://example.org/juuri/") -> str:
        """The constraints as SHACL shapes (Turtle). See juuri.shacl."""
        from .shacl import to_shacl

        return to_shacl(self, path, base)

    def flatten(self) -> "Schema":
        """A copy with the same classes and relations and no module layers."""
        return Schema(self.classes, self.relations, self.rules, self.subclasses,
                      {n: list(c) for n, c in self.constraints.items()}, self.disjoint, self.version)

    def _no_modules(self, action: str) -> None:
        if self.modules:
            raise SchemaError(
                f"{action} cannot tell which layer to change in a schema built from modules "
                f"{sorted(self.modules)}: change the module itself, or call flatten() first"
            )

    # -- migration: each returns a new Schema and leaves this one unchanged --

    def rename_class(self, old: str, new: str, version=KEEP) -> "Schema":
        """A copy with class `old` called `new` everywhere. `new` must not exist yet."""
        self._no_modules("rename_class")
        if old not in self.classes:
            raise SchemaError(f"undeclared class '{old}'")
        if not isinstance(new, str) or not new.strip():
            raise SchemaError("new class name must be a non-empty string")
        if new in self.classes:
            raise SchemaError(f"class '{new}' already exists: use merge_classes() to combine classes")
        return self.merge_classes([old], new, version)

    def merge_classes(self, classes: Sequence[str], into: str, version=KEEP) -> "Schema":
        """A copy where every class in `classes` is replaced by `into`.

        `into` may be one of `classes`, another existing class, or a new name.
        Relations, subclasses and disjoint pairs are rewritten to use it.
        Raises SchemaError if the merged class would get two different parent
        classes, or if two of the merged classes are disjoint.
        """
        self._no_modules("merge_classes")
        if isinstance(classes, str) or not classes:
            raise SchemaError("classes must be a non-empty list of class names")
        for cls in classes:
            if cls not in self.classes:
                raise SchemaError(f"undeclared class '{cls}'")
        if not isinstance(into, str) or not into.strip():
            raise SchemaError("into must be a non-empty class name")
        mapping = {cls: into for cls in classes}

        def m(cls: str) -> str:
            return mapping.get(cls, cls)

        subclasses: Dict[str, str] = {}
        for child, parent in sorted(self.subclasses.items()):
            c, p = m(child), m(parent)
            if c == p:
                continue  # a merged class was the parent of another merged class
            if c in subclasses and subclasses[c] != p:
                raise SchemaError(f"merged class '{c}' would have two parent classes: '{subclasses[c]}' and '{p}'")
            subclasses[c] = p
        disjoint = []
        for a, b in self.disjoint:
            if m(a) == m(b):
                raise SchemaError(f"cannot merge disjoint classes '{a}' and '{b}'")
            disjoint.append((m(a), m(b)))
        return Schema(
            {m(c) for c in self.classes},
            {name: (m(d), m(r)) for name, (d, r) in self.relations.items()},
            dict(self.rules),
            subclasses,
            {name: list(items) for name, items in self.constraints.items()},
            disjoint,
            self.version if version is KEEP else version,
        )

    def split_class(self, old: str, into: Sequence[str], version=KEEP) -> "Schema":
        """A copy with new classes `into` added as subclasses of `old`.

        `old` stays as their parent, so every relation that accepts `old`
        accepts the new classes too and no stored fact breaks.
        """
        self._no_modules("split_class")
        if old not in self.classes:
            raise SchemaError(f"undeclared class '{old}'")
        if isinstance(into, str) or not into:
            raise SchemaError("into must be a non-empty list of new class names")
        for cls in into:
            if not isinstance(cls, str) or not cls.strip():
                raise SchemaError("new class names must be non-empty strings")
            if cls in self.classes:
                raise SchemaError(f"class '{cls}' already exists")
        if len(set(into)) != len(into):
            raise SchemaError("into lists a class more than once")
        subclasses = dict(self.subclasses)
        subclasses.update({cls: old for cls in into})
        return Schema(
            self.classes | set(into),
            dict(self.relations),
            dict(self.rules),
            subclasses,
            {name: list(items) for name, items in self.constraints.items()},
            self.disjoint,
            self.version if version is KEEP else version,
        )

    def descendants(self, cls: str) -> set:
        """`cls` and every class below it."""
        if cls not in self.classes:
            raise SchemaError(f"undeclared class '{cls}'")
        return {c for c in self.classes if self.is_a(c, cls)}

    def sub_relations(self, relation: str) -> set:
        """`relation` and every relation that implies it, directly or through other "implies" rules."""
        if relation not in self.relations:
            raise SchemaError(f"undeclared relation '{relation}'")
        found = {relation}
        for name in self.relations:
            seen, current = set(), name
            while current not in seen:
                seen.add(current)
                kind, _, arg = self.rules.get(current, "").partition(":")
                if kind != "implies":
                    break
                if arg == relation:
                    found.add(name)
                    break
                current = arg
        return found

    def is_a(self, cls: str, ancestor: str) -> bool:
        """True if cls equals ancestor or is a (transitive) subclass of it."""
        while True:
            if cls == ancestor:
                return True
            if cls not in self.subclasses:
                return False
            cls = self.subclasses[cls]

    def diagnose(self, subject_type: Optional[str], predicate: str, object_type: Optional[str]) -> Optional[Tuple[str, str]]:
        """None if the triple's relation and types are allowed, else (kind, reason).

        kind is "undeclared_relation", "missing_type", "undeclared_class",
        "domain" (wrong subject type) or "range" (wrong object type).
        """
        if predicate not in self.relations:
            return "undeclared_relation", f"undeclared relation '{predicate}'"
        domain, rng = self.relations[predicate]
        for label, kind, actual, expected in (
            ("subject", "domain", subject_type, domain),
            ("object", "range", object_type, rng),
        ):
            if actual is None:
                return "missing_type", f"{label} type is required for relation '{predicate}'"
            if actual not in self.classes:
                return "undeclared_class", f"undeclared class '{actual}'"
            if not self.is_a(actual, expected):
                return kind, f"{label} of '{predicate}' must be '{expected}', got '{actual}'"
        return None

    def check(self, subject_type: Optional[str], predicate: str, object_type: Optional[str],
              subject: Optional[str] = None, obj: Optional[str] = None) -> None:
        """Raise a SchemaViolation subclass unless the triple's relation and types are allowed.

        subject / obj: the entity names, used only to word the hint.
        """
        found = self.diagnose(subject_type, predicate, object_type)
        if found is not None:
            raise self.violation(found[0], found[1], subject_type, predicate, object_type, subject, obj)

    def violation(self, kind: str, reason: str, subject_type: Optional[str], predicate: str,
                  object_type: Optional[str], subject: Optional[str] = None, obj: Optional[str] = None) -> SchemaViolation:
        """The typed exception for a diagnose() result, with a fix hint. It is returned, not raised."""
        cls = VIOLATIONS.get(kind, SchemaViolation)
        details = {"relation": predicate, "subject_type": subject_type, "object_type": object_type,
                   "subject": subject, "object": obj}
        hint: Optional[str] = None
        if kind == "undeclared_relation":
            near = _close(predicate, self.relations)
            hint = (f"did you mean '{near}'?" if near else
                    "declare it in the schema or a module, or collect suggestions with ingest(learn=True)")
        elif kind == "undeclared_class":
            bad = object_type if subject_type in self.classes else subject_type
            near = _close(bad or "", self.classes)
            details["actual"] = bad
            hint = f"did you mean '{near}'?" if near else "declare the class, or accept_class() it"
        elif kind == "missing_type":
            hint = "pass subject_type / object_type the first time an entity appears"
        elif kind in ("domain", "range"):
            domain, rng = self.relations[predicate]
            expected, actual = (domain, subject_type) if kind == "domain" else (rng, object_type)
            details.update(expected=expected, actual=actual)
            hint = f"'{predicate}' takes {domain} -> {rng}"
            if (object_type is not None and subject_type is not None
                    and self.diagnose(object_type, predicate, subject_type) is None):
                hint += ". The subject and object look swapped: ingest(on_violation={'domain': 'swap'}) repairs this"
            elif actual is not None and actual in self.classes and self.is_a(expected, actual):
                hint += f". '{actual}' is more general than '{expected}': give the entity the type '{expected}' or a subclass of it"
            elif actual is not None and actual in self.classes:
                hint += f". Use '{expected}' or one of its subclasses, or make '{actual}' a subclass of '{expected}'"
        return cls(reason, hint, **details)


class Module:
    """One layer of an ontology: classes, relations, rules and constraints with a name.

    A module may use classes and relations from the base schema, from itself,
    and from the modules it `requires` (directly or through them), and nothing
    else, so removing a module can never break another one. It can only give
    a parent class to classes it declares itself. Declaring a class or
    relation that another layer also declares is allowed when the
    declarations agree: the class or relation stays while any layer still has it.

    The arguments are the same as Schema's. Constraints from several layers
    on one relation are combined.
    """

    def __init__(
        self,
        name: str,
        classes: Iterable[str] = (),
        relations: Optional[Mapping[str, Tuple[str, str]]] = None,
        rules: Optional[Mapping[str, str]] = None,
        subclasses: Optional[Mapping[str, str]] = None,
        constraints: Optional[Mapping[str, Union[str, Sequence[str]]]] = None,
        disjoint: Optional[Iterable[Sequence[str]]] = None,
        requires: Sequence[str] = (),
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise SchemaError("module name must be a non-empty string")
        self.name = name
        where = f"module '{name}'"
        if isinstance(classes, str):
            raise SchemaError(f"{where}: classes must be a list of names, not a string")
        self.classes = frozenset(classes)
        if not all(isinstance(c, str) and c for c in self.classes):
            raise SchemaError(f"{where}: class names must be non-empty strings")
        self.relations: Dict[str, Tuple[str, str]] = {}
        for rel, pair in (relations or {}).items():
            if not isinstance(rel, str) or not rel or isinstance(pair, str) or len(pair) != 2 \
                    or not all(isinstance(c, str) for c in pair):
                raise SchemaError(f"{where}: relations must map names to (domain, range)")
            self.relations[rel] = (pair[0], pair[1])
        for label, value in (("rules", rules), ("subclasses", subclasses)):
            if not all(isinstance(k, str) and isinstance(v, str) for k, v in (value or {}).items()):
                raise SchemaError(f"{where}: {label} must map names to strings")
        self.rules: Dict[str, str] = dict(rules or {})
        self.subclasses: Dict[str, str] = dict(subclasses or {})
        self.constraints: Dict[str, Tuple[str, ...]] = {}
        for rel, value in (constraints or {}).items():
            items = [value] if isinstance(value, str) else list(value)
            if not isinstance(rel, str) or not items or not all(isinstance(i, str) for i in items):
                raise SchemaError(f"{where}: constraints must map relation names to a constraint or a list of them")
            self.constraints[rel] = tuple(dict.fromkeys(items))
        pairs = []
        for pair in disjoint or ():
            if isinstance(pair, str) or len(pair) != 2 or not all(isinstance(c, str) for c in pair):
                raise SchemaError(f"{where}: disjoint entries must be pairs of class names")
            pairs.append(tuple(sorted(pair)))
        self.disjoint: Tuple[Tuple[str, str], ...] = tuple(sorted(set(pairs)))
        if isinstance(requires, str) or not all(isinstance(r, str) and r for r in requires):
            raise SchemaError(f"{where}: requires must be a list of module names")
        if name in requires:
            raise SchemaError(f"{where} cannot require itself")
        self.requires: Tuple[str, ...] = tuple(dict.fromkeys(requires))

    def __repr__(self) -> str:
        return f"Module({self.name!r}, {len(self.classes)} classes, {len(self.relations)} relations)"

    def to_dict(self) -> Dict[str, object]:
        """The module as plain data, sorted so the output is stable."""
        return {
            "name": self.name,
            "requires": list(self.requires),
            "classes": sorted(self.classes),
            "relations": {n: list(self.relations[n]) for n in sorted(self.relations)},
            "rules": {n: self.rules[n] for n in sorted(self.rules)},
            "subclasses": {n: self.subclasses[n] for n in sorted(self.subclasses)},
            "constraints": {n: list(self.constraints[n]) for n in sorted(self.constraints)},
            "disjoint": [list(p) for p in self.disjoint],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "Module":
        """Rebuild a module from to_dict() output. Raises SchemaError if the data is malformed."""
        if not isinstance(data, Mapping):
            raise SchemaError("module data must be an object")
        keys = {"name", "requires", "classes", "relations", "rules", "subclasses", "constraints", "disjoint"}
        unknown = set(data) - keys
        if unknown:
            raise SchemaError(f"unknown module keys: {sorted(unknown)}")
        for key, kind in (("classes", list), ("requires", list), ("disjoint", list),
                          ("relations", Mapping), ("rules", Mapping), ("subclasses", Mapping), ("constraints", Mapping)):
            if key in data and not isinstance(data[key], kind):
                raise SchemaError(f"module '{key}' has the wrong shape")
        try:
            return cls(
                data.get("name"), data.get("classes", []), data.get("relations", {}), data.get("rules", {}),
                data.get("subclasses", {}), data.get("constraints", {}), data.get("disjoint", []),
                data.get("requires", []),
            )
        except TypeError as exc:
            raise SchemaError(f"invalid module data: {exc}") from exc


def _combine(base: Schema, layers: Sequence[Module]) -> tuple:
    """Stack module layers on a base schema. Returns Schema arguments for the result.

    Raises SchemaError for duplicate or missing modules, require cycles, a
    module that uses something it does not declare or require, and layers
    that disagree about a relation, a rule or a parent class.
    """
    by_name: Dict[str, Module] = {}
    for layer in layers:
        if layer.name in by_name:
            raise SchemaError(f"module '{layer.name}' is listed twice")
        by_name[layer.name] = layer
    for layer in layers:
        for need in layer.requires:
            if need not in by_name:
                raise SchemaError(f"module '{layer.name}' requires module '{need}', which is not loaded")

    def reach(name: str, path: Tuple[str, ...] = ()) -> set:
        if name in path:
            raise SchemaError(f"modules require each other in a cycle: {' -> '.join(path + (name,))}")
        found = set()
        for need in by_name[name].requires:
            found |= {need} | reach(need, path + (name,))
        return found

    classes = set(base.classes)
    relations = dict(base.relations)
    rules = dict(base.rules)
    subclasses = dict(base.subclasses)
    constraints = {n: list(c) for n, c in base.constraints.items()}
    disjoint = list(base.disjoint)
    owner: Dict[Tuple[str, str], str] = {}
    for key in relations:
        owner[("relation", key)] = "the base schema"
    for key in rules:
        owner[("rule", key)] = "the base schema"
    for key in subclasses:
        owner[("parent", key)] = "the base schema"

    def agree(kind: str, key: str, store: Dict[str, object], value: object, layer: Module) -> None:
        if key in store and store[key] != value:
            raise SchemaError(
                f"{kind} of '{key}' is {store[key]!r} in {owner[(kind, key)]} but {value!r} in module '{layer.name}'"
            )
        store[key] = value
        owner.setdefault((kind, key), f"module '{layer.name}'")

    for layer in layers:
        needed = [by_name[n] for n in sorted(reach(layer.name))]
        known_classes = set(base.classes) | layer.classes
        known_relations = set(base.relations) | set(layer.relations)
        for other in needed:
            known_classes |= other.classes
            known_relations |= set(other.relations)
        where = f"module '{layer.name}'"
        for rel, (domain, rng) in layer.relations.items():
            for cls in (domain, rng):
                if cls not in known_classes:
                    raise SchemaError(f"{where}: relation '{rel}' uses class '{cls}', which the module neither declares nor requires")
        for child, parent in layer.subclasses.items():
            if child not in layer.classes:
                raise SchemaError(f"{where}: can only give a parent to classes it declares, not '{child}'")
            if parent not in known_classes:
                raise SchemaError(f"{where}: parent class '{parent}' is neither declared nor required")
        for pair in layer.disjoint:
            for cls in pair:
                if cls not in known_classes:
                    raise SchemaError(f"{where}: disjoint uses class '{cls}', which the module neither declares nor requires")
        for rel, rule in layer.rules.items():
            target = rule.partition(":")[2]
            for name in [rel] + ([target] if target else []):
                if name not in known_relations:
                    raise SchemaError(f"{where}: rule uses relation '{name}', which the module neither declares nor requires")
        for rel, items in layer.constraints.items():
            targets = [i.partition(":")[2] for i in items if i.startswith("exclusive:")]
            for name in [rel] + targets:
                if name not in known_relations:
                    raise SchemaError(f"{where}: constraint uses relation '{name}', which the module neither declares nor requires")

        classes |= layer.classes
        for rel, pair in layer.relations.items():
            agree("relation", rel, relations, pair, layer)
        for rel, rule in layer.rules.items():
            agree("rule", rel, rules, rule, layer)
        for child, parent in layer.subclasses.items():
            agree("parent", child, subclasses, parent, layer)
        for rel, items in layer.constraints.items():
            merged = constraints.setdefault(rel, [])
            merged.extend(i for i in items if i not in merged)
        disjoint.extend(layer.disjoint)
    return classes, relations, rules, subclasses, constraints, disjoint
