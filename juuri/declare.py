"""Two ways to declare an ontology in Python. Both build an ordinary Schema or Module.

Builder, for code that generates an ontology:

    schema = (jr.SchemaBuilder(version="v1")
              .cls("Person").cls("Player", parent="Person").cls("Team", disjoint_with=["Person"])
              .relation("PLAYED_FOR", "Player", "Team", max=3)
              .relation("CAPTAINED", "Player", "Team", implies="LED")
              .relation("LED", "Person", "Team")
              .build())

Classes, for an ontology written by hand. A nested class is an ontology
class, its Python base class is its parent, and a Relation attribute is a
relation named after the attribute:

    class Cricket(jr.Ontology):
        version = "v1"

        class Person(jr.Class): pass
        class Player(Person): pass
        class Team(jr.Class):
            disjoint_with = ["Person"]

        PLAYED_FOR = jr.Relation(Player, Team, max=3)
        LED = jr.Relation(Person, Team)
        CAPTAINED = jr.Relation(Player, Team, implies=LED)

    schema = Cricket.schema()
    module = Cricket.module("cricket", requires=["core"])

Classes and relations from other layers (for a module) are given as names.
"""

from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .schema import Module, Schema, SchemaError


class SchemaBuilder:
    """Collect classes and relations step by step, then build() a Schema or module() a Module.

    Every method returns the builder, so calls chain. Declaring the same name
    twice raises SchemaError at once. Everything else (undeclared classes,
    cycles, bad constraints) is checked by Schema when you build.
    """

    def __init__(self, version: Optional[str] = None) -> None:
        self.version = version
        self._classes: List[str] = []
        self._parents: Dict[str, str] = {}
        self._relations: Dict[str, Tuple[str, str]] = {}
        self._rules: Dict[str, str] = {}
        self._constraints: Dict[str, List[str]] = {}
        self._disjoint: List[Tuple[str, str]] = []

    def cls(self, name: str, parent: Optional[str] = None, disjoint_with: Sequence[str] = ()) -> "SchemaBuilder":
        """Declare a class, optionally under `parent` and disjoint with other classes."""
        if not isinstance(name, str) or not name:
            raise SchemaError("class name must be a non-empty string")
        if name in self._classes:
            raise SchemaError(f"class '{name}' is declared twice")
        self._classes.append(name)
        if parent is not None:
            self._parents[name] = parent
        if isinstance(disjoint_with, str):
            disjoint_with = [disjoint_with]
        self._disjoint.extend((name, other) for other in disjoint_with)
        return self

    def relation(
        self,
        name: str,
        domain: str,
        range: str,
        *,
        transitive: bool = False,
        symmetric: bool = False,
        inverse: Optional[str] = None,
        implies: Optional[str] = None,
        functional: bool = False,
        inverse_functional: bool = False,
        exclusive: Sequence[str] = (),
        min: Optional[int] = None,
        max: Optional[int] = None,
    ) -> "SchemaBuilder":
        """Declare a relation with its domain and range, at most one rule, and any constraints."""
        if not isinstance(name, str) or not name:
            raise SchemaError("relation name must be a non-empty string")
        if name in self._relations:
            raise SchemaError(f"relation '{name}' is declared twice")
        self._relations[name] = (domain, range)
        rules = ["transitive"] * transitive + ["symmetric"] * symmetric
        rules += [f"inverse:{inverse}"] if inverse is not None else []
        rules += [f"implies:{implies}"] if implies is not None else []
        if len(rules) > 1:
            raise SchemaError(f"relation '{name}' has several rules {rules}: juuri allows one rule per relation")
        if rules:
            self._rules[name] = rules[0]
        items = ["functional"] * functional + ["inverse_functional"] * inverse_functional
        items += [f"exclusive:{other}" for other in ([exclusive] if isinstance(exclusive, str) else exclusive)]
        items += [f"min:{min}"] if min is not None else []
        items += [f"max:{max}"] if max is not None else []
        if items:
            self._constraints[name] = items
        return self

    def disjoint(self, *classes: str) -> "SchemaBuilder":
        """Declare classes pairwise disjoint."""
        if len(classes) < 2:
            raise SchemaError("disjoint needs at least two classes")
        self._disjoint.extend((a, b) for i, a in enumerate(classes) for b in classes[i + 1:])
        return self

    def build(self, modules: Optional[Sequence[Module]] = None) -> Schema:
        """The Schema. modules: layers to put on top of it, as in Schema(modules=...)."""
        return Schema(self._classes, self._relations, self._rules, self._parents,
                      self._constraints, self._disjoint, self.version, modules)

    def module(self, name: str, requires: Sequence[str] = ()) -> Module:
        """The same declarations as a Module. Classes from required modules may be named but not declared."""
        return Module(name, self._classes, self._relations, self._rules, self._parents,
                      self._constraints, self._disjoint, requires)


class Class:
    """Base for ontology classes declared inside an Ontology. Subclass it, or another one, to set the parent.

    disjoint_with: names (or Class subclasses) this class shares no entities with.
    label: the class name in the schema, if not the Python class name.
    parent: the name of a parent class from another layer (e.g. "Agent" from
        jr.CORE), for a class whose Python base is jr.Class.
    """

    disjoint_with: Sequence[Union[str, type]] = ()
    label: Optional[str] = None
    parent: Optional[str] = None


ClassRef = Union[str, type]


class Relation:
    """A relation declared inside an Ontology. Its name is the attribute it is assigned to.

    domain / range: Class subclasses, or names of classes from other layers.
    inverse / implies / exclusive: another Relation of the same ontology, or a name.
    The other keywords are as in SchemaBuilder.relation().
    """

    def __init__(self, domain: ClassRef, range: ClassRef, *, transitive: bool = False, symmetric: bool = False,
                 inverse=None, implies=None, functional: bool = False, inverse_functional: bool = False,
                 exclusive: Sequence = (), min: Optional[int] = None, max: Optional[int] = None) -> None:
        self.domain, self.range = domain, range
        self.options = dict(transitive=transitive, symmetric=symmetric, inverse=inverse, implies=implies,
                            functional=functional, inverse_functional=inverse_functional,
                            exclusive=exclusive, min=min, max=max)


def _class_name(ref: ClassRef) -> str:
    if isinstance(ref, str):
        return ref
    if isinstance(ref, type) and issubclass(ref, Class) and ref is not Class:
        return ref.label or ref.__name__
    raise SchemaError(f"expected a class name or a jr.Class subclass, got {ref!r}")


class Ontology:
    """Declare an ontology as a Python class. See the module docs for an example.

    version: the schema version. Ontologies can extend each other by
    inheritance: the declarations of base ontologies come first.
    """

    version: Optional[str] = None

    @classmethod
    def builder(cls) -> SchemaBuilder:
        """A SchemaBuilder holding this ontology's declarations."""
        classes: List[type] = []
        relations: Dict[str, Relation] = {}
        for owner in reversed(cls.__mro__):
            if not (isinstance(owner, type) and issubclass(owner, Ontology)):
                continue
            for attr, value in vars(owner).items():
                if isinstance(value, type) and issubclass(value, Class) and value is not Class and value not in classes:
                    classes.append(value)
                elif isinstance(value, Relation):
                    relations[attr] = value
        names = {id(rel): attr for attr, rel in relations.items()}

        def rel_name(ref) -> Optional[str]:
            if ref is None or isinstance(ref, str):
                return ref
            if isinstance(ref, Relation) and id(ref) in names:
                return names[id(ref)]
            raise SchemaError(f"expected a relation name or a Relation of this ontology, got {ref!r}")

        builder = SchemaBuilder(cls.version)
        for klass in classes:
            parents = [_class_name(b) for b in klass.__bases__ if issubclass(b, Class) and b is not Class]
            named = vars(klass).get("parent")
            if named is not None:
                parents.append(_class_name(named))
            if len(parents) > 1:
                raise SchemaError(f"class '{_class_name(klass)}' has several parents {parents}: juuri allows one")
            builder.cls(_class_name(klass), parents[0] if parents else None,
                        [_class_name(d) for d in vars(klass).get("disjoint_with", ())])
        for attr, rel in relations.items():
            options = dict(rel.options)
            options["inverse"] = rel_name(options["inverse"])
            options["implies"] = rel_name(options["implies"])
            exclusive = options["exclusive"]
            options["exclusive"] = [rel_name(e) for e in ([exclusive] if isinstance(exclusive, (str, Relation)) else exclusive)]
            builder.relation(attr, _class_name(rel.domain), _class_name(rel.range), **options)
        return builder

    @classmethod
    def schema(cls, modules: Optional[Sequence[Module]] = None) -> Schema:
        """The ontology as a Schema."""
        return cls.builder().build(modules)

    @classmethod
    def module(cls, name: Optional[str] = None, requires: Sequence[str] = ()) -> Module:
        """The ontology as a Module, named after the class unless `name` is given."""
        return cls.builder().module(name or cls.__name__, requires)
