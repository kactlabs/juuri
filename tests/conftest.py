import json

import pytest

from juuri import Schema, TripleStore


@pytest.fixture
def schema():
    return Schema(
        classes=["Person", "Player", "Team", "Place"],
        relations={
            "PLAYS_FOR": ("Person", "Team"),
            "BORN_IN": ("Person", "Place"),
            "CAPTAINS": ("Person", "Team"),
            "PART_OF": ("Place", "Place"),
            "KNOWS": ("Person", "Person"),
        },
        rules={"PART_OF": "transitive", "KNOWS": "symmetric"},
        subclasses={"Player": "Person"},
        constraints={"BORN_IN": ["functional", "min:1"], "CAPTAINS": "max:1"},
        disjoint=[("Person", "Team")],
        version="v1",
    )


@pytest.fixture
def store(schema):
    return TripleStore(schema)


class FakeLLM:
    """Returns the same canned triples for every chunk."""

    def __init__(self, triples):
        self.raw = json.dumps(triples)
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.raw


def triple(s, p, o, st, ot, **extra):
    return {"subject": s, "predicate": p, "object": o, "subject_type": st, "object_type": ot, **extra}
