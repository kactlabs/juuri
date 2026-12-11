"""The minimal core ontology juuri ships. Opt-in: nothing uses it unless you load it.

Four classes, with Entity at the top:

  Entity      anything the graph talks about
  Agent       something that acts: a person, team, company or program
  Event       something that happens: a match, an incident, a release
  Document    a text the facts come from or refer to

Agent, Event and Document are subclasses of Entity and disjoint from each
other. Your own modules hang their classes under these, for example
subclasses={"Player": "Agent"} with requires=["core"].
"""

from .schema import Module

CORE = Module(
    "core",
    classes=["Entity", "Agent", "Event", "Document"],
    subclasses={"Agent": "Entity", "Event": "Entity", "Document": "Entity"},
    relations={
        "PARTICIPATED_IN": ("Agent", "Event"),
        "AUTHORED_BY": ("Document", "Agent"),
        "MENTIONS": ("Document", "Entity"),
    },
    disjoint=[("Agent", "Event"), ("Agent", "Document"), ("Event", "Document")],
)
