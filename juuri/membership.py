"""Temporal class membership: an entity belongs to a subclass of its type for a period.

The entity's type (TripleStore.type_of) never changes over time and is what
the schema checks. A membership adds a narrower class for a period, for
example a Player who was a Captain from 2013 to 2021. It is used by
classes_of(), is_member(), instances(), query "types" and retrieve(classes=...).
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Membership:
    """entity belongs to cls from valid_from to valid_to ("YYYY-MM-DD", both inclusive, None is open).

    source: where this came from, or None. remove_source() removes it with the source's facts.
    """

    cls: str
    valid_from: Optional[str] = None
    valid_to: Optional[str] = None
    source: Optional[str] = None

    def holds(self, day: Optional[str]) -> bool:
        """True if the membership covers `day`. With day=None, always True (at some time)."""
        if day is None:
            return True
        return (self.valid_from is None or self.valid_from <= day) and (self.valid_to is None or day <= self.valid_to)
