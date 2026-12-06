from .community import Community, Summary
from .conflicts import Conflict, ConflictReport
from .evaluate import CaseResult, EvalCase, Evaluation
from .extract import ExtractionError
from .llm import LLMError, OllamaEmbedder, OllamaLLM
from .ontology import OntologyError, OntologyImport, import_turtle
from .ontology import OntologyError, OntologyImport, import_turtle
from .paths import Chain
from .persist import PersistenceError
from .provenance import Provenance
from .learn import Suggestion
from .quarantine import Quarantined
from .query import QueryError, QueryResult, Row
from .resolve import MergeCandidate
from .retrieve import Fact, Hit, Hits
from .core import CORE
from .schema import Module, Schema, SchemaError
from .store import ModuleUnload, TripleStore
from .validate import ValidationReport, Violation
from .verify import Claim, Verification

__version__ = "0.4.0"

__all__ = [
    "CORE", "CaseResult", "Chain", "Claim", "Community", "Conflict", "ConflictReport", "EvalCase", "Evaluation", "ExtractionError", "Fact", "Hit", "Hits", "LLMError", "MergeCandidate", "Module", "ModuleUnload", "OllamaEmbedder", "OllamaLLM",
    "OntologyError", "OntologyImport",     "OntologyError", "OntologyImport", "PersistenceError", "Provenance", "Quarantined", "QueryError", "QueryResult", "Row", "Schema", "SchemaError", "Suggestion", "Summary", "TripleStore", "ValidationReport", "Verification", "Violation", "import_turtle",
]
