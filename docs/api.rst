API reference
=============

Store
-----

.. autoclass:: juuri.TripleStore
   :members:
   :undoc-members:

Schema and ontology
-------------------

.. autoclass:: juuri.Schema
   :members:

.. autoclass:: juuri.Module
   :members:

.. autodata:: juuri.CORE

.. autoclass:: juuri.Ontology
   :members:

.. autoclass:: juuri.Class

.. autoclass:: juuri.Relation

.. autoclass:: juuri.SchemaBuilder
   :members:

.. autofunction:: juuri.import_turtle

.. autofunction:: juuri.import_shacl

Errors
------

.. autoexception:: juuri.SchemaError
.. autoexception:: juuri.SchemaViolation
.. autoexception:: juuri.UndeclaredRelationError
.. autoexception:: juuri.UndeclaredClassError
.. autoexception:: juuri.MissingTypeError
.. autoexception:: juuri.DomainError
.. autoexception:: juuri.RangeError
.. autoexception:: juuri.TypeConflictError
.. autoexception:: juuri.DisjointClassError
.. autoexception:: juuri.OntologyError
.. autoexception:: juuri.SparqlError
.. autoexception:: juuri.ExtractionError
.. autoexception:: juuri.LLMError
.. autoexception:: juuri.PersistenceError

Backends
--------

.. autoclass:: juuri.OllamaLLM
   :members:

.. autoclass:: juuri.OllamaEmbedder
   :members:

Results
-------

.. autoclass:: juuri.Hits
   :members:

.. autoclass:: juuri.Hit

.. autoclass:: juuri.Fact

.. autoclass:: juuri.QueryResult
   :members:

.. autoclass:: juuri.Explanation
   :members:

.. autoclass:: juuri.Provenance

.. autoclass:: juuri.Quarantined
   :members:

.. autoclass:: juuri.Suggestion

.. autoclass:: juuri.ValidationReport
   :members:

.. autoclass:: juuri.Violation
   :members:

.. autoclass:: juuri.Conflict

.. autoclass:: juuri.ConflictReport
   :members:

.. autoclass:: juuri.Verification
   :members:

.. autoclass:: juuri.Claim
   :members:
