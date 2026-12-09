from edsnlp import registry

from .llm_doc_qualifier import LlmDocQualifier

create_component = registry.factory.register("eds.llm_doc_qualifier")(LlmDocQualifier)
