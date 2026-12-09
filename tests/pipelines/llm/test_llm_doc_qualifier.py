from typing import Optional

import pytest

pytest.importorskip("openai")

from mock_llm_service import mock_llm_service
from pydantic import BaseModel
from spacy.tokens import Doc

import edsnlp
import edsnlp.pipes as eds

PROMPT = """\
Predict JSON attributes for the full document.
Return keys `doc_label` and `confidence`.
"""


class DocQualifierSchema(BaseModel):
    doc_label: str
    confidence: Optional[float] = None


def assert_response_schema(response_format):
    assert response_format["type"] == "json_schema"
    payload = response_format["json_schema"]
    assert payload["name"]
    schema = payload["schema"]
    assert schema.get("type") == "object"
    assert schema.get("additionalProperties") is False
    props = schema.get("properties", {})
    assert "doc_label" in props
    assert "confidence" in props


def test_llm_doc_qualifier_sets_doc_attributes():
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        eds.llm_doc_qualifier(
            model="my-custom-model",
            prompt=PROMPT,
            output_schema=DocQualifierSchema,
        )
    )

    doc = nlp.make_doc("Hospitalisation pour pneumonie grave.")

    def responder(*, messages, response_format, **_):
        assert_response_schema(response_format)
        assert messages[-1]["content"] == doc.text
        return '{"doc_label": "include", "confidence": 0.91}'

    with mock_llm_service(responder=responder):
        doc = nlp(doc)

    assert doc._.doc_label == "include"
    assert doc._.confidence == 0.91


def test_llm_doc_qualifier_async_multiple_docs():
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        eds.llm_doc_qualifier(
            model="my-custom-model",
            prompt=PROMPT,
            output_schema=DocQualifierSchema,
            max_concurrent_requests=2,
        )
    )

    docs = [
        nlp.make_doc("Le patient sort à domicile."),
        nlp.make_doc("Admission en réanimation."),
        nlp.make_doc("Consultation simple."),
    ]

    def responder(*, messages, response_format, **_):
        assert_response_schema(response_format)
        content = messages[-1]["content"]
        if "réanimation" in content:
            return '{"doc_label": "critical", "confidence": 0.99}'
        if "Consultation" in content:
            return '{"doc_label": "routine", "confidence": 0.72}'
        return '{"doc_label": "standard", "confidence": 0.8}'

    with mock_llm_service(responder=responder):
        processed = list(nlp.pipe(docs))

    assert [doc.text for doc in processed] == [doc.text for doc in docs]
    assert [(doc._.doc_label, doc._.confidence) for doc in processed] == [
        ("standard", 0.8),
        ("critical", 0.99),
        ("routine", 0.72),
    ]


def test_llm_doc_qualifier_without_schema_parses_json():
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        eds.llm_doc_qualifier(
            model="my-custom-model",
            prompt="Classify the full document.",
            attributes=["priority", "reason"],
        )
    )

    doc = nlp.make_doc("Transfert urgent au bloc opératoire.")

    def responder(*, messages, response_format=None, **_):
        assert response_format is None
        assert messages[-1]["content"] == doc.text
        return '```json\n{"priority": "high", "reason": "urgent transfer"}\n```'

    with mock_llm_service(responder=responder):
        doc = nlp(doc)

    assert doc._.priority == "high"
    assert doc._.reason == "urgent transfer"


def test_llm_doc_qualifier_examples_are_serialized():
    if not Doc.has_extension("doc_label"):
        Doc.set_extension("doc_label", default=None)
    if not Doc.has_extension("confidence"):
        Doc.set_extension("confidence", default=None)

    nlp = edsnlp.blank("eds")
    example = nlp.make_doc("Exemple de pneumonie sévère.")
    example._.doc_label = "include"
    example._.confidence = 1.0
    other_example = nlp.make_doc("Exemple de consultation simple.")
    other_example._.doc_label = "exclude"
    other_example._.confidence = 0.9

    nlp.add_pipe(
        eds.llm_doc_qualifier(
            model="my-custom-model",
            prompt=PROMPT,
            output_schema=DocQualifierSchema,
            examples=[example, other_example],
            use_retriever=False,
        )
    )

    doc = nlp.make_doc("Pneumonie documentée.")

    def responder(*, messages, response_format, **_):
        assert_response_schema(response_format)
        assert messages[1] == {"role": "user", "content": example.text}
        assert messages[2] == {
            "role": "assistant",
            "content": '{"doc_label":"include","confidence":1.0}',
        }
        assert messages[3] == {"role": "user", "content": other_example.text}
        assert messages[4] == {
            "role": "assistant",
            "content": '{"doc_label":"exclude","confidence":0.9}',
        }
        return '{"doc_label": "include", "confidence": 0.88}'

    with mock_llm_service(responder=responder):
        doc = nlp(doc)

    assert doc._.doc_label == "include"
    assert doc._.confidence == 0.88


def test_llm_doc_qualifier_warns_on_response_outside_the_schema():
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        eds.llm_doc_qualifier(
            model="my-custom-model",
            prompt=PROMPT,
            output_schema=DocQualifierSchema,
            on_error="warn",
        )
    )

    def responder(**_):
        return '{"confidence": "high"}'

    with mock_llm_service(responder=responder):
        with pytest.warns(UserWarning, match="output schema"):
            doc = nlp(nlp.make_doc("Consultation simple."))

    assert doc._.doc_label is None
    assert doc._.confidence is None


def test_llm_doc_qualifier_sets_lists_with_several_samples():
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        eds.llm_doc_qualifier(
            model="my-custom-model",
            prompt=PROMPT,
            output_schema=DocQualifierSchema,
            api_kwargs={"n": 3},
            on_error="warn",
        )
    )

    def responder(*, n, **_):
        assert n == 3
        contents = ['{"doc_label": "include"}', '{"doc_label": "exclude"}', "{"]
        return {"choices": [{"message": {"content": c}} for c in contents]}

    with mock_llm_service(responder=responder):
        doc = nlp("Hospitalisation pour pneumonie grave.")

    assert doc._.doc_label == ["include", "exclude", None]
