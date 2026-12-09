import pytest


@pytest.fixture(autouse=True)
def llm_service_url(monkeypatch):
    # The LLM components and runners of these tests call the default service, which
    # the mock of `mock_llm_service.py` checks
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8080/v1")
