import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

import edsnlp
import edsnlp.pipes as eds


def call(url, body=None, token=None):
    """
    Call the server and return the status code, the JSON body and the headers of
    its answer
    """
    request = urllib.request.Request(
        url, data=None if body is None else json.dumps(body).encode()
    )
    if token is not None:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.load(response), response.headers
    except urllib.error.HTTPError as error:
        return error.code, json.load(error), error.headers


@pytest.mark.parametrize(
    "workers", [[], ["--num_cpu_workers", "1"]], ids=["thread", "worker"]
)
def test_serve(tmp_path, workers):
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(eds.matcher(terms={"covid": ["covid"]}))
    nlp.to_disk(tmp_path / "covid")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "edsnlp.serve"]
    command += ["--pipeline", str(tmp_path / "covid"), "--output_converter", "ents"]
    command += ["--host", "127.0.0.1", "--port", str(port), *workers]
    env = {
        **os.environ,
        "EDSNLP_SERVE_TOKEN": "test-token",
        "EDSNLP_SERVE_VERSION": "1.2.3",
    }
    server = subprocess.Popen(command, env=env)
    try:
        # the server only listens once a doc went through the pipeline
        for _ in range(600):
            try:
                assert call(f"{url}/health")[:2] == (200, {"status": "ok"})
                break
            except urllib.error.URLError:
                assert server.poll() is None
                time.sleep(0.1)

        assert call(f"{url}/status")[0] == 401
        assert call(f"{url}/process", {"docs": []})[0] == 401
        assert call(f"{url}/process", {"notes": []}, "test-token")[0] == 400

        docs = [
            {"note_id": "doc-1", "note_text": "Pas de covid."},
            {"note_id": "doc-2", "note_text": "Patient vu ce jour."},
        ]
        code, answer, headers = call(f"{url}/process", {"docs": docs}, "test-token")
        assert code == 200
        assert headers["x-docs"] == "2"
        assert (answer["model"], answer["version"]) == ("covid", "1.2.3")
        # one list of entities per doc, in the order of the request
        ents = [
            [(ent["note_id"], ent["start"], ent["end"], ent["label"]) for ent in ents]
            for ents in answer["results"]
        ]
        assert ents == [[("doc-1", 7, 12, "covid")], []]

        # A doc without text is refused by the input converter with a message, which
        # the server sends back. A text that is not a string makes the tokenizer fail
        # with an exception that the converter did not plan, which the server hides
        invalid = {
            "error": "invalid_doc",
            "message": "Expected an object with a `note_text` field",
        }
        body = {"docs": [docs[0], {"id": 1}, {"note_text": 3}]}
        code, answer, headers = call(f"{url}/process", body, "test-token")
        assert code == 422
        assert (headers["x-docs"], headers["x-failed-docs"]) == ("1", "2")
        assert answer["results"][0][0]["note_id"] == "doc-1"
        assert answer["results"][1:] == [invalid, {"error": "pipeline_error"}]

        # a request without any result is a 500 unless all its docs are invalid
        code, answer, _ = call(f"{url}/process", {"docs": [{"id": 1}]}, "test-token")
        assert (code, answer["results"]) == (422, [invalid])
        body = {"docs": [{"id": 1}, {"note_text": 3}]}
        code, answer, _ = call(f"{url}/process", body, "test-token")
        assert (code, answer) == (500, {"error": "pipeline_error"})

        code, status, _ = call(f"{url}/status", token="test-token")
        assert code == 200
        assert (status["version"], status["docs_total"]) == ("1.2.3", 3)
        assert (status["docs_in_flight"], status["failed_requests_total"]) == (0, 3)
        assert status["failed_docs_total"] == 5
    finally:
        server.terminate()
        server.wait(timeout=30)
