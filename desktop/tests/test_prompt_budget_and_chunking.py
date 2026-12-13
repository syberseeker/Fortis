"""Regression tests for the RAG quick wins: token-budgeted chat prompts,
tokenizer-aware boundary-safe chunking, grammar-constrained JSON, and BM25
identifier splitting."""
import asyncio
import json

import pytest

import engine.llama_engine as llama_engine
from core import config, embeddings, ingestion, rag
from core.token_utils import count_tokens_conservative


def _prompt_tokens(messages):
    return sum(count_tokens_conservative(m["content"]) + 8 for m in messages)


def _retrieved(n_user=6, n_fw=4, chars=1500):
    user_hits = [
        {"text": f"user excerpt {i} " + "u" * chars, "metadata": {"filename": "f.txt", "chunk_index": i}}
        for i in range(n_user)
    ]
    framework_hits = [
        {"text": f"control text {i} " + "c" * 200, "metadata": {"framework": "NIST_CSF", "control_id": f"PR.{i}"}}
        for i in range(n_fw)
    ]
    return {
        "context_block": rag._format_context_block(user_hits, framework_hits),
        "user_hits": user_hits,
        "framework_hits": framework_hits,
    }


@pytest.fixture
def small_context(monkeypatch):
    # stub backend: context_window() == settings.n_ctx, conservative counting
    monkeypatch.setattr(config.settings, "n_ctx", 4096)
    monkeypatch.setattr(config.settings, "chat_max_tokens", 1024)
    monkeypatch.setattr(config.settings, "max_context_tokens", 6000)


def test_prompt_budget_is_bounded_by_context_window(small_context):
    assert rag.prompt_budget_tokens() == 4096 - 1024 - rag._PROMPT_SAFETY_TOKENS


def test_long_history_is_trimmed_oldest_first_and_fits(small_context):
    history = []
    for i in range(16):
        role = "user" if i % 2 == 0 else "assistant"
        history.append({"role": role, "content": f"turn-{i} " + "h" * 3000})
    messages = rag.build_chat_messages("budget-eng", "what about the firewall?", history, retrieved=_retrieved(n_user=2))

    assert _prompt_tokens(messages) <= rag.prompt_budget_tokens()
    kept = [m["content"].split(" ", 1)[0] for m in messages[1:-1]]
    assert kept, "recent history should survive when it fits"
    assert kept[-1] == "turn-15", "newest turn is kept"
    assert "turn-0" not in kept, "oldest turns are dropped first"
    assert messages[1]["role"] == "user", "kept window starts with a user turn"
    assert "=== Client question ===\nwhat about the firewall?" in messages[-1]["content"]


def test_context_drops_lowest_ranked_hits_to_fit(small_context):
    retrieved = _retrieved(n_user=6, n_fw=4, chars=2400)
    messages = rag.build_chat_messages("budget-eng", "q", [], retrieved=retrieved)
    user_content = messages[-1]["content"]

    assert _prompt_tokens(messages) <= rag.prompt_budget_tokens()
    assert "user excerpt 0 " in user_content, "top-ranked hit is kept"
    assert "user excerpt 5 " not in user_content, "lowest-ranked hit is dropped first"
    assert "control text 0" in user_content


def test_oversized_question_is_truncated_not_overflowing(small_context):
    huge = "log line with token=abc " * 4000
    messages = rag.build_chat_messages("budget-eng", huge, [], retrieved=_retrieved(n_user=1))
    assert _prompt_tokens(messages) <= rag.prompt_budget_tokens()
    assert "truncated to fit the model's context window" in messages[-1]["content"]


def test_default_budget_leaves_prompt_untouched():
    retrieved = _retrieved(n_user=6, n_fw=4, chars=1500)
    messages = rag.build_chat_messages("budget-eng", "q", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}], retrieved=retrieved)
    assert messages[-1]["content"].startswith(retrieved["context_block"])
    assert [m["content"] for m in messages[1:-1]] == ["hi", "hello"]
    assert rag.ANSWER_STYLE_INSTRUCTION in messages[-1]["content"]


# ---- chunking ------------------------------------------------------------------

def _policy_json(n=120):
    statements = [
        {"Sid": f"Stmt{i}", "Effect": "Allow", "Action": [f"svc:Action{i}", f"svc:Other{i}"], "Resource": "*"}
        for i in range(n)
    ]
    return json.dumps({"Version": "2012-10-17", "Statement": statements}, indent=2)


def test_json_without_blank_lines_splits_on_line_boundaries():
    text = _policy_json()
    assert "\n\n" not in text
    chunks = ingestion.chunk_text(text, chunk_size_tokens=200, overlap_tokens=30)
    assert len(chunks) > 3
    lines = set(text.split("\n"))
    for chunk in chunks:
        assert embeddings.count_embedding_tokens(chunk) <= 200
        assert chunk in text, "chunks are verbatim spans of the source"
        for line in chunk.split("\n")[1:-1]:
            assert line in lines, "no line is cut in the middle"


def test_overlap_is_whole_lines_from_previous_chunk():
    text = "\n".join(f"setting_{i:03d} = value_{i:03d}" for i in range(400))
    chunks = ingestion.chunk_text(text, chunk_size_tokens=120, overlap_tokens=24)
    assert len(chunks) > 2
    for prev, nxt in zip(chunks, chunks[1:]):
        first_line = nxt.split("\n")[0]
        assert first_line.startswith("setting_"), first_line
        assert first_line in prev.split("\n"), "next chunk opens with a whole line of the previous one"


def test_single_huge_token_run_still_splits():
    blob = "A" * 20000  # minified/base64-like: no whitespace at all
    chunks = ingestion.chunk_text(blob, chunk_size_tokens=100, overlap_tokens=10)
    assert "".join(chunks) == blob
    assert all(embeddings.count_embedding_tokens(c) <= 100 for c in chunks)


def test_enriched_chunks_fit_default_size_with_header():
    text = _policy_json(300)
    chunks = ingestion.chunk_text_enriched(text, "iam-policy.json")
    limit = config.settings.chunk_size_tokens + 40  # header allowance
    assert all(embeddings.count_embedding_tokens(c) <= limit for c in chunks)


# ---- engine: JSON grammar + output caps ----------------------------------------------

class _KwargLLM:
    def __init__(self, record, content='{"ok": true}'):
        self.record = record
        self.content = content

    def create_chat_completion(self, **kwargs):
        self.record.append(kwargs)
        return {"choices": [{"message": {"content": self.content}}]}


def test_json_mode_requests_grammar_constrained_output(monkeypatch):
    record = []
    monkeypatch.setattr(llama_engine, "ensure_loaded", lambda: None)
    monkeypatch.setattr(llama_engine, "_STATE", {"model": _KwargLLM(record), "path": "fake.gguf"})
    out = asyncio.run(llama_engine.chat([{"role": "user", "content": "hi"}], json_mode=True))
    assert json.loads(out) == {"ok": True}
    assert record[0]["response_format"] == {"type": "json_object"}


def test_plain_chat_has_no_grammar_and_uses_chat_cap(monkeypatch):
    record = []
    monkeypatch.setattr(llama_engine, "ensure_loaded", lambda: None)
    monkeypatch.setattr(llama_engine, "_STATE", {"model": _KwargLLM(record, "hi"), "path": "fake.gguf"})
    asyncio.run(llama_engine.chat([{"role": "user", "content": "hi"}]))
    assert "response_format" not in record[0]
    assert record[0]["max_tokens"] == config.settings.chat_max_tokens


def test_engine_token_helpers_without_model(monkeypatch):
    monkeypatch.setattr(llama_engine, "_STATE", {"model": None, "path": None})
    assert llama_engine.count_tokens_exact("hello") is None
    assert llama_engine.context_window() == config.settings.n_ctx


def test_engine_token_helpers_use_loaded_model(monkeypatch):
    class _Tok:
        def tokenize(self, data, add_bos=False, special=True):
            return list(data.split(b" "))

        def n_ctx(self):
            return 4096

    monkeypatch.setattr(llama_engine, "_STATE", {"model": _Tok(), "path": "fake.gguf"})
    assert llama_engine.count_tokens_exact("a b c") == 3
    assert llama_engine.context_window() == 4096


# ---- BM25 identifier splitting ---------------------------------------------------

def test_bm25_tokenize_splits_camel_case_identifiers():
    from core import bm25

    tokens = bm25.tokenize('"Sid": "AllowSecretsManagerRead", "secretsmanager:GetSecretValue"')
    assert "allowsecretsmanagerread" in tokens
    for part in ("allow", "secrets", "manager", "read", "get", "secret", "value"):
        assert part in tokens
    assert bm25.tokenize("HTTPServer ip") == ["httpserver", "http", "server", "ip"]


def test_bm25_finds_identifier_only_statement_from_plain_words():
    """Regression (golden item iam-005): "secrets-manager statement" must
    reach the IAM statement that spells it only as identifiers."""
    from rank_bm25 import BM25Okapi
    from core import bm25

    docs = [
        '"Sid": "AllowSecretsManagerRead", "Action": "secretsmanager:GetSecretValue"',
        '"Sid": "AllowKMSDecrypt", "Action": ["kms:Decrypt", "kms:GenerateDataKey"]',
        '"Sid": "FullAdminAccess", "Action": "*", "Resource": "*"',
    ]
    index = BM25Okapi([bm25.tokenize(d) for d in docs])
    scores = index.get_scores(bm25.tokenize("What is the exposure created by the secrets-manager statement?"))
    assert max(range(len(docs)), key=lambda i: scores[i]) == 0
