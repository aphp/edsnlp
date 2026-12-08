import pytest
from pytest import fixture
from spacy.tokens import Span

import edsnlp
from edsnlp.utils.collections import batch_compress_dict, decompress_dict

pytestmark = pytest.mark.ml

if not Span.has_extension("label"):
    Span.set_extension("label", default=None)

if not Span.has_extension("event_type"):
    Span.set_extension("event_type", default=None)

if not Span.has_extension("test_negated"):
    Span.set_extension("test_negated", default=False)

pytest.importorskip("torch.nn")


@fixture
def gold():
    blank_nlp = edsnlp.blank("eds")
    doc1 = blank_nlp.make_doc("Arret du ttt si folfox inefficace. Une autre phrase.")

    doc1.spans["sc"] = [
        Span(doc1, 4, 5, "drug"),  # "folfox"
        Span(doc1, 0, 1, "event"),  # "Arret"
        Span(doc1, 3, 4, "criteria"),  # "si"
    ]
    doc1.spans["sc"][0]._.test_negated = False
    doc1.spans["sc"][1]._.test_negated = True
    doc1.spans["sc"][2]._.test_negated = False
    doc1.spans["sc"][1]._.event_type = "stop"
    doc1.spans["to_embed"] = [doc1[0:5], doc1[7:11]]

    doc1.spans["sent"] = [Span(doc1, 0, 6, "sent")]

    return [doc1]


def test_span_getter(gold):
    from edsnlp.pipes.trainable.embeddings.transformer.transformer import Transformer
    from edsnlp.pipes.trainable.span_classifier.span_classifier import (
        TrainableSpanClassifier,
    )

    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        "eds.transformer",
        name="transformer",
        config=dict(
            model="hf-internal-testing/tiny-random-bert",
            window=128,
            stride=96,
            quantization=None,
        ),
    )
    nlp.add_pipe(
        "eds.span_qualifier",
        name="qualifier",
        config={
            "embedding": {
                "@factory": "eds.span_pooler",
                "embedding": nlp.get_pipe("transformer"),
            },
            "span_getter": ["ents", "sc"],
            "context_getter": ["to_embed"],
            "qualifiers": ["_.test_negated", "_.event_type"],
        },
    )
    trf: Transformer = nlp.get_pipe("transformer")
    qlf: TrainableSpanClassifier = nlp.get_pipe("qualifier")
    qlf.post_init(gold, set())
    batch = qlf.prepare_batch([doc.copy() for doc in gold], supervision=True)
    input_ids = batch["embedding"]["embedding"]["input_ids"]
    mask = input_ids.mask
    tok = trf.tokenizer
    assert len(input_ids) == 2
    assert tok.decode(input_ids[0][mask[0]]) == "[CLS] arret du ttt si folfox [SEP]"
    assert tok.decode(input_ids[1][mask[1]]) == "[CLS] une autre phrase. [SEP]"

    # Transformer alone with prompts (usually passed by the caller component)
    prep = trf.preprocess(
        gold[0],
        contexts=gold[0].spans["to_embed"],
        prompts=["Extract the drugs", "Extract the drugs"],
    )
    batch = decompress_dict(list(batch_compress_dict([prep])))
    batch = trf.collate(batch)
    batch = trf.batch_to_device(batch, device=trf.device)
    res = trf(batch)
    assert res["embeddings"].refold("context", "word").shape == (2, 5, 32)


def test_preprocess_suppresses_transformers_sequence_length_warning(caplog):
    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        "eds.transformer",
        name="transformer",
        config=dict(
            model="hf-internal-testing/tiny-random-bert",
            window=128,
            stride=96,
            quantization=None,
        ),
    )
    trf = nlp.pipes.transformer
    trf.tokenizer.model_max_length = 5

    doc = nlp.make_doc("Michael Scott is a man of few words.")
    with caplog.at_level("WARNING", logger="transformers.tokenization_utils_base"):
        trf.preprocess(doc, prompts=["Extract entities"])

    assert not any(
        "Token indices sequence length is longer than the specified maximum"
        in record.message
        for record in caplog.records
    )


def test_saved_normalizer_survives_reload(tmp_path):
    import tokenizers
    from tokenizers import normalizers, pre_tokenizers
    from tokenizers.models import Unigram
    from transformers import CamembertConfig, CamembertModel

    # Since transformers 5 only keeps a top level `Precompiled` when it rebuilds a
    # CamemBERT tokenizer, we use a nested normalizer that it would lose at load
    specials = [
        "<s>NOTUSED",
        "<pad>",
        "</s>NOTUSED",
        "<unk>",
        "<unk>NOTUSED",
        "<s>",
        "</s>",
        "<mask>",
    ]
    pieces = ["▁", "fin", "▁fin", "f", "i", "n", "ﬁ"]
    tokenizer = tokenizers.Tokenizer(
        Unigram([(p, 0.0) for p in specials] + [(p, -1.0) for p in pieces], unk_id=3)
    )
    tokenizer.normalizer = normalizers.Sequence(
        [normalizers.Sequence([normalizers.NFKC()])]
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    base = tmp_path / "base"
    base.mkdir()
    tokenizer.save(str(base / "tokenizer.json"))
    (base / "tokenizer_config.json").write_text(
        '{"tokenizer_class": "CamembertTokenizer"}'
    )
    config = CamembertConfig(
        vocab_size=tokenizer.get_vocab_size(),
        hidden_size=8,
        intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
    )
    CamembertModel(config).save_pretrained(base)

    nlp = edsnlp.blank("eds")
    nlp.add_pipe(
        "eds.transformer",
        name="transformer",
        config=dict(model=str(base), new_tokens=[["\n", "⏎"]], window=128, stride=96),
    )
    nlp.to_disk(tmp_path / "saved")
    reloaded = edsnlp.load(tmp_path / "saved")

    first, second = (
        nlp.pipes.transformer.tokenizer,
        reloaded.pipes.transformer.tokenizer,
    )
    newline_id = first.convert_tokens_to_ids("⏎")
    for tok in (first, second):
        # The ligature must go through NFKC, and the line break through `new_tokens`
        assert tok("ﬁn\nfin", add_special_tokens=False).input_ids == [
            *tok("fin", add_special_tokens=False).input_ids,
            newline_id,
            *tok("fin", add_special_tokens=False).input_ids,
        ]

    # Reloading a saved model must not wrap its normalizer in one more layer
    assert second.backend_tokenizer.to_str() == first.backend_tokenizer.to_str()
    assert (
        reloaded.pipes.transformer.transformer.get_input_embeddings().weight.shape[0]
        == newline_id + 1
    )


def test_cls_of_each_window():
    import torch

    import edsnlp.pipes as eds

    transformer = eds.transformer(
        model="hf-internal-testing/tiny-random-bert",
        window=16,
        stride=8,
    )
    nlp = edsnlp.blank("eds")
    long_doc, short_doc = nlp("mot " * 50), nlp("court")

    def window_cls(docs):
        batch = transformer.prepare_batch(docs, device=torch.device("cpu"))
        input_ids = batch["input_ids"]
        hidden = transformer.transformer.base_model(
            input_ids=input_ids.as_tensor(), attention_mask=input_ids.mask
        ).last_hidden_state
        return hidden[:, 0]

    transformer.eval()
    with torch.no_grad():
        expected_long = window_cls([long_doc])
        expected_short = window_cls([short_doc])
        batch = transformer.prepare_batch(
            [long_doc, short_doc], device=torch.device("cpu")
        )
        out = transformer(batch)

    n_long = len(expected_long)
    assert n_long > 1
    assert out["cls_contexts"].tolist() == [0] * n_long + [1]
    torch.testing.assert_close(out["cls"][:n_long], expected_long)
    torch.testing.assert_close(out["cls"][n_long], expected_short[0])
