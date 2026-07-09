import torch
import pytest

from mini_asr.models.tiny_cnn import TinyCNNKeywordClassifier


def test_model_output_shape():
    model = TinyCNNKeywordClassifier(num_classes=4)
    features = torch.randn(3, 64, 101)

    logits = model(features)

    assert logits.shape == (3, 4)


def test_model_works_with_batch_size_one():
    model = TinyCNNKeywordClassifier(num_classes=4)
    features = torch.randn(1, 64, 101)

    logits = model(features)

    assert logits.shape == (1, 4)


def test_model_works_with_batch_size_greater_than_one():
    model = TinyCNNKeywordClassifier(num_classes=4)
    features = torch.randn(8, 64, 101)

    logits = model(features)

    assert logits.shape == (8, 4)


def test_model_accepts_existing_channel_dimension():
    model = TinyCNNKeywordClassifier(num_classes=4)
    features = torch.randn(2, 1, 64, 101)

    logits = model(features)

    assert logits.shape == (2, 4)


def test_logits_shape_equals_batch_size_by_num_classes():
    batch_size = 5
    num_classes = 7
    model = TinyCNNKeywordClassifier(num_classes=num_classes)
    features = torch.randn(batch_size, 64, 101)

    logits = model(features)

    assert logits.shape == (batch_size, num_classes)


def test_no_softmax_is_applied_inside_model():
    model = TinyCNNKeywordClassifier(num_classes=4)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.classifier.bias.copy_(torch.tensor([-1.0, 0.0, 1.0, 2.0]))

    logits = model(torch.randn(2, 64, 101))

    assert torch.allclose(logits[0], torch.tensor([-1.0, 0.0, 1.0, 2.0]))
    assert not torch.allclose(logits.sum(dim=1), torch.ones(2))
    assert (logits < 0).any()


def test_invalid_num_classes_raises_clear_error():
    with pytest.raises(ValueError, match="num_classes must be a positive integer"):
        TinyCNNKeywordClassifier(num_classes=0)
