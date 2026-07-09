import torch

from scripts.evaluate_keyword_classifier import (
    accuracy_from_counts,
    compute_per_class_accuracy,
    update_confusion_matrix,
)


def test_accuracy_from_counts():
    assert accuracy_from_counts(correct=3, total=4) == 0.75
    assert accuracy_from_counts(correct=0, total=0) == 0.0


def test_confusion_matrix_computation():
    confusion_matrix = torch.zeros(3, 3, dtype=torch.long)
    label_ids = torch.tensor([0, 1, 2, 1])
    predictions = torch.tensor([0, 2, 2, 1])

    update_confusion_matrix(confusion_matrix, label_ids, predictions)

    expected = torch.tensor(
        [
            [1, 0, 0],
            [0, 1, 1],
            [0, 0, 1],
        ]
    )
    assert torch.equal(confusion_matrix, expected)


def test_per_class_accuracy_computation():
    confusion_matrix = torch.tensor(
        [
            [2, 0, 0],
            [1, 1, 0],
            [0, 0, 0],
        ]
    )

    per_class_accuracy = compute_per_class_accuracy(confusion_matrix)

    assert per_class_accuracy == {0: 1.0, 1: 0.5, 2: 0.0}
