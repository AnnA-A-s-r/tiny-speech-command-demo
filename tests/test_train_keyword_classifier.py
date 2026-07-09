from argparse import Namespace

import torch
from torch.utils.data import DataLoader

from scripts.train_keyword_classifier import (
    accuracy_from_logits,
    build_checkpoint,
    parse_labels,
    run_train_epoch,
    validate_positive_args,
)


def test_parse_labels_strips_and_removes_duplicates():
    labels = parse_labels(" yes, no, yes,up,, down ")

    assert labels == ["yes", "no", "up", "down"]


def test_validate_positive_args_accepts_valid_values():
    args = Namespace(
        epochs=1,
        batch_size=2,
        learning_rate=1e-3,
        target_frames=101,
        num_workers=0,
    )

    validate_positive_args(args)


def test_accuracy_from_logits():
    logits = torch.tensor([[3.0, 0.0], [0.0, 2.0], [4.0, 1.0]])
    label_ids = torch.tensor([0, 1, 1])

    assert accuracy_from_logits(logits, label_ids) == 2 / 3


def test_run_train_epoch_updates_model_parameters():
    model = torch.nn.Linear(2, 2)
    before = model.weight.detach().clone()
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    dataloader = DataLoader(
        [
            {"features": torch.tensor([1.0, 0.0]), "label_id": 0},
            {"features": torch.tensor([0.0, 1.0]), "label_id": 1},
        ],
        batch_size=2,
    )

    train_loss, train_accuracy = run_train_epoch(
        model=model,
        dataloader=dataloader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=torch.device("cpu"),
    )

    assert train_loss > 0
    assert 0.0 <= train_accuracy <= 1.0
    assert not torch.equal(before, model.weight)


def test_build_checkpoint_contains_required_keys():
    model = torch.nn.Linear(2, 2)

    class TinyDataset:
        label_to_id = {"yes": 0, "no": 1}
        id_to_label = {0: "yes", 1: "no"}
        sample_rate = 16000
        n_mels = 64
        n_fft = 400
        hop_length = 160
        target_frames = 101

    checkpoint = build_checkpoint(
        model=model,
        train_dataset=TinyDataset(),
        labels=["yes", "no"],
        validation_accuracy=0.75,
    )

    assert "model_state_dict" in checkpoint
    assert checkpoint["label_to_id"] == {"yes": 0, "no": 1}
    assert checkpoint["id_to_label"] == {0: "yes", 1: "no"}
    assert checkpoint["labels"] == ["yes", "no"]
    assert checkpoint["feature_parameters"]["target_frames"] == 101
    assert checkpoint["validation_accuracy"] == 0.75
