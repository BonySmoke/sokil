from types import SimpleNamespace

import pytest
import torch

from sokil.training.train import OVERRIDES_FILE, dataset_overrides, save_shareable


@pytest.fixture
def data_yaml(tmp_path):
    path = tmp_path / "data.yaml"
    path.write_text("train: images/train\n")
    return path


def test_a_dataset_without_overrides_has_none(data_yaml):
    assert dataset_overrides(data_yaml) == {}


def test_reads_the_overrides_beside_data_yaml(data_yaml):
    (data_yaml.parent / OVERRIDES_FILE).write_text("hsv_h: 0.0\nhsv_s: 0.0\n")
    assert dataset_overrides(data_yaml) == {"hsv_h": 0.0, "hsv_s": 0.0}


def test_refuses_arguments_train_model_controls(data_yaml):
    (data_yaml.parent / OVERRIDES_FILE).write_text("epochs: 5\nhsv_h: 0.0\n")
    with pytest.raises(ValueError, match="epochs"):
        dataset_overrides(data_yaml)


def test_refuses_a_file_that_is_not_a_mapping(data_yaml):
    (data_yaml.parent / OVERRIDES_FILE).write_text("- hsv_h\n")
    with pytest.raises(TypeError):
        dataset_overrides(data_yaml)


def test_saved_weights_do_not_carry_local_paths(tmp_path):
    repo = "/Users/someone/sokil"
    torch.save(
        {
            "git": {"root": repo},
            "train_args": {
                "data": f"{repo}/training/shuttle/datasets/data.yaml",
                "model": "/mnt/other/yolo.pt",
                "epochs": 3,
            },
            "model": SimpleNamespace(
                args={"save_dir": f"{repo}/runs/train"}, layers=[torch.arange(4.0)]
            ),
        },
        tmp_path / "best.pt",
    )

    save_shareable(tmp_path / "best.pt", tmp_path / "train.pt")

    assert b"/Users/" not in (tmp_path / "train.pt").read_bytes()
    saved = torch.load(tmp_path / "train.pt", weights_only=False)
    assert saved["train_args"] == {
        "data": "training/shuttle/datasets/data.yaml",
        "model": "yolo.pt",
        "epochs": 3,
    }
    assert torch.equal(saved["model"].layers[0], torch.arange(4.0))
