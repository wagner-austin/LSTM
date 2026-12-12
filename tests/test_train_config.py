"""Tests for char_lstm.train config and argument parsing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from char_lstm.train import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_CORPUS_DIR,
    WANDB_MODES,
    ParsedArgs,
    TrainConfig,
    _extract_args,
    _require_wandb_mode,
    _resolve_use_cuda,
    build_run_paths,
    build_train_config,
    parse_args,
    print_config,
)


def test_build_train_config_cuda() -> None:
    """Test build_train_config with CUDA enabled."""
    args: ParsedArgs = {
        "lang": "tr",
        "from_checkpoint": None,
        "freeze_embed": False,
        "epochs": 5,
        "lr": 1e-3,
        "device": "auto",
        "seed": 1234,
        "corpus_dir": "corpora_clean",
        "checkpoint_dir": "checkpoints",
        "wandb": "offline",
    }
    config = build_train_config(args, use_cuda=True)

    assert config["batch_size"] == 256
    assert config["num_workers"] == 0
    assert config["pin_memory"] is True
    assert config["num_epochs"] == 5
    assert config["lr"] == 1e-3


def test_build_train_config_cpu() -> None:
    """Test build_train_config with CPU."""
    args: ParsedArgs = {
        "lang": "tr",
        "from_checkpoint": None,
        "freeze_embed": False,
        "epochs": 3,
        "lr": 1e-4,
        "device": "auto",
        "seed": 1234,
        "corpus_dir": "corpora_clean",
        "checkpoint_dir": "checkpoints",
        "wandb": "offline",
    }
    config = build_train_config(args, use_cuda=False)

    assert config["batch_size"] == 64
    assert config["num_workers"] == 0
    assert config["pin_memory"] is False
    assert config["num_epochs"] == 3


def test_extract_args_valid(tmp_path: Path) -> None:
    """Test _extract_args with valid namespace."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=None,
        freeze_embed=False,
        epochs=5,
        lr=1e-3,
        device="auto",
        seed=1234,
        corpus_dir=str(tmp_path),
        checkpoint_dir="checkpoints",
        wandb="offline",
    )
    result = _extract_args(ns)
    assert result["lang"] == "tr"
    assert result["from_checkpoint"] is None
    assert result["freeze_embed"] is False
    assert result["epochs"] == 5
    assert result["lr"] == 1e-3
    assert result["device"] == "auto"
    assert result["corpus_dir"] == str(tmp_path)
    assert result["checkpoint_dir"] == "checkpoints"


def test_extract_args_with_checkpoint(tmp_path: Path) -> None:
    """Test _extract_args with from_checkpoint set."""
    ns = argparse.Namespace(
        lang="az",
        from_checkpoint="checkpoints/tr_best.pt",
        freeze_embed=True,
        epochs=3,
        lr=5e-5,
        device="cpu",
        seed=1234,
        corpus_dir=str(tmp_path),
        checkpoint_dir="checkpoints",
        wandb="offline",
    )
    result = _extract_args(ns)
    assert result["lang"] == "az"
    assert result["from_checkpoint"] == "checkpoints/tr_best.pt"
    assert result["freeze_embed"] is True


def test_extract_args_invalid_lang() -> None:
    """Test _extract_args with invalid lang type raises TypeError."""
    ns = argparse.Namespace(
        lang=123,  # Invalid: should be str
        from_checkpoint=None,
        freeze_embed=False,
        epochs=5,
        lr=1e-3,
    )
    with pytest.raises(TypeError, match="Expected str for lang"):
        _extract_args(ns)


def test_extract_args_invalid_from_checkpoint() -> None:
    """Test _extract_args with invalid from_checkpoint type raises TypeError."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=123,  # Invalid: should be str or None
        freeze_embed=False,
        epochs=5,
        lr=1e-3,
    )
    with pytest.raises(TypeError, match="Expected str or None for from_checkpoint"):
        _extract_args(ns)


def test_extract_args_invalid_freeze_embed() -> None:
    """Test _extract_args with invalid freeze_embed type raises TypeError."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=None,
        freeze_embed="yes",  # Invalid: should be bool
        epochs=5,
        lr=1e-3,
    )
    with pytest.raises(TypeError, match="Expected bool for freeze_embed"):
        _extract_args(ns)


def test_extract_args_invalid_epochs() -> None:
    """Test _extract_args with invalid epochs type raises TypeError."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=None,
        freeze_embed=False,
        epochs="five",  # Invalid: should be int
        lr=1e-3,
    )
    with pytest.raises(TypeError, match="Expected int for epochs"):
        _extract_args(ns)


def test_extract_args_invalid_lr() -> None:
    """Test _extract_args with invalid lr type raises TypeError."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=None,
        freeze_embed=False,
        epochs=5,
        lr="0.001",  # Invalid: should be float
    )
    with pytest.raises(TypeError, match="Expected float for lr"):
        _extract_args(ns)


def test_extract_args_invalid_device_type() -> None:
    """Test _extract_args with invalid device type raises TypeError."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=None,
        freeze_embed=False,
        epochs=5,
        lr=1e-3,
        device=5,  # Invalid: should be str
    )
    with pytest.raises(TypeError, match="Expected str for device"):
        _extract_args(ns)


def test_extract_args_unknown_device_value() -> None:
    """Test _extract_args with an unknown device string raises ValueError."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=None,
        freeze_embed=False,
        epochs=5,
        lr=1e-3,
        device="tpu",
    )
    with pytest.raises(ValueError, match="Unknown device 'tpu'"):
        _extract_args(ns)


def test_extract_args_invalid_corpus_dir_type() -> None:
    """Test _extract_args with invalid corpus_dir type raises TypeError."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=None,
        freeze_embed=False,
        epochs=5,
        lr=1e-3,
        device="auto",
        seed=1234,
        corpus_dir=7,  # Invalid: should be str
    )
    with pytest.raises(TypeError, match="Expected str for corpus_dir"):
        _extract_args(ns)


def test_extract_args_missing_corpus_dir(tmp_path: Path) -> None:
    """Test _extract_args with a nonexistent corpus dir raises NotADirectoryError."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=None,
        freeze_embed=False,
        epochs=5,
        lr=1e-3,
        device="auto",
        seed=1234,
        corpus_dir=str(tmp_path / "no_such_dir"),
    )
    with pytest.raises(NotADirectoryError, match="is not an existing directory"):
        _extract_args(ns)


def test_extract_args_invalid_checkpoint_dir_type(tmp_path: Path) -> None:
    """Test _extract_args with invalid checkpoint_dir type raises TypeError."""
    ns = argparse.Namespace(
        lang="tr",
        from_checkpoint=None,
        freeze_embed=False,
        epochs=5,
        lr=1e-3,
        device="auto",
        seed=1234,
        corpus_dir=str(tmp_path),
        checkpoint_dir=7,  # Invalid: should be str
    )
    with pytest.raises(TypeError, match="Expected str for checkpoint_dir"):
        _extract_args(ns)


def test_resolve_use_cuda_cpu_never_uses_cuda() -> None:
    """--device cpu trains on CPU regardless of CUDA availability."""
    assert _resolve_use_cuda("cpu", cuda_available=True) is False
    assert _resolve_use_cuda("cpu", cuda_available=False) is False


def test_resolve_use_cuda_auto_follows_availability() -> None:
    """--device auto uses CUDA exactly when it is available."""
    assert _resolve_use_cuda("auto", cuda_available=True) is True
    assert _resolve_use_cuda("auto", cuda_available=False) is False


def test_resolve_use_cuda_explicit_cuda_requires_availability() -> None:
    """--device cuda uses CUDA when present and fails loudly when absent."""
    assert _resolve_use_cuda("cuda", cuda_available=True) is True
    with pytest.raises(ValueError, match="CUDA is not available"):
        _resolve_use_cuda("cuda", cuda_available=False)


def test_build_run_paths_new_training() -> None:
    """build_run_paths for from-scratch points vocab at {lang}_vocab.json."""
    paths = build_run_paths("tr", None, Path("checkpoints"))

    assert paths["run_name"] == "tr-train"
    assert paths["checkpoint_dir"] == Path("checkpoints")
    assert paths["vocab_json_path"] == Path("checkpoints/tr_vocab.json")
    assert paths["checkpoint_best"] == Path("checkpoints/tr_best.pt")
    assert paths["source_checkpoint_path"] == Path("checkpoints/tr_best.pt")


def test_build_run_paths_finetune() -> None:
    """build_run_paths for fine-tune inherits the source's {base}_vocab.json."""
    paths = build_run_paths("az", "checkpoints/tr_best.pt", Path("checkpoints"))

    assert paths["run_name"] == "tr->az"
    assert paths["checkpoint_dir"] == Path("checkpoints")
    assert paths["vocab_json_path"] == Path("checkpoints/tr_vocab.json")
    assert paths["checkpoint_best"] == Path("checkpoints/tr_to_az.pt")
    assert paths["source_checkpoint_path"] == Path("checkpoints/tr_best.pt")


def test_build_run_paths_variant_directory() -> None:
    """A variant checkpoint dir keeps every artifact inside that directory.

    This is the isolation a corpus-variant run relies on: nothing it
    writes may land in the released checkpoints directory.
    """
    variant = Path("checkpoints_nopunct")
    paths = build_run_paths("tr", None, variant)

    assert paths["checkpoint_dir"] == variant
    assert paths["vocab_json_path"] == variant / "tr_vocab.json"
    assert paths["checkpoint_best"] == variant / "tr_best.pt"

    finetune = build_run_paths("az", str(variant / "tr_best.pt"), variant)
    assert finetune["vocab_json_path"] == variant / "tr_vocab.json"
    assert finetune["checkpoint_best"] == variant / "tr_to_az.pt"


def test_parse_args_basic() -> None:
    """Test parse_args parses command-line arguments."""
    test_args = ["train.py", "--lang", "tr"]
    with patch.object(sys, "argv", test_args):
        args = parse_args()

    assert args.lang == "tr"
    assert args.from_checkpoint is None
    assert args.freeze_embed is False
    assert args.epochs == 3  # default
    assert args.lr == 1e-4  # default
    assert args.corpus_dir == DEFAULT_CORPUS_DIR
    assert args.checkpoint_dir == DEFAULT_CHECKPOINT_DIR


def test_parse_args_all_options() -> None:
    """Test parse_args with all optional arguments."""
    test_args = [
        "train.py",
        "--lang",
        "az",
        "--from-checkpoint",
        "checkpoints/tr_best.pt",
        "--freeze-embed",
        "--epochs",
        "10",
        "--lr",
        "5e-5",
        "--corpus-dir",
        "corpora_variants/nopunct",
        "--checkpoint-dir",
        "checkpoints_nopunct",
    ]
    with patch.object(sys, "argv", test_args):
        args = parse_args()

    assert args.lang == "az"
    assert args.from_checkpoint == "checkpoints/tr_best.pt"
    assert args.freeze_embed is True
    assert args.epochs == 10
    assert args.lr == 5e-5
    assert args.corpus_dir == "corpora_variants/nopunct"
    assert args.checkpoint_dir == "checkpoints_nopunct"


def test_print_config_does_not_raise(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test print_config outputs expected information."""
    config: TrainConfig = {
        "seq_len": 100,
        "batch_size": 64,
        "num_epochs": 3,
        "log_every": 100,
        "patience": 1,
        "lr": 1e-4,
        "train_ratio": 0.70,
        "val_ratio": 0.15,
        "num_workers": 0,
        "pin_memory": False,
        "seed": 1234,
    }

    print_config(
        lang_name="Turkish",
        lang_code="tr",
        is_finetune=False,
        checkpoint_path=tmp_path / "checkpoint.pt",
        device="cpu",
        config=config,
        freeze_embed=False,
        output_path=tmp_path / "output.pt",
    )

    captured = capsys.readouterr()
    output_lines = captured.out.strip().split("\n")
    # Verify expected config values appear in structured output
    assert any("Turkish" in line and "Language" in line for line in output_lines)
    assert any("scratch" in line.lower() for line in output_lines)
    assert any("cpu" in line.lower() for line in output_lines)


def test_print_config_finetune_mode(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test print_config shows fine-tune mode."""
    config: TrainConfig = {
        "seq_len": 100,
        "batch_size": 64,
        "num_epochs": 3,
        "log_every": 100,
        "patience": 1,
        "lr": 1e-4,
        "train_ratio": 0.70,
        "val_ratio": 0.15,
        "num_workers": 0,
        "pin_memory": False,
        "seed": 1234,
    }

    print_config(
        lang_name="Azerbaijani",
        lang_code="az",
        is_finetune=True,
        checkpoint_path=tmp_path / "tr_best.pt",
        device="cuda",
        config=config,
        freeze_embed=True,
        output_path=tmp_path / "tr_to_az.pt",
    )

    captured = capsys.readouterr()
    output_lines = captured.out.strip().split("\n")
    # Verify fine-tune mode info appears in structured output
    assert any("Fine-tune" in line or "finetune" in line.lower() for line in output_lines)
    assert any("freeze" in line.lower() and "True" in line for line in output_lines)


class TestTheWandbMode:
    """The six-second failure this flag exists to make impossible.

    `wandb.init` was called with no mode, which means "online", which means
    "prompt for an API key". A compute node has neither a key nor anything to
    prompt, so it raised `UsageError: No API key configured` and the run died
    before reaching any training code -- seven cluster jobs on 2026-08-28.
    The workaround was WANDB_MODE in the submitting command, which put the fix
    where the trainer could not see it and where anyone submitting without it
    got the same six seconds.
    """

    def test_the_default_is_the_mode_that_works_without_a_key(self) -> None:
        assert parse_args(["--lang", "tr"]).wandb == "offline"

    def test_each_mode_is_accepted(self) -> None:
        for mode in WANDB_MODES:
            assert parse_args(["--lang", "tr", "--wandb", mode]).wandb == mode

    def test_an_unknown_mode_is_refused_by_the_parser(self) -> None:
        with pytest.raises(SystemExit):
            parse_args(["--lang", "tr", "--wandb", "sync-later"])

    def test_the_declared_modes_and_the_narrowing_agree(self) -> None:
        """The one place these two could drift. WANDB_MODES feeds argparse and
        the error message; _require_wandb_mode narrows for wandb's Literal.
        A mode added to one and not the other raises here."""
        assert [_require_wandb_mode(mode) for mode in WANDB_MODES] == list(WANDB_MODES)

    def test_a_mode_wandb_does_not_accept_is_refused(self) -> None:
        """Reachable from a hand-built namespace, not from the parser."""
        with pytest.raises(ValueError, match="Unknown wandb mode"):
            _require_wandb_mode("sync-later")

    def test_the_mode_reaches_the_parsed_arguments(self, tmp_path: Path) -> None:
        namespace = argparse.Namespace(
            lang="tr",
            from_checkpoint=None,
            freeze_embed=False,
            epochs=1,
            lr=1e-4,
            device="cpu",
            seed=1234,
            corpus_dir=str(tmp_path),
            checkpoint_dir="checkpoints",
            wandb="disabled",
        )
        assert _extract_args(namespace)["wandb"] == "disabled"
