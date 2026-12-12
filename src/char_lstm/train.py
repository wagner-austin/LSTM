#!/usr/bin/env python3
"""Training script for character-level LSTM on Turkic languages."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Literal, Protocol, TypedDict

import torch
import torch.nn as nn
import wandb
from torch import Tensor
from torch.utils.data import DataLoader

from char_lstm._console import (
    log_config,
    log_early_stopping,
    log_epoch_result,
    log_epoch_start,
    log_epoch_val,
    log_final_results,
    log_header,
    log_info,
    log_no_improvement,
    log_progress,
    log_saved,
    log_subheader,
)
from char_lstm._types import ResumePayload, _get_resume_load, _get_torch_load
from char_lstm.corpora import (
    DEFAULT_CHECKPOINT_DIR as _DEFAULT_CHECKPOINT_DIR,
)
from char_lstm.corpora import (
    DEFAULT_CORPUS_DIR as _DEFAULT_CORPUS_DIR,
)
from char_lstm.corpora import corpus_file
from char_lstm.data import CharDataset, build_vocab_with_unk, load_vocab_json, save_vocab_json
from char_lstm.model import CharLSTM
from char_lstm.training_record import NO_VALUE, record_training_run


class ResumableModelProtocol(Protocol):
    """What resuming needs from a model, which is only its weights.

    ``save_resume_state`` and ``load_resume_state`` named :class:`CharLSTM`
    and used exactly two of its methods. That over-constraint was not
    theoretical: ``tests/test_train_resume.py`` stands a four-parameter
    ``_TinyModel`` in front of them so the round trip is tested without
    building a real net, and its own docstring says "only state_dict matters
    here" -- so the tests were passing an object the signature refused, and
    mypy said so five times on ``main``.

    Naming the requirement instead of a class fixes it without a cast, which
    is what this repository asks for.
    """

    def state_dict(self) -> dict[str, Tensor]:
        """Return the model's weights."""
        ...

    def load_state_dict(self, state_dict: dict[str, Tensor], strict: bool) -> None:
        """Restore the model's weights in place.

        Args:
            state_dict: The weights to load.
            strict: Whether every key must match.
        """
        ...


class OptimizerProtocol(Protocol):
    """Protocol for PyTorch optimizer interface."""

    def zero_grad(self) -> None:
        """Zero out gradients."""
        ...

    def step(self) -> None:
        """Perform optimization step."""
        ...

    def state_dict(self) -> dict[str, Tensor]:
        """Return optimizer state dict."""
        ...

    def load_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        """Restore optimizer state from a checkpoint.

        Required for resuming an interrupted run: without the restored moment
        estimates, Adam starts from zero momentum and the run diverges from the
        one that was interrupted.
        """
        ...

    @property
    def param_groups(self) -> list[dict[str, float]]:
        """Return parameter groups."""
        ...


def seed_everything(seed: int) -> torch.Generator:
    """Seed every source of randomness this trainer draws on.

    There are three: the initial weights, dropout during training, and the
    order the training batches are shuffled into. The first two read
    torch's global generator; the third reads a generator of its own,
    which is why one is returned here and handed to the training
    DataLoader rather than left to default.

    The corpus split is not among them. It takes contiguous slices by
    ratio, so it is already reproducible without a seed.

    WHAT THIS PINS ON CUDA, STATED AS MEASURED RATHER THAN AS ASSUMED.
    This docstring used to say that cuDNN's LSTM kernels select
    algorithms at runtime and accumulate their backward pass in a
    non-deterministic order, so two seeded GPU runs "agree closely but
    not exactly". That was never measured, and for this trainer it is
    wrong. On 2026-09-03 the ``tr`` base was trained twice from this
    seed on one RTX 3090 Ti (torch 2.6.0+cu124), ten hours apart, with
    no determinism flags set: all 274 logged step losses matched, the
    best validation loss agreed to every digit
    (1.352308735120447), and the two 3,736,656-byte checkpoints were
    byte-for-byte identical. Agreement held across a change in GPU
    memory state mid-run -- epoch 1 shared the card with an 18.5 GiB
    resident process, epochs 2 and 3 had it nearly to themselves.

    So a seeded CUDA run of THIS model reproduces itself exactly, and
    ``torch.use_deterministic_algorithms`` is not needed to obtain it.
    That is a measurement of one architecture at one size on one card,
    not a property of CUDA: a 933,535-parameter LSTM is small enough
    that its matmuls do not reach the kernels that make larger models
    diverge on this same GPU. Nothing here licenses assuming a bigger
    model, another card, or a different shape behaves this way -- and
    a run that did not record its card cannot claim it afterwards,
    which is what :mod:`char_lstm.training_record` exists to prevent.

    Args:
        seed: The seed to apply.

    Returns:
        A generator seeded from ``seed``, for the training DataLoader.
    """
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _create_optimizer(model: CharLSTM, lr: float) -> OptimizerProtocol:
    """Create Adam optimizer for model.

    Args:
        model: Model to optimize.
        lr: Learning rate.

    Returns:
        Configured Adam optimizer.
    """
    _optim_module = __import__("torch.optim", fromlist=["Adam"])
    adam_cls = _optim_module.Adam
    result: OptimizerProtocol = adam_cls(model.parameters(), lr=lr)
    return result


# Model architecture: single source of truth for construction AND logging.
EMBED_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.1

DEVICE_CHOICES: tuple[str, ...] = ("auto", "cpu", "cuda")

# How this run talks to Weights & Biases. Declared rather than inherited
# from the environment, and defaulting to the mode that works everywhere.
#
# `wandb.init` used to be called with no mode at all, which means "online",
# which means "prompt for an API key". On a compute node there is no key and
# nothing to prompt, so it raised `UsageError: No API key configured` and the
# run died in six seconds having reached no training code. That happened to
# seven cluster jobs on 2026-08-28, and the workaround -- setting WANDB_MODE
# in the submitting command -- put the fix somewhere the trainer could not
# see it: anyone who submitted without that variable got the same six
# seconds. A default belongs here, where it applies to every caller.
#
# `offline` writes runs to disk and needs no key, so it is correct on the
# cluster, in CI, and on a laptop with no account. `wandb sync` uploads them
# afterwards for anyone who wants that. `online` is the opt-in.
WANDB_MODES: tuple[str, ...] = ("offline", "online", "disabled")

# Seed for every source of randomness in a run. Fixed by default rather
# than left to the clock, so that two runs of the same command are the
# same experiment unless the caller says otherwise.
DEFAULT_SEED = 1234

# Language configs: code -> display name. The corpus file for a code is
# corpus_file(corpus_dir, code); the directory comes from --corpus-dir so
# that corpus variants (e.g. punctuation ablations) train without touching
# the released corpora.
LANGUAGES: dict[str, str] = {
    "tr": "Turkish",
    "az": "Azerbaijani",
    "kk": "Kazakh",
    "ky": "Kyrgyz",
    "uz": "Uzbek",
    "ug": "Uyghur",
    "fi": "Finnish",
    "ru": "Russian",
}

DEFAULT_CORPUS_DIR = _DEFAULT_CORPUS_DIR.as_posix()
DEFAULT_CHECKPOINT_DIR = _DEFAULT_CHECKPOINT_DIR.as_posix()


class CheckpointData(TypedDict):
    """Schema for model checkpoint files."""

    model_state_dict: dict[str, Tensor]
    optimizer_state_dict: dict[str, Tensor]
    val_loss: float
    epoch: int
    global_step: int
    vocab_size: int


class LoadedCheckpoint(TypedDict, total=False):
    """Schema for loaded checkpoint files (may be partial)."""

    model_state_dict: dict[str, Tensor]
    optimizer_state_dict: dict[str, Tensor]
    val_loss: float
    epoch: int
    global_step: int
    vocab_size: int


class TrainConfig(TypedDict):
    """Training configuration parameters."""

    seq_len: int
    batch_size: int
    num_epochs: int
    log_every: int
    patience: int
    lr: float
    train_ratio: float
    val_ratio: float
    num_workers: int
    pin_memory: bool
    seed: int


class WandbConfig(TypedDict):
    """Configuration logged to Weights & Biases."""

    # Model architecture
    vocab_size: int
    embed_dim: int
    hidden_dim: int
    num_layers: int
    dropout: float

    # Training settings
    seq_len: int
    batch_size: int
    num_epochs: int
    learning_rate: float
    patience: int

    # Data splits
    train_ratio: float
    val_ratio: float
    test_ratio: float

    # Experiment metadata
    language: str
    language_code: str
    is_finetune: bool
    source_checkpoint: str
    freeze_embed: bool
    device: str
    seed: int


class EpochMetrics(TypedDict):
    """Metrics for a single epoch."""

    epoch: int
    train_loss: float
    train_ppl: float
    val_loss: float
    val_ppl: float
    best_val_loss: float
    learning_rate: float
    epochs_no_improve: int


class RunPaths(TypedDict):
    """Paths and names for a training run."""

    run_name: str
    checkpoint_dir: Path
    vocab_json_path: Path
    checkpoint_best: Path
    source_checkpoint_path: Path


class CorpusSplit(TypedDict):
    """Split corpus text data."""

    train_text: str
    val_text: str
    test_text: str


class VocabData(TypedDict):
    """Vocabulary data from loading or building."""

    stoi: dict[str, int]
    itos: dict[int, str]
    vocab_size: int


class DataLoaders(TypedDict):
    """Container for train/val/test data loaders."""

    train_loader: DataLoader[tuple[Tensor, Tensor]]
    val_loader: DataLoader[tuple[Tensor, Tensor]]
    test_loader: DataLoader[tuple[Tensor, Tensor]]


class ModelSetup(TypedDict):
    """Model, optimizer, and criterion setup."""

    model: CharLSTM
    optimizer: OptimizerProtocol
    criterion: nn.CrossEntropyLoss
    device: torch.device
    checkpoint_save: Path


class TrainState(TypedDict):
    """Mutable training state."""

    global_step: int
    window_sum: float
    window_n: int
    best_val_loss: float
    epochs_no_improve: int


class ParsedArgs(TypedDict):
    """Parsed command-line arguments."""

    lang: str
    from_checkpoint: str | None
    freeze_embed: bool
    epochs: int
    lr: float
    device: str
    seed: int
    corpus_dir: str
    checkpoint_dir: str
    wandb: Literal["offline", "online", "disabled"]


# What an argparse namespace field can hold with this parser's argument
# types: str/int/float converters, store_true booleans, and None defaults.
NamespaceField = str | int | float | bool | None


def _require_str(value: NamespaceField, name: str) -> str:
    """Validate that a namespace field is a str.

    Args:
        value: The field value as argparse delivered it.
        name: Field name, used in the error message.

    Returns:
        The value, typed.

    Raises:
        TypeError: If the value is not a str.
    """
    if not isinstance(value, str):
        msg = f"Expected str for {name}, got {type(value).__name__}"
        raise TypeError(msg)
    return value


def _require_int(value: NamespaceField, name: str) -> int:
    """Validate that a namespace field is an int.

    Args:
        value: The field value as argparse delivered it.
        name: Field name, used in the error message.

    Returns:
        The value, typed.

    Raises:
        TypeError: If the value is not an int.
    """
    if not isinstance(value, int):
        msg = f"Expected int for {name}, got {type(value).__name__}"
        raise TypeError(msg)
    return value


def _require_wandb_mode(value: NamespaceField) -> Literal["offline", "online", "disabled"]:
    """Validate a namespace field as a wandb mode, narrowed to what wandb accepts.

    Written as explicit comparisons rather than a membership test against
    :data:`WANDB_MODES` because ``wandb.init`` types its ``mode`` as a
    ``Literal`` and ``value in WANDB_MODES`` does not narrow a ``str`` to
    one. The alternative is a cast, which asserts the check happened instead
    of performing it.

    The duplication against :data:`WANDB_MODES` -- which argparse and the
    error message use -- cannot drift silently: a mode added there and not
    here raises the moment it is passed, and a test walks every entry.

    Args:
        value: The field value as argparse delivered it.

    Returns:
        The mode, typed as wandb wants it.

    Raises:
        ValueError: If the value is not one of :data:`WANDB_MODES`. Reachable
            from a hand-built namespace, not from the parser, which rejects
            an unknown choice first.
    """
    if value == "offline":
        return "offline"
    if value == "online":
        return "online"
    if value == "disabled":
        return "disabled"
    msg = f"Unknown wandb mode {value!r}; expected one of {WANDB_MODES}"
    raise ValueError(msg)


def _extract_args(args: argparse.Namespace) -> ParsedArgs:
    """Extract and validate arguments from Namespace.

    Args:
        args: Parsed argparse.Namespace.

    Returns:
        TypedDict with validated arguments.

    Raises:
        TypeError: If argument types are incorrect.
        ValueError: If device is not one of DEVICE_CHOICES, or wandb is not
            one of WANDB_MODES.
        NotADirectoryError: If corpus_dir does not name an existing
            directory; the corpus is read unconditionally, so the wrong
            directory should fail here, by argument name, not at read time.
    """
    lang = _require_str(args.lang, "lang")

    from_checkpoint = args.from_checkpoint
    if from_checkpoint is not None and not isinstance(from_checkpoint, str):
        msg = f"Expected str or None for from_checkpoint, got {type(from_checkpoint).__name__}"
        raise TypeError(msg)
    from_checkpoint_typed: str | None = from_checkpoint

    freeze_embed = args.freeze_embed
    if not isinstance(freeze_embed, bool):
        msg = f"Expected bool for freeze_embed, got {type(freeze_embed).__name__}"
        raise TypeError(msg)

    epochs = _require_int(args.epochs, "epochs")

    lr_val = args.lr
    if not isinstance(lr_val, float):
        msg = f"Expected float for lr, got {type(lr_val).__name__}"
        raise TypeError(msg)

    device = _require_str(args.device, "device")
    if device not in DEVICE_CHOICES:
        msg = f"Unknown device {device!r}; expected one of {DEVICE_CHOICES}"
        raise ValueError(msg)

    seed = _require_int(args.seed, "seed")

    corpus_dir = _require_str(args.corpus_dir, "corpus_dir")
    if not Path(corpus_dir).is_dir():
        msg = f"--corpus-dir {corpus_dir!r} is not an existing directory"
        raise NotADirectoryError(msg)

    return {
        "lang": lang,
        "from_checkpoint": from_checkpoint_typed,
        "freeze_embed": freeze_embed,
        "epochs": epochs,
        "lr": lr_val,
        "device": device,
        "seed": seed,
        "corpus_dir": corpus_dir,
        "checkpoint_dir": _require_str(args.checkpoint_dir, "checkpoint_dir"),
        # Read last, so a namespace that is wrong about an earlier field
        # still fails by that field's name rather than by this one.
        "wandb": _require_wandb_mode(args.wandb),
    }


def _resolve_use_cuda(device: str, cuda_available: bool) -> bool:
    """Resolve the --device choice against actual CUDA availability.

    Args:
        device: One of :data:`DEVICE_CHOICES`.
        cuda_available: Result of ``torch.cuda.is_available()``.

    Returns:
        Whether to train on CUDA.

    Raises:
        ValueError: If ``cuda`` was requested but no CUDA device exists.
    """
    if device == "cpu":
        return False
    if device == "cuda":
        if not cuda_available:
            msg = "--device cuda requested but CUDA is not available."
            raise ValueError(msg)
        return True
    return cuda_available


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Optional CLI tokens. ``None`` defers to ``sys.argv``, which
            is what the console entry point wants; a test passes its own
            list instead of reaching in to rebind ``sys.argv``.

    Returns:
        The parsed namespace, for :func:`_extract_args` to validate.
    """
    parser = argparse.ArgumentParser(
        description="Train/fine-tune char-level LSTM on Turkic languages"
    )
    parser.add_argument(
        "--lang",
        type=str,
        required=True,
        choices=list(LANGUAGES.keys()),
        help="Language code to train on (tr, az, kk, ky, uz, ug, fi)",
    )
    parser.add_argument(
        "--from-checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint for fine-tuning",
    )
    parser.add_argument(
        "--freeze-embed",
        action="store_true",
        help="Freeze embedding layer during fine-tuning",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=list(DEVICE_CHOICES),
        default="auto",
        help="Training device: auto picks cuda when available (default: auto)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            f"Seed for weight initialisation, dropout and batch order "
            f"(default: {DEFAULT_SEED}). Measured bit-identical on both "
            f"CPU and this project's CUDA configuration, see "
            f"seed_everything for the measurement and its scope."
        ),
    )
    parser.add_argument(
        "--corpus-dir",
        type=str,
        default=DEFAULT_CORPUS_DIR,
        help=(
            f"Directory holding the cleaned corpora (default: "
            f"{DEFAULT_CORPUS_DIR}). Point at a variant directory to train "
            f"on transformed corpora without touching the released ones."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=DEFAULT_CHECKPOINT_DIR,
        help=(
            f"Directory for checkpoints and vocab files (default: "
            f"{DEFAULT_CHECKPOINT_DIR}). Created if missing. A variant run "
            f"must use its own directory so it cannot overwrite the "
            f"released models."
        ),
    )
    parser.add_argument(
        "--wandb",
        type=str,
        choices=list(WANDB_MODES),
        default="offline",
        help=(
            "How to talk to Weights & Biases (default: offline). offline "
            "writes runs to disk and needs no API key, which is what makes "
            "this work on a compute node; sync them later with `wandb sync`. "
            "online uploads live and requires a key. disabled records "
            "nothing."
        ),
    )
    return parser.parse_args(argv)


@torch.no_grad()
def evaluate(
    model: CharLSTM,
    loader: DataLoader[tuple[Tensor, Tensor]],
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    vocab_size: int,
) -> tuple[float, float]:
    """Evaluate model on a data loader.

    Args:
        model: The model to evaluate.
        loader: DataLoader to evaluate on.
        criterion: Loss function.
        device: Device to run evaluation on.
        vocab_size: Vocabulary size for reshaping logits.

    Returns:
        Tuple of (average_loss, perplexity).
    """
    model.eval()
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x)
        loss_tensor = criterion(logits.view(-1, vocab_size), y.view(-1))
        loss_value: float = loss_tensor.item()
        total_loss += loss_value
        n += 1
    avg_loss = total_loss / max(1, n)
    avg_ppl = math.exp(avg_loss)
    return avg_loss, avg_ppl


def wb_log(data: dict[str, float | int]) -> None:
    """Log metrics to Weights & Biases if active."""
    if wandb.run is not None:
        wandb.log(data)


def wb_config(config: WandbConfig) -> None:
    """Log configuration to Weights & Biases if active."""
    if wandb.run is None:
        return
    # Use setattr to avoid untyped wandb.config.update() call
    for key, value in config.items():
        setattr(wandb.config, key, value)


def compute_gradient_norm(model: CharLSTM) -> float:
    """Compute total gradient norm across all parameters.

    Args:
        model: Model with computed gradients.

    Returns:
        L2 norm of all gradients concatenated.
    """
    total_norm_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2).item()
            total_norm_sq += param_norm * param_norm
    return math.sqrt(total_norm_sq)


def get_learning_rate(optimizer: OptimizerProtocol) -> float:
    """Extract current learning rate from optimizer.

    Args:
        optimizer: Optimizer with param_groups.

    Returns:
        Learning rate from first param group.
    """
    param_groups = optimizer.param_groups
    first_group: dict[str, float] = param_groups[0]
    lr: float = first_group["lr"]
    return lr


def wb_log_epoch_table(epoch_history: list[EpochMetrics]) -> None:
    """Log epoch summary table to Weights & Biases.

    Args:
        epoch_history: List of metrics for each completed epoch.
    """
    if wandb.run is None or len(epoch_history) == 0:
        return

    columns = [
        "epoch",
        "train_loss",
        "train_ppl",
        "val_loss",
        "val_ppl",
        "best_val_loss",
        "learning_rate",
        "epochs_no_improve",
    ]

    data: list[list[float | int]] = []
    for metrics in epoch_history:
        row: list[float | int] = [
            metrics["epoch"],
            metrics["train_loss"],
            metrics["train_ppl"],
            metrics["val_loss"],
            metrics["val_ppl"],
            metrics["best_val_loss"],
            metrics["learning_rate"],
            metrics["epochs_no_improve"],
        ]
        data.append(row)

    table = wandb.Table(columns=columns, data=data)
    wandb.log({"epoch_summary": table})


def next_checkpoint_path(base: Path) -> Path:
    """Find next available checkpoint path with .ft{n} suffix.

    Args:
        base: Base checkpoint path.

    Returns:
        Path that doesn't exist yet.
    """
    if not base.exists():
        return base
    stem, suffix = base.stem, base.suffix
    i = 1
    while True:
        cand = base.with_name(f"{stem}.ft{i}{suffix}")
        if not cand.exists():
            return cand
        i += 1


def build_train_config(args: ParsedArgs, use_cuda: bool) -> TrainConfig:
    """Build training configuration with GPU optimization.

    Args:
        args: Parsed command-line arguments.
        use_cuda: Whether CUDA is available.

    Returns:
        Training configuration dictionary.
    """
    return {
        "seq_len": 100,
        "batch_size": 256 if use_cuda else 64,
        "num_epochs": args["epochs"],
        "log_every": 100,
        "patience": 1,
        "lr": args["lr"],
        "train_ratio": 0.70,
        "val_ratio": 0.15,
        # The dataset is in-memory tensor slicing, so worker processes add no
        # throughput -- and on Windows they allocate shared file mappings that
        # fail under memory pressure (error 1455 in DataLoader workers).
        "num_workers": 0,
        "pin_memory": use_cuda,
        "seed": args["seed"],
    }


def _load_checkpoint_state_dict(
    checkpoint_path: Path,
    device: torch.device,
) -> dict[str, Tensor]:
    """Load model state dict from checkpoint file.

    Internal _load* function for checkpoint loading.

    Args:
        checkpoint_path: Path to checkpoint file.
        device: Device to load tensors to.

    Returns:
        Model state dictionary.

    Raises:
        FileNotFoundError: If checkpoint file doesn't exist.
    """
    # Use typed torch.load via Protocol
    load_fn = _get_torch_load()
    device_str = str(device)

    # Load as raw state dict (weights_only=True for security)
    state_dict: dict[str, Tensor] = load_fn(
        str(checkpoint_path), map_location=device_str, weights_only=True
    )
    return state_dict


def save_checkpoint(
    path: Path,
    model: CharLSTM,
    optimizer: OptimizerProtocol,
    val_loss: float,
    epoch: int,
    global_step: int,
    vocab_size: int,
) -> None:
    """Save model checkpoint.

    Saves only the model state dict for security (weights_only=True compatible).
    Metadata (optimizer, val_loss, epoch, etc.) is not persisted.

    Args:
        path: Output path.
        model: Model to save.
        optimizer: Optimizer to save (unused, kept for API compatibility).
        val_loss: Validation loss at this checkpoint (unused, kept for API).
        epoch: Current epoch number (unused, kept for API).
        global_step: Current global step (unused, kept for API).
        vocab_size: Vocabulary size (unused, kept for API).
    """
    # Save only model state dict for security (weights_only=True compatible)
    # Unused parameters kept for API stability
    _ = optimizer, val_loss, epoch, global_step, vocab_size
    state_dict: dict[str, Tensor] = model.state_dict()
    torch.save(state_dict, path)


def resume_state_path(checkpoint_save: Path) -> Path:
    """Derive the resume-state path that pairs with a checkpoint path.

    Kept separate from the best-model checkpoint on purpose: downstream
    consumers (``scripts/zero_shot_eval.py``) load that file as a bare state
    dict with ``strict=True``, so its format must not change.

    Args:
        checkpoint_save: Path the best-model checkpoint is written to.

    Returns:
        Sibling path holding the full resume state.
    """
    return checkpoint_save.with_name(checkpoint_save.name + ".resume")


def save_resume_state(
    path: Path,
    model: ResumableModelProtocol,
    optimizer: OptimizerProtocol,
    epoch: int,
    state: TrainState,
    vocab_size: int,
) -> None:
    """Persist everything needed to resume training after an interruption.

    Distinct from :func:`save_checkpoint`, which writes only the BEST model's
    weights for evaluation. This writes the LAST COMPLETED epoch's full state,
    every epoch, because an interrupted run must restart from where it stopped
    rather than from its last improvement. On a preemptible queue (HPC3's
    ``free-gpu`` partition kills jobs to free resources for allocated work)
    that difference is the whole game.

    Restoring weights alone would not be a resume. Adam's moment estimates
    would be lost, producing a loss spike and a trajectory that no longer
    matches the interrupted run, and the RNG stream would restart, so the run
    would not be reproducible across the interruption either.

    The write is atomic: a kill during ``torch.save`` leaves the previous
    resume state intact instead of a truncated file.

    Args:
        path: Destination for the resume state.
        model: Model whose weights to persist.
        optimizer: Optimizer whose moment estimates to persist.
        epoch: Index of the epoch just completed (0-based).
        state: Mutable training state (best loss, patience counter, step).
        vocab_size: Vocabulary size; checked on restore.
    """
    cuda_states: list[Tensor] = (
        list(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else []
    )
    payload: ResumePayload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": state["global_step"],
        "best_val_loss": state["best_val_loss"],
        "epochs_no_improve": state["epochs_no_improve"],
        "vocab_size": vocab_size,
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": cuda_states,
        # JSON rather than the raw tuple: random.getstate() nests a tuple of
        # ints, and the payload must stay loadable under weights_only=True.
        "rng_python_json": json.dumps(random.getstate()),
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_resume_state(
    path: Path,
    model: ResumableModelProtocol,
    optimizer: OptimizerProtocol,
    device: torch.device,
    state: TrainState,
    vocab_size: int,
) -> int:
    """Restore an interrupted run in place and report where to continue.

    A missing file means a fresh run, not an error, so callers can invoke this
    unconditionally.

    Args:
        path: Resume state written by :func:`save_resume_state`.
        model: Model to restore weights into.
        optimizer: Optimizer to restore moment estimates into.
        device: Device to map tensors onto.
        state: Mutable training state, updated in place.
        vocab_size: Vocabulary size the caller is about to train with.

    Returns:
        Epoch index to start from: 0 when there is nothing to resume,
        otherwise one past the last completed epoch.

    Raises:
        ValueError: If the checkpoint's vocabulary size differs from the
            caller's. Resuming under a different configuration would silently
            produce a run that is neither the old one nor a clean new one.
    """
    if not path.exists():
        return 0

    payload = _get_resume_load()(str(path), map_location=str(device), weights_only=True)

    saved_vocab = payload["vocab_size"]
    if saved_vocab != vocab_size:
        raise ValueError(
            f"cannot resume {path}: checkpoint has vocab_size {saved_vocab}, "
            f"this run has {vocab_size}"
        )

    model.load_state_dict(payload["model_state"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state"])

    state["global_step"] = payload["global_step"]
    state["best_val_loss"] = payload["best_val_loss"]
    state["epochs_no_improve"] = payload["epochs_no_improve"]

    # `.cpu()` is not defensive, it undoes something map_location did. The
    # load above maps EVERY tensor in the payload onto `device`, which is
    # right for weights and wrong for these: an RNG state is metadata, and
    # both `torch.set_rng_state` and `torch.cuda.set_rng_state_all` document
    # their argument as a `torch.ByteTensor`, meaning a CPU one. Resuming on
    # a GPU therefore handed them a CUDA tensor and raised
    #
    #     TypeError: RNG state must be a torch.ByteTensor
    #
    # which killed `bases-r1-ky` 25 seconds into its resume on 2026-08-28,
    # after it had already survived a preemption with 1189 seconds of work
    # checkpointed. It cannot reproduce on CPU -- map_location is "cpu" there
    # and the states never move -- which is why a suite at 100% coverage
    # never saw it, and why the whole checkpoint-and-resume strategy this
    # cluster work depends on had never actually been exercised end to end.
    torch.set_rng_state(payload["rng_torch"].cpu())
    cuda_states = payload["rng_cuda"]
    if cuda_states and torch.cuda.is_available():
        # Same origin, same documented contract. Not observed only because
        # the line above raises first.
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
    version, internal, gauss = json.loads(payload["rng_python_json"])
    random.setstate((version, tuple(internal), gauss))

    return payload["epoch"] + 1


def print_config(
    lang_name: str,
    lang_code: str,
    is_finetune: bool,
    checkpoint_path: Path,
    device: str,
    config: TrainConfig,
    freeze_embed: bool,
    output_path: Path,
) -> None:
    """Print training configuration."""
    log_header("Training config")
    log_config("Language", f"{lang_name} ({lang_code})")
    mode = f"Fine-tune from {checkpoint_path}" if is_finetune else "Train from scratch"
    log_config("Mode", mode)
    log_config("Device", device)
    log_config("Batch size", config["batch_size"])
    log_config("Workers", config["num_workers"])
    log_config("Pin memory", config["pin_memory"])
    log_config("Epochs", config["num_epochs"])
    log_config("LR", config["lr"])
    log_config("Seed", config["seed"])
    log_config("Freeze embed", freeze_embed)
    log_config("Output", str(output_path))


def build_run_paths(
    lang_code: str,
    from_checkpoint: str | None,
    checkpoint_dir: Path,
) -> RunPaths:
    """Build run name, checkpoint and per-language vocab paths.

    The vocab path is per-language: from-scratch runs write
    ``{lang_code}_vocab.json``; fine-tune runs read the source's
    ``{base_name}_vocab.json`` (the model's vocabulary is inherited and
    must not be rebuilt, since the embedding layer is sized to it).

    Args:
        lang_code: Language code being trained (e.g., 'tr').
        from_checkpoint: Optional path to source checkpoint for fine-tuning.
        checkpoint_dir: Directory for checkpoints and vocab files. A
            fine-tune run reads the inherited vocab from this directory,
            so source checkpoint and vocab must live together.

    Returns:
        RunPaths with all path information.
    """

    if from_checkpoint is not None:
        checkpoint_path_str: str = from_checkpoint
        base_name = Path(checkpoint_path_str).stem.replace("_best", "")
        run_name = f"{base_name}->{lang_code}"
        checkpoint_name = f"{base_name}_to_{lang_code}.pt"
        source_checkpoint_path = Path(checkpoint_path_str)
        vocab_json_path = checkpoint_dir / f"{base_name}_vocab.json"
    else:
        run_name = f"{lang_code}-train"
        checkpoint_name = f"{lang_code}_best.pt"
        source_checkpoint_path = checkpoint_dir / checkpoint_name
        vocab_json_path = checkpoint_dir / f"{lang_code}_vocab.json"

    checkpoint_best = checkpoint_dir / checkpoint_name

    return {
        "run_name": run_name,
        "checkpoint_dir": checkpoint_dir,
        "vocab_json_path": vocab_json_path,
        "checkpoint_best": checkpoint_best,
        "source_checkpoint_path": source_checkpoint_path,
    }


def load_and_split_corpus(data_path: Path, config: TrainConfig) -> CorpusSplit:
    """Load corpus and split into train/val/test.

    Args:
        data_path: Path to corpus file.
        config: Training configuration with split ratios.

    Returns:
        CorpusSplit with train, val, test text.
    """
    log_info(f"Loading data from {data_path}...")
    text = data_path.read_text(encoding="utf-8")[:10_000_000]
    total_chars = len(text)
    train_idx = int(total_chars * config["train_ratio"])
    val_idx = int(total_chars * (config["train_ratio"] + config["val_ratio"]))

    train_text = text[:train_idx]
    val_text = text[train_idx:val_idx]
    test_text = text[val_idx:]

    log_config("Loaded", f"{total_chars:,} chars total")
    log_config("Train", f"{len(train_text):,} chars")
    log_config("Val", f"{len(val_text):,} chars")
    log_config("Test", f"{len(test_text):,} chars")

    return {"train_text": train_text, "val_text": val_text, "test_text": test_text}


def setup_vocab(
    corpus: CorpusSplit,
    is_finetune: bool,
    vocab_json_path: Path,
) -> VocabData:
    """Load the source vocab (fine-tune) or build and save a new one (from-scratch).

    Args:
        corpus: Split corpus data, used only when building a new vocab.
        is_finetune: Whether this is a fine-tuning run inheriting a source vocab.
        vocab_json_path: For fine-tune, the source vocab to load. For
            from-scratch, the destination to save the newly built vocab.

    Returns:
        VocabData with stoi, itos, and vocab_size.

    Raises:
        FileNotFoundError: If is_finetune and ``vocab_json_path`` does not exist.
            Fine-tuning requires the inherited vocab; the embedding layer is
            sized to it and there is no safe fallback.
    """
    if is_finetune:
        if not vocab_json_path.exists():
            msg = (
                f"Fine-tuning requires the source vocab at {vocab_json_path}; "
                f"missing. Run scripts.recover_vocabs to reconstruct lost vocabs."
            )
            raise FileNotFoundError(msg)
        log_info(f"Loading vocab from {vocab_json_path}...")
        stoi, itos, vocab_size, _ = load_vocab_json(vocab_json_path)
    else:
        log_info("Building vocab from training text...")
        full_text = corpus["train_text"] + corpus["val_text"] + corpus["test_text"]
        stoi, itos, vocab_size = build_vocab_with_unk(full_text)
        save_vocab_json(itos, vocab_json_path)

    log_config("Vocab size", vocab_size)
    return {"stoi": stoi, "itos": itos, "vocab_size": vocab_size}


def create_dataloaders(
    corpus: CorpusSplit,
    stoi: dict[str, int],
    config: TrainConfig,
    generator: torch.Generator,
) -> DataLoaders:
    """Create train/val/test data loaders.

    Args:
        corpus: Split corpus data.
        stoi: String-to-index vocabulary mapping.
        config: Training configuration.
        generator: Seeded generator driving the training shuffle. Only the
            training loader shuffles, so only it takes one; the other two
            read their dataset in order and are reproducible already.

    Returns:
        DataLoaders with train, val, test loaders.
    """
    log_info("Creating data loaders...")

    train_dataset = CharDataset(corpus["train_text"], stoi, config["seq_len"])
    val_dataset = CharDataset(corpus["val_text"], stoi, config["seq_len"])
    test_dataset = CharDataset(corpus["test_text"], stoi, config["seq_len"])

    train_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
        generator=generator,
    )
    val_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
    )
    test_loader: DataLoader[tuple[Tensor, Tensor]] = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=config["pin_memory"],
    )

    log_config("Train batches", f"{len(train_loader):,}")
    log_config("Val batches", f"{len(val_loader):,}")

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }


def setup_model_and_optimizer(
    vocab_size: int,
    config: TrainConfig,
    is_finetune: bool,
    checkpoint_best: Path,
    source_checkpoint_path: Path,
    freeze_embed: bool,
    use_cuda: bool,
) -> ModelSetup:
    """Create model, optimizer, criterion, and load checkpoint if fine-tuning.

    Args:
        vocab_size: Vocabulary size.
        config: Training configuration.
        is_finetune: Whether this is a fine-tuning run.
        checkpoint_best: Path to save best checkpoint.
        source_checkpoint_path: Path to source checkpoint for fine-tuning.
        freeze_embed: Whether to freeze embedding layer.
        use_cuda: Whether to place the model on CUDA (resolved by the
            caller from the --device argument).

    Returns:
        ModelSetup with model, optimizer, criterion, device, and save path.

    Raises:
        FileNotFoundError: If fine-tuning but checkpoint not found.
    """
    device = torch.device("cuda" if use_cuda else "cpu")

    log_subheader("Model config")
    log_config("Device", str(device))
    log_config("Embed dim", EMBED_DIM)
    log_config("Hidden dim", HIDDEN_DIM)
    log_config("Layers", NUM_LAYERS)

    model = CharLSTM(vocab_size, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, dropout=DROPOUT).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    log_config("Parameters", f"{num_params:,}")

    lr = config["lr"]
    if is_finetune:
        lr = min(lr, 5e-5)

    optimizer = _create_optimizer(model, lr)
    criterion = nn.CrossEntropyLoss()
    log_config("Optimizer", f"Adam (lr={lr})")

    checkpoint_save = checkpoint_best
    if is_finetune:
        checkpoint_save = next_checkpoint_path(checkpoint_best)
        log_info(f"[FT] Will save fine-tuned checkpoint to: {checkpoint_save}")

    if is_finetune and source_checkpoint_path.exists():
        log_info(f"Loading checkpoint from {source_checkpoint_path}")
        state_dict = _load_checkpoint_state_dict(source_checkpoint_path, device)
        embed_rows = int(state_dict["embedding.weight"].shape[0])
        if embed_rows != vocab_size:
            msg = (
                f"Vocab/checkpoint size mismatch: vocab_size={vocab_size} but "
                f"{source_checkpoint_path} embedding has {embed_rows} rows. "
                f"Run scripts.recover_vocabs so each *_best.pt has its paired "
                f"*_vocab.json next to it."
            )
            raise ValueError(msg)
        model.load_state_dict(state_dict, strict=True)
        log_info("Loaded model weights for fine-tuning.")
    elif is_finetune:
        msg = f"Checkpoint not found at {source_checkpoint_path}"
        raise FileNotFoundError(msg)

    if freeze_embed:
        for p in model.embedding.parameters():
            p.requires_grad = False
        log_info("Embedding layer frozen.")

    return {
        "model": model,
        "optimizer": optimizer,
        "criterion": criterion,
        "device": device,
        "checkpoint_save": checkpoint_save,
    }


def train_epoch(
    epoch: int,
    num_epochs: int,
    model: CharLSTM,
    train_loader: DataLoader[tuple[Tensor, Tensor]],
    val_loader: DataLoader[tuple[Tensor, Tensor]],
    optimizer: OptimizerProtocol,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    vocab_size: int,
    config: TrainConfig,
    state: TrainState,
    checkpoint_save: Path,
) -> tuple[bool, EpochMetrics]:
    """Run a single training epoch with validation.

    Args:
        epoch: Current epoch number (0-indexed).
        num_epochs: Total number of epochs.
        model: Model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        optimizer: Optimizer.
        criterion: Loss function.
        device: Device to train on.
        vocab_size: Vocabulary size.
        config: Training configuration.
        state: Mutable training state (updated in place).
        checkpoint_save: Path to save checkpoint.

    Returns:
        Tuple of (should_continue, epoch_metrics).
        should_continue is False if early stopping triggered.
        epoch_metrics contains summary for W&B table.
    """
    log_epoch_start(epoch, num_epochs)
    model.train()

    lr = get_learning_rate(optimizer)
    epoch_train_loss = 0.0
    epoch_train_steps = 0

    num_batches = len(train_loader)
    for step, batch in enumerate(train_loader):
        x, y = batch
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits, _ = model(x)
        loss_tensor = criterion(logits.view(-1, vocab_size), y.view(-1))
        loss_tensor.backward()

        # Compute gradient norm before clipping
        grad_norm = compute_gradient_norm(model)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_value: float = loss_tensor.item()
        epoch_train_loss += loss_value
        epoch_train_steps += 1
        state["global_step"] += 1
        state["window_sum"] += loss_value
        state["window_n"] += 1

        log_every = config["log_every"]
        is_last_step = step == num_batches - 1
        is_log_step = (state["global_step"] % log_every == 0) or is_last_step
        if is_log_step:
            avg_loss = state["window_sum"] / state["window_n"]
            avg_ppl = math.exp(avg_loss)
            wb_log(
                {
                    "train_loss": avg_loss,
                    "train_ppl": avg_ppl,
                    "grad_norm": grad_norm,
                    "learning_rate": lr,
                    "global_step": state["global_step"],
                    "epoch": epoch + 1,
                }
            )
            pct = 100 * (step + 1) / num_batches
            log_progress(epoch, num_epochs, state["global_step"], pct, avg_loss, avg_ppl)
            state["window_sum"], state["window_n"] = 0.0, 0

    # Compute epoch-level train metrics
    epoch_avg_train_loss = epoch_train_loss / max(1, epoch_train_steps)
    epoch_avg_train_ppl = math.exp(epoch_avg_train_loss)

    # Validation
    log_epoch_val(epoch, num_epochs)
    val_loss, val_ppl = evaluate(model, val_loader, criterion, device, vocab_size)
    wb_log(
        {
            "val_loss": val_loss,
            "val_ppl": val_ppl,
            "best_val_loss": min(state["best_val_loss"], val_loss),
            "epochs_no_improve": state["epochs_no_improve"],
            "epoch": epoch + 1,
            "global_step": state["global_step"],
        }
    )
    log_epoch_result(epoch, num_epochs, val_loss, val_ppl)

    # Save best
    if val_loss < state["best_val_loss"]:
        state["best_val_loss"] = val_loss
        state["epochs_no_improve"] = 0
        save_checkpoint(
            path=checkpoint_save,
            model=model,
            optimizer=optimizer,
            val_loss=val_loss,
            epoch=epoch,
            global_step=state["global_step"],
            vocab_size=vocab_size,
        )
        log_saved(str(checkpoint_save))
    else:
        state["epochs_no_improve"] += 1
        patience = config["patience"]
        log_no_improvement(state["epochs_no_improve"], patience)
        if state["epochs_no_improve"] >= patience:
            log_early_stopping()
            # Return metrics even on early stop
            epoch_metrics: EpochMetrics = {
                "epoch": epoch + 1,
                "train_loss": epoch_avg_train_loss,
                "train_ppl": epoch_avg_train_ppl,
                "val_loss": val_loss,
                "val_ppl": val_ppl,
                "best_val_loss": state["best_val_loss"],
                "learning_rate": lr,
                "epochs_no_improve": state["epochs_no_improve"],
            }
            return False, epoch_metrics

    # Build epoch metrics for summary table
    epoch_metrics = {
        "epoch": epoch + 1,
        "train_loss": epoch_avg_train_loss,
        "train_ppl": epoch_avg_train_ppl,
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "best_val_loss": state["best_val_loss"],
        "learning_rate": lr,
        "epochs_no_improve": state["epochs_no_improve"],
    }

    return True, epoch_metrics


def run_final_evaluation(
    model: CharLSTM,
    test_loader: DataLoader[tuple[Tensor, Tensor]],
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
    vocab_size: int,
    checkpoint_save: Path,
    checkpoint_best: Path,
) -> None:
    """Run final evaluation on test set.

    Args:
        model: Model to evaluate.
        test_loader: Test data loader.
        criterion: Loss function.
        device: Device to run on.
        vocab_size: Vocabulary size.
        checkpoint_save: Path to saved checkpoint.
        checkpoint_best: Fallback checkpoint path.
    """
    log_header("Training complete. Running final evaluation...")
    best_path = checkpoint_save if checkpoint_save.exists() else checkpoint_best
    state_dict = _load_checkpoint_state_dict(best_path, device)
    model.load_state_dict(state_dict)

    test_loss, test_ppl = evaluate(model, test_loader, criterion, device, vocab_size)
    wb_log({"test_loss": test_loss, "test_ppl": test_ppl})
    log_final_results(test_loss, test_ppl)


def main() -> None:
    """Main training entry point."""
    raw_args = parse_args()
    args = _extract_args(raw_args)

    # Get language config
    lang_name = LANGUAGES[args["lang"]]
    data_path = corpus_file(Path(args["corpus_dir"]), args["lang"])
    is_finetune = args["from_checkpoint"] is not None

    # Build paths
    paths = build_run_paths(args["lang"], args["from_checkpoint"], Path(args["checkpoint_dir"]))
    # The mode is passed rather than left to wandb's own default, which is
    # "online" and therefore "prompt for an API key". See WANDB_MODES.
    wandb.init(project="char-level-lstm", name=paths["run_name"], mode=args["wandb"])

    # Build configuration
    use_cuda = _resolve_use_cuda(args["device"], torch.cuda.is_available())
    device_str = "cuda" if use_cuda else "cpu"
    config = build_train_config(args, use_cuda)

    # Before anything that draws on a random number: the weights are
    # initialised inside setup_model_and_optimizer and the batch order is
    # fixed when the training loader is built, both of which come later.
    generator = seed_everything(config["seed"])

    # Load and prepare data (needed for vocab_size in wandb config)
    paths["checkpoint_dir"].mkdir(parents=True, exist_ok=True)
    corpus = load_and_split_corpus(data_path, config)
    vocab = setup_vocab(corpus, is_finetune, paths["vocab_json_path"])

    # Log comprehensive config to W&B
    source_ckpt = args["from_checkpoint"] if args["from_checkpoint"] is not None else ""
    wandb_cfg: WandbConfig = {
        # Model architecture
        "vocab_size": vocab["vocab_size"],
        "embed_dim": EMBED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        # Training settings
        "seq_len": config["seq_len"],
        "batch_size": config["batch_size"],
        "num_epochs": config["num_epochs"],
        "learning_rate": config["lr"],
        "patience": config["patience"],
        # Data splits
        "train_ratio": config["train_ratio"],
        "val_ratio": config["val_ratio"],
        "test_ratio": 1.0 - config["train_ratio"] - config["val_ratio"],
        # Experiment metadata
        "language": lang_name,
        "language_code": args["lang"],
        "is_finetune": is_finetune,
        "source_checkpoint": source_ckpt,
        "freeze_embed": args["freeze_embed"],
        "device": device_str,
        "seed": config["seed"],
    }
    wb_config(wandb_cfg)

    print_config(
        lang_name=lang_name,
        lang_code=args["lang"],
        is_finetune=is_finetune,
        checkpoint_path=paths["source_checkpoint_path"],
        device=device_str,
        config=config,
        freeze_embed=args["freeze_embed"],
        output_path=paths["checkpoint_best"],
    )

    loaders = create_dataloaders(corpus, vocab["stoi"], config, generator)

    # Setup model
    model_setup = setup_model_and_optimizer(
        vocab_size=vocab["vocab_size"],
        config=config,
        is_finetune=is_finetune,
        checkpoint_best=paths["checkpoint_best"],
        source_checkpoint_path=paths["source_checkpoint_path"],
        freeze_embed=args["freeze_embed"],
        use_cuda=use_cuda,
    )

    # Training loop
    state: TrainState = {
        "global_step": 0,
        "window_sum": 0.0,
        "window_n": 0,
        "best_val_loss": float("inf"),
        "epochs_no_improve": 0,
    }

    epoch_history: list[EpochMetrics] = []
    num_epochs = config["num_epochs"]
    batches = len(loaders["train_loader"])

    # Resume an interrupted run if its state is on disk. Written after every
    # epoch below, so a killed job restarts from the last COMPLETED epoch --
    # not from its last improvement, and not from zero. Returns 0 when there
    # is nothing to resume.
    resume_path = resume_state_path(model_setup["checkpoint_save"])
    start_epoch = load_resume_state(
        path=resume_path,
        model=model_setup["model"],
        optimizer=model_setup["optimizer"],
        device=model_setup["device"],
        state=state,
        vocab_size=vocab["vocab_size"],
    )
    if start_epoch > 0:
        # epoch_history starts empty on a resume, so the W&B summary table
        # covers only the epochs this process ran. The checkpoints and the
        # metrics stream are complete; the table is not.
        log_info(f"Resuming from epoch {start_epoch} ({resume_path})")

    log_header(f"Starting training: {num_epochs} epochs, {batches} batches/epoch")

    for epoch in range(start_epoch, num_epochs):
        should_continue, epoch_metrics = train_epoch(
            epoch=epoch,
            num_epochs=num_epochs,
            model=model_setup["model"],
            train_loader=loaders["train_loader"],
            val_loader=loaders["val_loader"],
            optimizer=model_setup["optimizer"],
            criterion=model_setup["criterion"],
            device=model_setup["device"],
            vocab_size=vocab["vocab_size"],
            config=config,
            state=state,
            checkpoint_save=model_setup["checkpoint_save"],
        )
        epoch_history.append(epoch_metrics)
        # Written every epoch, including epochs that did not improve: the
        # point is to survive a kill, and a kill does not wait for progress.
        save_resume_state(
            path=resume_path,
            model=model_setup["model"],
            optimizer=model_setup["optimizer"],
            epoch=epoch,
            state=state,
            vocab_size=vocab["vocab_size"],
        )
        if not should_continue:
            break

    # Log epoch summary table to W&B
    wb_log_epoch_table(epoch_history)

    # Final evaluation
    run_final_evaluation(
        model=model_setup["model"],
        test_loader=loaders["test_loader"],
        criterion=model_setup["criterion"],
        device=model_setup["device"],
        vocab_size=vocab["vocab_size"],
        checkpoint_save=model_setup["checkpoint_save"],
        checkpoint_best=paths["checkpoint_best"],
    )

    # Last, because it digests the checkpoint and the checkpoint is not final
    # until the evaluation above has run.
    record_path = record_training_run(
        checkpoint=paths["checkpoint_best"],
        corpus_path=data_path,
        best_val_loss=state["best_val_loss"],
        vocab_size=vocab["vocab_size"],
        epochs_run=len(epoch_history),
        gpu_model=torch.cuda.get_device_name(0) if use_cuda else NO_VALUE,
        driver_version=(
            torch.version.cuda if use_cuda and torch.version.cuda is not None else NO_VALUE
        ),
    )
    log_info(f"Wrote {record_path}")


if __name__ == "__main__":
    main()
