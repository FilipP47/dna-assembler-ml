"""Tests for the --cov_mode and --joint model variants (REQ038, REQ039).

``tests/legacy/mv1_pre_variants.py`` is a frozen copy of ``models/mv1.py``
without the variants; the default model must match it bit for bit.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from data.dataset import one_hot, one_hot_right
from models.mv1 import (
    BRANCH_COV_DIM,
    JOINT_WINDOW,
    PAIR_FEAT_DIM,
    JointPathEncoder,
    Mv1JunctionModel,
    pair_cov_features,
)
from tests.legacy.mv1_pre_variants import Mv1JunctionModel as LegacyMv1

ARCH_OPTIONS = [
    {},
    {"width_mult": 1.5, "n_blocks": 4},
    {"residual": True, "n_blocks": 2},
    {"scorer_batchnorm": True, "dropout": 0.1},
]


def _inputs(
    cov_dim: int, batch: int = 6, ctx_len: int = 150, br_len: int = 100
) -> tuple[torch.Tensor, ...]:
    """Random inputs; coverage columns are positive like real coverages."""
    gen = torch.Generator().manual_seed(1)
    return (
        torch.rand(batch, 4, ctx_len, generator=gen),
        torch.rand(batch, 4, br_len, generator=gen),
        torch.rand(batch, 4, br_len, generator=gen),
        torch.rand(batch, cov_dim, generator=gen) * 50,
    )


def _swap(cov: torch.Tensor) -> torch.Tensor:
    """Swap the branch-A and branch-B coverage columns."""
    return cov[:, [1, 0, 2, 3]]


@pytest.mark.parametrize("cov_dim", [0, 6])
@pytest.mark.parametrize("options", ARCH_OPTIONS)
def test_default_variant_matches_pre_variant_model(cov_dim: int, options: dict) -> None:
    """Without the variant options: same names, weights and outputs as the frozen MV1."""
    torch.manual_seed(3)
    legacy = LegacyMv1(cov_feat_dim=cov_dim, **options)
    torch.manual_seed(3)
    model = Mv1JunctionModel(cov_feat_dim=cov_dim, **options)

    legacy_sd, new_sd = legacy.state_dict(), model.state_dict()
    assert list(new_sd) == list(legacy_sd)
    assert all(torch.equal(new_sd[k], legacy_sd[k]) for k in legacy_sd)

    inputs = _inputs(cov_dim)
    for train_mode in (True, False):
        legacy.train(train_mode)
        model.train(train_mode)
        torch.manual_seed(9)
        expected = legacy(*inputs)
        rng_after_legacy = torch.rand(3)
        torch.manual_seed(9)
        got = model(*inputs)
        rng_after_new = torch.rand(3)
        assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])
        # The default model must leave the global RNG where the frozen copy does.
        assert torch.equal(rng_after_new, rng_after_legacy)


def test_pair_cov_features_values() -> None:
    """Own/other log coverage, the share (0.5 for 0/0), log total and ratio."""
    cov = torch.tensor([[3.0, 1.0, 40.0, 0.75], [0.0, 0.0, 0.0, 0.0]])
    feats = pair_cov_features(cov, own=0, other=1)
    expected = torch.tensor(
        [
            [
                torch.log1p(torch.tensor(3.0)) / 10,
                torch.log1p(torch.tensor(1.0)) / 10,
                0.75,
                torch.log1p(torch.tensor(40.0)) / 10,
                0.75,
            ],
            [0.0, 0.0, 0.5, 0.0, 0.0],
        ]
    )
    assert feats.shape == (2, PAIR_FEAT_DIM)
    assert torch.allclose(feats, expected)
    assert torch.allclose(
        pair_cov_features(cov, own=1, other=0)[0, 2], torch.tensor(0.25)
    )


def test_pair_scorer_input_size() -> None:
    """pair: the scorer gets 5 coverage values per path, logit: none."""
    pair = Mv1JunctionModel(cov_feat_dim=BRANCH_COV_DIM, cov_mode="pair")
    logit = Mv1JunctionModel(cov_feat_dim=BRANCH_COV_DIM, cov_mode="logit")
    assert pair.scorer[0].in_features == 128 + PAIR_FEAT_DIM
    assert logit.scorer[0].in_features == 128
    assert logit.cov_weight.shape == (1,) and logit.cov_weight.item() == 0.0
    assert not hasattr(pair, "cov_weight")


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("cov_mode", ["pair", "logit"])
def test_swapping_branches_swaps_scores(cov_mode: str, joint: bool) -> None:
    """sim_a(ctx, a, b) == sim_b(ctx, b, a) when the coverages are swapped too."""
    torch.manual_seed(0)
    model = Mv1JunctionModel(
        cov_feat_dim=BRANCH_COV_DIM, cov_mode=cov_mode, joint=joint
    )
    if cov_mode == "logit":
        with torch.no_grad():
            model.cov_weight.fill_(0.7)
    model.eval()
    ctx, a, b, cov = _inputs(BRANCH_COV_DIM, ctx_len=64 if joint else 150, br_len=64)
    sim_a, sim_b = model(ctx, a, b, cov)
    swap_a, swap_b = model(ctx, b, a, _swap(cov))
    assert torch.allclose(sim_a, swap_b, atol=1e-6)
    assert torch.allclose(sim_b, swap_a, atol=1e-6)
    assert not torch.allclose(sim_a, sim_b)


@pytest.mark.parametrize("options", ARCH_OPTIONS)
def test_logit_with_zero_weight_equals_no_cov_model(options: dict) -> None:
    """logit with w = 0 gives the scores of the same model without coverage."""
    torch.manual_seed(5)
    no_cov = Mv1JunctionModel(cov_feat_dim=0, **options)
    torch.manual_seed(5)
    logit = Mv1JunctionModel(cov_feat_dim=BRANCH_COV_DIM, cov_mode="logit", **options)
    shared = {k: v for k, v in logit.state_dict().items() if k != "cov_weight"}
    assert list(shared) == list(no_cov.state_dict())
    assert all(torch.equal(v, no_cov.state_dict()[k]) for k, v in shared.items())

    ctx, a, b, cov = _inputs(BRANCH_COV_DIM)
    for train_mode in (True, False):
        no_cov.train(train_mode)
        logit.train(train_mode)
        torch.manual_seed(2)
        expected = no_cov(ctx, a, b, torch.zeros(ctx.shape[0], 0))
        torch.manual_seed(2)
        got = logit(ctx, a, b, cov)
        assert torch.equal(got[0], expected[0]) and torch.equal(got[1], expected[1])


def test_logit_adds_weighted_log_coverage() -> None:
    """score = scorer(...) + w * log1p(cov_own)."""
    torch.manual_seed(5)
    model = Mv1JunctionModel(cov_feat_dim=BRANCH_COV_DIM, cov_mode="logit").eval()
    ctx, a, b, cov = _inputs(BRANCH_COV_DIM)
    base_a, base_b = model(ctx, a, b, cov)
    with torch.no_grad():
        model.cov_weight.fill_(2.0)
    sim_a, sim_b = model(ctx, a, b, cov)
    assert torch.allclose(sim_a, base_a + 2.0 * torch.log1p(cov[:, 0]))
    assert torch.allclose(sim_b, base_b + 2.0 * torch.log1p(cov[:, 1]))


def test_cov_dropout_zeroes_whole_rows_in_training_only() -> None:
    """Training: each row keeps or loses its w*log1p term; eval: no dropout."""
    torch.manual_seed(5)
    plain = Mv1JunctionModel(cov_feat_dim=BRANCH_COV_DIM, cov_mode="logit", dropout=0.0)
    dropped = Mv1JunctionModel(
        cov_feat_dim=BRANCH_COV_DIM, cov_mode="logit", dropout=0.0, cov_dropout=0.5
    )
    with torch.no_grad():
        plain.cov_weight.fill_(1.0)
    dropped.load_state_dict(plain.state_dict())
    ctx, a, b, cov = _inputs(BRANCH_COV_DIM, batch=64)

    plain.eval()
    dropped.eval()
    assert torch.equal(plain(ctx, a, b, cov)[0], dropped(ctx, a, b, cov)[0])

    plain.train()
    dropped.train()
    torch.manual_seed(0)
    full_a, full_b = plain(ctx, a, b, cov)
    torch.manual_seed(0)
    got_a, got_b = dropped(ctx, a, b, cov)
    bonus_a, bonus_b = torch.log1p(cov[:, 0]), torch.log1p(cov[:, 1])
    lost_a = torch.isclose(got_a, full_a - bonus_a, atol=1e-5)
    lost_b = torch.isclose(got_b, full_b - bonus_b, atol=1e-5)
    kept_a = torch.isclose(got_a, full_a, atol=1e-5)
    assert torch.equal(lost_a, lost_b)  # one draw per row, both paths
    assert torch.all(lost_a ^ kept_a)
    assert 0 < int(lost_a.sum()) < 64


def test_cov_dropout_zeroes_pair_features() -> None:
    """pair: a dropped row scores like a row with all-zero coverage features."""
    torch.manual_seed(5)
    model = Mv1JunctionModel(
        cov_feat_dim=BRANCH_COV_DIM, cov_mode="pair", dropout=0.0, cov_dropout=0.999
    )
    ctx, a, b, cov = _inputs(BRANCH_COV_DIM)
    model.train()
    sim_a, _ = model(ctx, a, b, cov)
    ctx_emb = model.context_encoder(ctx)
    a_emb = model.branch_encoder(a)
    zeros = torch.zeros(ctx.shape[0], PAIR_FEAT_DIM)
    expected = model.scorer(torch.cat([ctx_emb, a_emb, zeros], dim=1)).squeeze(1)
    assert torch.allclose(sim_a, expected, atol=1e-6)


def test_joint_shapes_and_modules() -> None:
    """One 5-channel encoder, embedding 3 * embed_dim, scorer sized to it."""
    model = Mv1JunctionModel(
        branch_embed_dim=16,
        cov_feat_dim=BRANCH_COV_DIM,
        cov_mode="pair",
        joint=True,
        joint_ctx_len=40,
        joint_branch_len=24,
    )
    assert not hasattr(model, "context_encoder") and not hasattr(
        model, "branch_encoder"
    )
    first_conv = model.joint_encoder.conv_block[0]
    assert isinstance(first_conv, nn.Conv1d) and first_conv.in_channels == 5
    assert model.scorer[0].in_features == 3 * 16 + PAIR_FEAT_DIM

    ctx, a, b, cov = _inputs(BRANCH_COV_DIM, batch=3, ctx_len=40, br_len=24)
    x = model.joint_input(ctx, a)
    assert x.shape == (3, 5, 64)
    assert model.joint_encoder(x, 40).shape == (3, 48)
    sim_a, sim_b = model.eval()(ctx, a, b, cov)
    assert sim_a.shape == sim_b.shape == (3,)


@pytest.mark.parametrize("ctx_seq", ["ACGTA", "AC" * 50])
def test_joint_junction_is_at_fixed_index(ctx_seq: str) -> None:
    """Context ends at index ctx_len - 1 and the branch starts at ctx_len."""
    ctx_len, br_len = 32, 16
    model = Mv1JunctionModel(
        cov_feat_dim=0, joint=True, joint_ctx_len=ctx_len, joint_branch_len=br_len
    )
    branch_seq = "GTT"
    x = model.joint_input(
        one_hot_right(ctx_seq, ctx_len).unsqueeze(0),
        one_hot(branch_seq, br_len).unsqueeze(0),
    )[0]
    tail = ctx_seq[-ctx_len:]
    # Segment channel: 0 on the whole context window, 1 on the whole branch window.
    assert torch.equal(x[4, :ctx_len], torch.zeros(ctx_len))
    assert torch.equal(x[4, ctx_len:], torch.ones(br_len))
    # Last context base right before the junction, padding on the left.
    assert x[:4, ctx_len - 1].argmax().item() == "ACGT".index(tail[-1])
    assert x[:4, : ctx_len - len(tail)].sum() == 0
    assert x[:4, ctx_len - len(tail) : ctx_len].sum() == len(tail)
    # First branch base on the junction index, padding on the right.
    assert x[:4, ctx_len].argmax().item() == "ACGT".index(branch_seq[0])
    assert x[:4, ctx_len + len(branch_seq) :].sum() == 0


def test_joint_window_pooling() -> None:
    """The third pooled block is the mean over [j - 8, j + 8)."""
    enc = JointPathEncoder(embed_dim=4, dropout=0.0).eval()
    x = torch.rand(2, 5, 30)
    h = enc.conv_block(x)
    out = enc(x, 12)
    assert torch.allclose(out[:, :4], h.mean(dim=2))
    assert torch.allclose(out[:, 4:8], h.amax(dim=2))
    assert torch.allclose(
        out[:, 8:], h[:, :, 12 - JOINT_WINDOW : 12 + JOINT_WINDOW].mean(dim=2)
    )


def test_joint_rejects_other_input_lengths() -> None:
    """The junction index is fixed, so other window lengths are errors."""
    model = Mv1JunctionModel(cov_feat_dim=0, joint=True)
    ctx, a, b, cov = _inputs(0, ctx_len=100, br_len=64)
    with pytest.raises(ValueError, match="joint model expects"):
        model(ctx, a, b, cov)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cov_mode": "both"},
        {"cov_mode": "pair", "cov_feat_dim": 6},
        {"cov_dropout": 1.0},
        {"cov_dropout": -0.1},
        {"joint": True, "joint_ctx_len": JOINT_WINDOW - 1},
        {"joint": True, "joint_branch_len": 4},
    ],
)
def test_invalid_variant_options(kwargs: dict) -> None:
    """Unknown modes, mismatched widths, bad probabilities and short windows."""
    with pytest.raises(ValueError):
        Mv1JunctionModel(**kwargs)


def test_variant_hparams_round_trip() -> None:
    """from_hparams(model.hparams()) rebuilds the variant and its weights."""
    model = Mv1JunctionModel(
        branch_embed_dim=16,
        cov_feat_dim=BRANCH_COV_DIM,
        hidden_dim=8,
        cov_mode="logit",
        cov_dropout=0.2,
        joint=True,
        joint_ctx_len=20,
        joint_branch_len=12,
    )
    rebuilt = Mv1JunctionModel.from_hparams(model.hparams())
    assert rebuilt.hparams() == model.hparams()
    rebuilt.load_state_dict(model.state_dict())


def test_old_hparams_without_variant_keys_build_default_model() -> None:
    """Hparams without the variant keys fall back to legacy coverage, non-joint."""
    hparams = LegacyMv1(cov_feat_dim=6).hparams()
    model = Mv1JunctionModel.from_hparams(hparams)
    new = model.hparams()
    assert (new["cov_mode"], new["cov_dropout"], new["joint"]) == ("legacy", 0.0, False)
    model.load_state_dict(LegacyMv1(cov_feat_dim=6).state_dict())
