import numpy as np
import pytest
import torch

from wsp.units import NAMED, WRITE, Codec, render
from wsp.weight_lm import FitConfig, LMConfig, WeightLM, _loss, evaluate, fit, scored


def planted(groups, coupling=-0.8, seed=0, m=6):
    """Units whose write vector is a noisy multiple of what they read."""
    rng = np.random.default_rng(seed)
    zin = rng.normal(size=(groups, 8, m))
    zout = coupling * zin + np.sqrt(1 - coupling**2) * rng.normal(size=(groups, 8, m))
    return dict(
        zin=zin.astype(np.float16),
        zout=zout.astype(np.float16),
        sin=np.full((groups, 8), -4, np.float32),
        sout=np.full((groups, 8), -4, np.float32),
        bias=np.zeros((groups, 8), np.float32),
        width=np.full(groups, 128, np.int32),
        depth=np.zeros(groups, np.float32),
        repo=np.zeros(groups, np.int32),
    )


def reader(codec, m=6):
    torch.manual_seed(0)
    return WeightLM(LMConfig(codec.vocab, codec.length(m), width=32, depth=2, heads=2))


def test_reader_learns_a_planted_pairing_and_its_twin_cannot():
    scores = {}
    for control in ("real", "pair"):
        codec = Codec(layout="interleaved", control=control)
        train, val = render(planted(250), codec), render(planted(40, seed=1), codec)
        model = reader(codec)
        history = fit(
            model, train["tokens"], val["tokens"], FitConfig(steps=400, lr=3e-3, eval_every=100)
        )
        assert history[-1]["val"] < history[0]["val"]
        scores[control] = evaluate(model, val, codec)
    real, pair = scores["real"], scores["pair"]
    assert real["bits"]["write"] < pair["bits"]["write"] - 0.2
    assert real["r2"] > 0.3 and abs(pair["r2"]) < 0.05
    assert abs(real["bits"]["read"] - pair["bits"]["read"]) < 0.05
    assert real["unit_bits"]["write"].shape == (320, 1) and real["unit_cosine"].shape == (320, 1)
    assert real["unit_bits"]["write"].sum() / (320 * 6) == pytest.approx(
        real["bits"]["write"], rel=1e-4
    )
    assert 1 - real["unit_err"].sum() / real["unit_power"].sum() == pytest.approx(
        real["r2"], abs=1e-5
    )


def test_fit_stops_early_and_returns_the_best_weights():
    codec = Codec(layout="interleaved")
    train, val = render(planted(2), codec), render(planted(20, seed=1), codec)
    model = reader(codec)
    seen = []
    cfg = FitConfig(steps=2000, lr=3e-3, eval_every=50, patience=3, batch=16)
    history = fit(
        model, train["tokens"], val["tokens"], cfg, log=seen.append, probe=lambda: {"mark": 1}
    )
    best = min(history, key=lambda r: r["val"])
    assert history == seen and history[-1]["step"] < 2000 and all(r["mark"] == 1 for r in history)
    assert history.index(best) == len(history) - 4  # three stale evaluations, then stop
    assert history[-1]["train"] < best["train"]  # sixteen sequences are memorized
    held = torch.from_numpy(val["tokens"].astype(np.int64))
    logits = model(held[:, :-1])
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), held[:, 1:].flatten())
    assert loss.item() / np.log(2) == pytest.approx(best["val"], abs=1e-4)


def test_reader_shape_and_block_count():
    codec = Codec(layout="blocked")
    data = render(planted(4), codec)
    model = reader(codec)
    tokens = torch.from_numpy(data["tokens"][:3].astype(np.int64))
    assert model(tokens).shape == (3, codec.length(6), codec.vocab)
    assert model.size() == 2 * (12 * 32 * 32 + 13 * 32)
    with pytest.raises(ValueError, match="dimensions"):
        LMConfig(codec.vocab, codec.length(6), width=30, heads=4)


def test_named_coordinates_carry_no_loss():
    codec = Codec(layout="interleaved")
    data = planted(30)
    rng = np.random.default_rng(0)
    data["name"] = np.sort(rng.permuted(np.tile(np.arange(40), (30, 1)), axis=1)[:, :6], 1).astype(
        np.int16
    )
    out = render(data, codec)
    keep = scored(out["kinds"])
    assert keep.tolist() == np.flatnonzero(out["kinds"][1:] != NAMED).tolist()
    assert scored(render(planted(2), codec)["kinds"]) is None
    # The loss can also be narrowed to one kind of position.
    assert (
        scored(out["kinds"], WRITE).tolist() == np.flatnonzero(out["kinds"][1:] == WRITE).tolist()
    )
    torch.manual_seed(0)
    # Names enter as inputs only, so the readout stops short of them.
    model = WeightLM(LMConfig(out["vocab"], out["tokens"].shape[1], 32, 2, 2, outputs=codec.vocab))
    tokens = torch.from_numpy(out["tokens"].astype(np.int64))
    assert model(tokens[:2, :-1]).shape[-1] == codec.vocab < out["vocab"]
    nll = torch.nn.functional.cross_entropy(
        model(tokens[:, :-1]).flatten(0, 1),
        tokens[:, 1:].flatten().clamp(max=codec.vocab - 1),
        reduction="none",
    ).view(len(tokens), -1)
    assert _loss(model, tokens, keep).item() == pytest.approx(nll[:, keep].mean().item(), rel=1e-5)
    assert evaluate(model, out, codec)["bits"]["all"] == pytest.approx(
        nll[:, keep].mean().item() / np.log(2), rel=1e-4
    )
    history = fit(
        model, out["tokens"], out["tokens"], FitConfig(steps=40, eval_every=20), scored=keep
    )
    assert history[-1]["val"] < history[0]["val"] < nll[:, keep].mean().item() / np.log(2)


def test_invalid_reader_and_schedule_are_rejected():
    with pytest.raises(ValueError):
        LMConfig(vocab=10, context=8, width=30, heads=4)
    with pytest.raises(ValueError, match="outputs"):
        LMConfig(vocab=10, context=8, outputs=11)
    for bad in (dict(steps=0), dict(lr=0.0), dict(patience=0)):
        with pytest.raises(ValueError):
            FitConfig(**bad)
