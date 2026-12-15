import numpy as np
import pytest
import torch

from wsp import units, zoo
from wsp.units import READ, WRITE, Codec, View, draw, partition, quantize, render


def checkpoint(path, width=16, hidden=64, layers=2, seed=0, conv=False, table=0):
    """A fake state dict in either storage convention, with a known unit in each layer."""
    g = torch.Generator().manual_seed(seed)
    state = {}
    if table:
        state["bert.embeddings.word_embeddings.weight"] = torch.randn(table, width, generator=g)
    for i in range(layers):
        read = torch.randn(hidden, width, generator=g)
        write = -0.8 * read + 0.6 * torch.randn(hidden, width, generator=g)
        if conv:
            state[f"h.{i}.mlp.c_fc.weight"] = read.T.contiguous()
            state[f"h.{i}.mlp.c_fc.bias"] = torch.randn(hidden, generator=g)
            state[f"h.{i}.mlp.c_proj.weight"] = write
        else:
            stem = f"bert.encoder.layer.{i}."
            state[stem + "intermediate.dense.weight"] = read
            state[stem + "intermediate.dense.bias"] = torch.randn(hidden, generator=g)
            state[stem + "output.dense.weight"] = write.T.contiguous()
            state[stem + "attention.output.dense.weight"] = torch.randn(width, width, generator=g)
    torch.save(state, path)
    return state


def bank(tmp_path, repos=("a/one", "two"), **kwargs):
    for i, repo in enumerate(repos):
        source = tmp_path / f"{i}.bin"
        checkpoint(source, seed=i, conv=bool(i % 2), **kwargs)
        zoo.extract(source, tmp_path / "units" / zoo.slug(repo), repo)
    return zoo.Bank(tmp_path, repos)


def test_units_are_rows_in_both_storage_conventions(tmp_path):
    for conv in (False, True):
        state = checkpoint(tmp_path / "x.bin", conv=conv)
        layers = zoo.units(zoo.load_state(tmp_path / "x.bin"))
        assert [x["read"].shape for x in layers] == [(64, 16)] * 2
        assert all(x["bias"].shape == (64,) for x in layers)
        key = "h.1.mlp.c_fc.weight" if conv else "bert.encoder.layer.1.intermediate.dense.weight"
        read = state[key].T if conv else state[key]
        assert np.allclose(layers[1]["read"][5], read[5].numpy())
        # The fixture plants a negative read-write correlation, visible only when aligned.
        r, w = layers[0]["read"], layers[0]["write"]
        assert np.corrcoef(r.ravel(), w.ravel())[0, 1] < -0.7
    with pytest.raises(ValueError, match="feed-forward"):
        zoo.units({"encoder.weight": np.zeros((4, 4))})


def test_extract_records_the_source_and_maps_arrays(tmp_path):
    b = bank(tmp_path)
    meta = b.meta["a/one"]
    assert meta["width"] == 16 and len(meta["layers"]) == 2 and len(meta["sha256"]) == 64
    assert b.count("a/one") == 128 and b.count("two", 1) == 64
    assert b.array("two", 0, "r").shape == (64, 16) and b.depth("two", 1) == 1.0
    axes, energy = b.basis("a/one")
    assert np.allclose(axes.T @ axes, np.eye(16), atol=1e-4)
    assert np.all(np.diff(energy) <= 1e-12) and energy.sum() == pytest.approx(1)


def test_partition_is_stable_and_disjoint(tmp_path):
    b = bank(tmp_path, hidden=200)
    parts = partition(b, "two", 0)
    assert sorted(np.concatenate(list(parts.values()))) == list(range(200))
    assert (len(parts["val"]), len(parts["held"]), len(parts["train"])) == (6, 14, 180)
    assert all(np.array_equal(v, partition(b, "two", 0)[k]) for k, v in parts.items())
    assert not np.array_equal(parts["train"], partition(b, "two", 1)["train"])


def test_draw_never_repeats_a_unit_and_keeps_splits_apart(tmp_path):
    b = bank(tmp_path, hidden=400)
    view = View(coords=8)
    data = draw(b, b.repos, 40, view)
    seen = {(r, l, u) for r, l, us in zip(data["repo"], data["layer"], data["unit"]) for u in us}
    assert len(seen) == 320 and data["zin"].shape == (40, 8, 8)
    assert np.allclose((data["zin"].astype(np.float64) ** 2).mean(-1), 1, atol=1e-2)
    held = draw(b, b.repos, 4, view, "held", balance=True)
    other = {(r, l, u) for r, l, us in zip(held["repo"], held["layer"], held["unit"]) for u in us}
    assert not seen & other and np.bincount(held["repo"]).tolist() == [2, 2]
    again = draw(b, b.repos, 40, view)
    assert all(np.array_equal(data[k], again[k], equal_nan=True) for k in data)
    with pytest.raises(ValueError, match="disjoint groups"):
        draw(b, b.repos, 10**6, view)


def test_noise_control_keeps_lengths_and_forgets_directions(tmp_path, monkeypatch):
    b = bank(tmp_path, hidden=400, table=90)
    whole = View(coords=16)  # every coordinate, so the view's scale is the vector's length
    real, fog = draw(b, b.repos, 40, whole), draw(b, b.repos, 40, whole, noise=True)
    assert all(
        np.array_equal(real[k], fog[k], equal_nan=True) for k in ("unit", "layer", "repo", "bias")
    )
    assert np.allclose(real["sin"], fog["sin"], atol=1e-4) and np.allclose(
        real["sout"], fog["sout"], atol=1e-4
    )
    couple = lambda d: np.corrcoef(d["zin"].ravel().astype(float), d["zout"].ravel().astype(float))[
        0, 1
    ]
    assert couple(real) < -0.7 and abs(couple(fog)) < 0.03  # the fixture's planted coupling is gone
    again = draw(b, b.repos, 40, whole, noise=True)
    assert np.array_equal(fog["zin"], again["zin"]) and not np.allclose(
        fog["zin"], real["zin"], atol=0.1
    )
    # Overlapping axes still tie the coordinates of a random vector together. That is the
    # part of a token view which says nothing about the unit.
    monkeypatch.setattr(zoo, "VOCAB", 90)
    monkeypatch.setattr(zoo, "FREQUENT", 10)
    monkeypatch.setattr(units, "NAMES", 40)
    lexicon = b.lexicon("two", 40)
    lexicon[1] = lexicon[0] * 0.8 + lexicon[1] * 0.6
    lexicon[1] /= np.linalg.norm(lexicon[1])  # two entries with nearly the same embedding
    monkeypatch.setattr(b, "lexicon", lambda repo, count: lexicon)
    seen = (
        draw(b, ("two",), 80, View(basis="common", coords=6), noise=True)["zin"]
        .reshape(-1, 6)
        .astype(float)
    )
    ties = np.corrcoef(seen.T)
    assert ties[0, 1] > 0.6 and abs(ties[0, 1] - lexicon[0] @ lexicon[1]) < 0.15


def test_spectral_view_keeps_the_leading_axes(tmp_path):
    b = bank(tmp_path, hidden=400)
    raw = draw(b, ("two",), 8, View(coords=4))
    spectral = draw(b, ("two",), 8, View(basis="spectral", coords=4))
    # Leading axes carry more than their share of each vector, so the view is louder.
    assert spectral["sin"].mean() > raw["sin"].mean()
    with pytest.raises(ValueError, match="coordinates"):
        draw(b, ("two",), 8, View(coords=32))


def test_token_view_names_its_coordinates(tmp_path, monkeypatch):
    monkeypatch.setattr(zoo, "VOCAB", 90)
    monkeypatch.setattr(zoo, "FREQUENT", 10)
    monkeypatch.setattr(units, "NAMES", 40)
    b = bank(tmp_path, hidden=400, table=90)
    rows = b.lexicon("two", 40)
    table = np.load(tmp_path / "units" / "two" / "e.npy")[10:50].astype(np.float64)
    table -= table.mean(0)
    assert b.meta["two"]["vocab"] == 90 and rows.shape == (40, 16)
    assert np.allclose(rows, table / np.linalg.norm(table, axis=1, keepdims=True))
    data = draw(b, ("two",), 8, View(basis="token", coords=6))
    names = data["name"]
    assert names.shape == (8, 6) and names.min() >= 0 and names.max() < 40
    assert np.all(np.diff(names, axis=1) > 0)
    read = np.asarray(b.array("two", int(data["layer"][3]), "r")[data["unit"][3]], dtype=np.float64)
    seen = read @ rows[names[3]].T
    assert np.allclose(data["zin"][3], seen / np.sqrt((seen**2).mean(1, keepdims=True)), atol=3e-3)
    out = render(data, Codec(layout="interleaved"))
    named = out["kinds"] == units.NAMED
    assert out["tokens"].dtype == np.uint16 and out["vocab"] == units.NAME + 40
    assert out["tokens"].shape == (64, Codec().length(6, named=True))
    assert out["kinds"][8:11].tolist() == [units.NAMED, READ, WRITE]
    assert np.array_equal(out["tokens"][:, named], units.NAME + np.repeat(names, 8, 0))
    # Apart from the names the sequence is the one a nameless view would give.
    plain = render({k: v for k, v in data.items() if k != "name"}, Codec(layout="interleaved"))
    assert np.array_equal(out["tokens"][:, ~named], plain["tokens"])
    assert np.array_equal(out["index"][~named], plain["index"])
    with pytest.raises(ValueError, match="interleaved"):
        render(data, Codec())
    # The common view shows the same most frequent entries in every sequence.
    same = draw(b, ("two",), 8, View(basis="common", coords=6))
    assert np.array_equal(same["name"], np.tile(np.arange(6), (8, 1)))
    (tmp_path / "bare").mkdir()
    with pytest.raises(ValueError, match="shared vocabulary"):
        draw(bank(tmp_path / "bare", hidden=400), ("two",), 8, View(basis="token", coords=6))


def test_narrow_embedding_tables_pass_through_their_projection():
    rng = np.random.default_rng(0)
    table = rng.normal(size=(30, 4)).astype(np.float32)
    project = rng.normal(size=(16, 4)).astype(np.float32)
    state = {"m.embeddings.word_embeddings.weight": table, "m.embeddings_project.weight": project}
    assert np.allclose(zoo.lexicon(state, 16), table @ project.T)
    assert zoo.lexicon(state, 4).shape == (30, 4)
    assert zoo.lexicon({"m.embeddings.word_embeddings.weight": table}, 16) is None
    assert zoo.lexicon({}, 16) is None


def test_nine_levels_match_the_hosted_codec():
    from wsp.weight_signal import ROLES, WIDTH, encode

    rng = np.random.default_rng(0)
    v = rng.standard_t(4, (3, WIDTH)) * 0.03
    linked = [dict(role=r, layer=2, unit=7, link=1, values=x) for r, x in zip(ROLES, v)]
    _, digits = encode(linked)
    z = v / np.sqrt((v**2).mean(1, keepdims=True))
    assert ["".join(map(str, row)) for row in quantize(z, Codec())] == digits
    assert units.centers(Codec()).tolist() == [-3, -2.25, -1.5, -0.75, 0, 0.75, 1.5, 2.25, 3]


def group(n=6, g=8, m=5, seed=0):
    rng = np.random.default_rng(seed)
    return dict(
        zin=rng.normal(size=(n, g, m)).astype(np.float16),
        zout=rng.normal(size=(n, g, m)).astype(np.float16),
        sin=rng.normal(-4, 1, (n, g)).astype(np.float32),
        sout=rng.normal(-4, 1, (n, g)).astype(np.float32),
        bias=np.where(rng.random((n, g)) < 0.5, np.nan, rng.normal(0, 0.2, (n, g))).astype(
            np.float32
        ),
        width=np.array([128, 256, 384, 512, 768, 4096][:n], np.int32),
        depth=np.linspace(0, 1, n).astype(np.float32),
        repo=np.arange(n, dtype=np.int32),
    )


def test_controls_keep_every_value_and_change_only_where_it_sits():
    data = group()
    real, pair, coord, mix, noise = (render(data, Codec(control=c)) for c in units.CONTROLS)
    assert np.array_equal(noise["tokens"], real["tokens"])  # that scramble happens in `draw`
    read, write, scale = (real["kinds"] == k for k in (READ, WRITE, units.WRITE_SCALE))
    assert np.array_equal(coord["tokens"][:, ~(read | write)], real["tokens"][:, ~(read | write)])
    assert np.array_equal(pair["tokens"][:, ~(write | scale)], real["tokens"][:, ~(write | scale)])
    # A donated write vector brings its own scale token along.
    rows = real["tokens"][:, write | scale].reshape(6, 8, 6)
    assert np.array_equal(
        pair["tokens"][:, write | scale].reshape(6, 8, 6), np.roll(rows, -4, axis=1)
    )
    assert np.array_equal(
        pair["target"].reshape(6, 8, 5), np.roll(real["target"].reshape(6, 8, 5), -4, 1)
    )
    for role in (read, write):
        shuffled = coord["tokens"][:, role]
        assert not np.array_equal(shuffled, real["tokens"][:, role])
        assert np.array_equal(np.sort(shuffled, 1), np.sort(real["tokens"][:, role], 1))
    # Mixing keeps every value at its coordinate and moves it to another unit of its group.
    assert np.array_equal(mix["tokens"][:, ~(read | write)], real["tokens"][:, ~(read | write)])
    for role in (read, write):
        ours, theirs = (x["tokens"][:, role].reshape(6, 8, 5) for x in (mix, real))
        assert not np.array_equal(ours, theirs) and np.array_equal(
            np.sort(ours, 1), np.sort(theirs, 1)
        )
    # Donors never sit in the same sequence as the unit they replace.
    many = render(data, Codec(units=4, control="pair"))
    assert many["tokens"].shape == (12, Codec(units=4).length(5))
    with pytest.raises(ValueError, match="donors"):
        render(data, Codec(units=8, control="pair"))


def test_layouts_hold_the_same_tokens_in_a_different_order():
    data = group()
    blocked, mixed = render(data, Codec()), render(data, Codec(layout="interleaved"))
    assert blocked["tokens"].shape == mixed["tokens"].shape == (48, 18)
    for kind in range(6):
        assert np.array_equal(
            blocked["tokens"][:, blocked["kinds"] == kind],
            mixed["tokens"][:, mixed["kinds"] == kind],
        )
    assert mixed["kinds"][-4:].tolist() == [READ, WRITE, READ, WRITE]
    assert mixed["index"][-4:].tolist() == [4, 4, 5, 5] and blocked["index"][-5:].tolist() == [
        1,
        2,
        3,
        4,
        5,
    ]
    assert blocked["tokens"][:, 0].max() == units.BOS and blocked["tokens"].max() < Codec().vocab
    width = blocked["tokens"][::8, 1] - units.WIDTH
    assert width.tolist() == [0, 2, 3, 4, 5, 7]
    absent = np.isnan(data["bias"]).ravel()
    bias = blocked["tokens"][:, blocked["kinds"] == units.THRESHOLD].ravel()
    assert np.array_equal(bias == units.BIAS + units.BIASES - 1, absent)


def test_invalid_views_and_codecs_are_rejected():
    for bad in (dict(basis="fourier"), dict(coords=1), dict(group=3)):
        with pytest.raises(ValueError):
            View(**bad)
    for bad in (
        dict(levels=8),
        dict(levels=1),
        dict(layout="flat"),
        dict(control="mask"),
        dict(units=0),
    ):
        with pytest.raises(ValueError):
            Codec(**bad)
