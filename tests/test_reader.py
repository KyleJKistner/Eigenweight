import pytest
import torch

from wsp.reader import Reader, ReaderConfig, tokenize_slices
from wsp.training import ARMS, PRIMARY, TrainConfig, fit, load_reader


def evidence():
    return [
        {"role": name, "link": 17, "offset": 0, "layer": 3, "values": v}
        for name, v in (("gate", [-3, 4, 0]), ("up", [0, 0, 0]), ("down", [1, 2, 3]))
    ]


def test_padding_metadata_and_links_survive_reassignment():
    t = tokenize_slices(evidence(), width=2)
    assert t.direction[0].tolist() == pytest.approx([-0.6, 0.8])
    assert t.valid[1].tolist() == [True, False]
    assert t.metadata[2, 1] == 1
    assert t.link.unique().tolist() == [0]
    other = tokenize_slices([dict(s, link=5) for s in evidence()], width=2, replay="reassigned")
    assert torch.equal(other.metadata[:, 2:], t.metadata[:, 2:])
    assert torch.equal(other.link, t.link)
    assert not torch.equal(other.direction, t.direction)
    assert tokenize_slices(evidence(), width=2, replay="masked").masked.all()
    assert len(tokenize_slices(evidence(), width=3, whole=True)) == 3
    with pytest.raises(ValueError, match="equal-width"):
        tokenize_slices(evidence(), width=2, whole=True)


def test_masked_replay_blinds_content_and_labels():
    model = Reader(ReaderConfig(context=128, max_targets=2))
    row = {"slices": evidence(), "text": "copy", "action": "keep()"}
    other = dict(
        row,
        score=10.0,
        endpoints=[[1.0, 10.0]],
        slices=[dict(s, values=[1, 1, 1]) for s in evidence()],
    )
    assert model.predict([row], "masked") == model.predict([other], "masked")
    assert model.predict([row]) == model.predict([dict(row, score=100.0)])
    assert not model.lm.block.q_proj.base.weight.requires_grad
    assert model.lm.block.q_proj.a.out_features == 8


def test_primary_clones_replay_matched_tokens_and_resume(tmp_path):
    rows = [
        {
            "request_id": "t",
            "text": "fix",
            "action": f"scale(0,[{i}],0.5)",
            "accepted": i == 0,
            "score": 3.0 - i,
            "endpoints": [[1.0, 2.0]] if i == 0 else [],
            "slices": evidence(),
        }
        for i in range(2)
    ]
    cfg = TrainConfig(
        seeds=(7,),
        arms=ARMS,
        max_targets=2,
        context=128,
        accumulation=1,
        warmup_steps=1,
        intermediate_steps=2,
        supervised_steps=1,
        save_every=1,
    )
    first = fit(rows, tmp_path, cfg)
    history = first["by_seed"]["7"]["arms"]
    assert len({history[arm]["intermediate"]["positions"] for arm in PRIMARY}) == 1
    assert history["skip"]["intermediate"]["steps"] == 0
    model = load_reader(first["checkpoints"]["effects"]["7"])
    second = fit(rows, tmp_path, cfg)
    assert first == second
    assert load_reader(second["checkpoints"]["effects"]["7"]).predict(rows) == model.predict(rows)
    with pytest.raises(ValueError, match="training rows"):
        fit([dict(rows[0], split="test")], tmp_path, cfg)
