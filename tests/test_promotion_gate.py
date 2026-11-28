"""Phase 5 checks for the promotion gate rules and the registry update."""

from app import model_registry, promotion_gate


def metrics(golden_f1, golden_sarc, test_f1, test_sarc):
    return {"golden": {"golden_f1": golden_f1, "sarcastic_f1": golden_sarc},
            "test": {"golden_f1": test_f1, "sarcastic_f1": test_sarc}}


LIVE = metrics(0.87, 0.86, 0.85, 0.80)


def test_winning_challenger_is_promoted():
    promote, _ = promotion_gate.decide(LIVE, metrics(0.90, 0.90, 0.86, 0.80))  # test sarcastic equal is OK
    assert promote


def test_equal_golden_score_is_blocked():
    promote, checks = promotion_gate.decide(LIVE, metrics(0.87, 0.90, 0.90, 0.90))
    assert not promote
    assert [c["passed"] for c in checks] == [False, True, True, True]


def test_better_golden_but_worse_test_is_blocked():
    """The leakage case: v2 trained on golden mistakes, so golden improves but test drops."""
    promote, checks = promotion_gate.decide(LIVE, metrics(0.97, 0.98, 0.83, 0.80))
    assert not promote
    assert checks[2]["passed"] is False


def test_promote_updates_registry(tmp_path, monkeypatch):
    path = tmp_path / "registry.json"
    monkeypatch.setattr(model_registry, "REGISTRY_PATH", path)
    monkeypatch.setattr(promotion_gate, "load_registry", model_registry.load_registry)
    monkeypatch.setattr(promotion_gate, "save_registry", model_registry.save_registry)
    model_registry.register_model("v1", {}, status="live")
    model_registry.register_model("v2", {}, status="challenger")
    promotion_gate.promote("v2")
    registry = model_registry.load_registry()["models"]
    assert registry["v2"]["status"] == "live" and registry["v1"]["status"] == "retired"
