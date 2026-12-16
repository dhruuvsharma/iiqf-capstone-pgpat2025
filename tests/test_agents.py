import json

import pytest

from capstone import agents as ag


def _agent(name, needs, delivers, value=1, level=ag.OK):
    return ag.Agent(name, "test", needs, delivers, lambda cfg, s: s.update({k: value for k in delivers}), lambda cfg, s: ("done", [ag.Check("c", level, "d")]))


@pytest.fixture
def out(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "tables", tmp_path / "tables")
    cfg.tables.mkdir()
    (cfg.tables / "h_recommendation_balanced.md").write_text("buy nothing", encoding="utf-8")
    return tmp_path / "agents"


def test_missing_upstream_output_stops_the_work(cfg):
    boss = ag.Supervisor(cfg, workflow=[_agent("B", ("A",), ("B",))], gates={})
    boss.run()
    assert "missing upstream output A" in boss.halted


def test_agent_that_does_not_deliver_is_caught(cfg):
    a = ag.Agent("A", "test", (), ("A",), lambda cfg, s: None, lambda cfg, s: ("", []))
    boss = ag.Supervisor(cfg, workflow=[a], gates={})
    boss.run()
    assert "did not deliver A" in boss.halted


def test_failed_check_stops_the_next_agent(cfg):
    ran = []
    second = ag.Agent("B", "test", (), ("B",), lambda cfg, s: ran.append(1), lambda cfg, s: ("", []))
    boss = ag.Supervisor(cfg, workflow=[_agent("A", (), ("A",), level=ag.FAIL), second], gates={})
    boss.run()
    assert boss.halted and not ran


def test_a_person_can_reject(cfg):
    boss = ag.Supervisor(cfg, ask=lambda t, q: (False, "Reviewer"), workflow=[_agent("A", (), ("A",))], gates={0: (ag.RELEASE, "?")})
    boss.run()
    assert boss.status.startswith("HALTED") and "Reviewer" in boss.status


def test_unattended_run_never_releases_itself(cfg, out):
    boss = ag.Supervisor(cfg, workflow=[_agent("A", (), ("A",), level=ag.WARN)], gates={0: (ag.RELEASE, "?")})
    boss.report(boss.run())
    assert boss.status == "DRAFT, PENDING HUMAN REVIEW"
    assert ag.sign_off(cfg, "Reviewer") == "RELEASED by Reviewer"
    assert "**Status: RELEASED by Reviewer**" in (out / "supervisor_report.md").read_text(encoding="utf-8")
    assert json.loads((out / "run_log.json").read_text(encoding="utf-8"))["decisions"][0]["by"] == "Reviewer"


def test_signature_is_refused_if_the_files_changed(cfg, out):
    boss = ag.Supervisor(cfg, workflow=[_agent("A", (), ("A",))], gates={0: (ag.RELEASE, "?")})
    boss.report(boss.run())
    (cfg.tables / "h_recommendation_balanced.md").write_text("buy everything", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed"):
        ag.sign_off(cfg, "Reviewer")


def test_signature_survives_a_change_of_line_endings(cfg, out):
    f = cfg.tables / "h_recommendation_balanced.md"
    f.write_bytes(b"line one\r\nline two\r\n")
    boss = ag.Supervisor(cfg, workflow=[_agent("A", (), ("A",))], gates={0: (ag.RELEASE, "?")})
    boss.report(boss.run())
    f.write_bytes(b"line one\nline two\n")
    assert ag.sign_off(cfg, "Reviewer") == "RELEASED by Reviewer"


def test_default_workflow_contracts_connect():
    have = set()
    for a in ag.WORKFLOW:
        assert set(a.needs) <= have, f"{a.name} needs {set(a.needs) - have}"
        have |= set(a.delivers)
