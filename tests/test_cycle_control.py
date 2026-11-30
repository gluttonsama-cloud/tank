from threading import Event, Thread
from types import SimpleNamespace

import pytest

from tank import cycle, cycle_ladder, cycle_pve, cycle_release, cycle_store, online


def result(**overrides):
    return dict(
        {
            "round": 1,
            "signature": "one",
            "candidate": "new",
            "incumbent": "old",
            "accepted": True,
        },
        **overrides,
    )


def enable(root, line):
    with cycle_store.database(root) as db:
        db.execute("INSERT INTO lines VALUES(?,1)", (line,))


@pytest.mark.parametrize("practice_state", ["collecting", "rejected"])
@pytest.mark.parametrize("score,outcome", [(9000, "rejected"), (9524.8, "rejected"), (9580, "promoted")])
def test_official_pve_submit_uses_only_formal_score(tmp_path, monkeypatch, practice_state, score, outcome):
    enable(tmp_path, "pve")
    cycle_store.put(tmp_path, "pve", incumbent="old", score=8710.6, sampler="parent", dedicated_collection="parent",
                    gate={"status": practice_state, "batches": {"boss": "legacy"}})
    replies = iter([{"state": "waiting", "submission": 2},
                    {"state": "completed", "submission": 2, "score": score}])
    calls = []
    best = {"id": 1, "version_id": "known-best", "score": 9524.8}
    candidate = {"id": 2, "version_id": "new", "score": score}
    boards = iter([{"submissions": [best]}, {"submissions": [candidate, best]}])
    monkeypatch.setattr(cycle.online, "refresh", lambda root: next(boards))

    def official_score(root, version, *, line):
        calls.append((version, line))
        return next(replies)

    monkeypatch.setattr(cycle_release, "official_score", official_score)
    monkeypatch.setattr(
        cycle_pve, "gate", lambda *args, **kwargs: pytest.fail("PvE promotion read a practice batch"),
    )
    monkeypatch.setattr(
        cycle_ladder,
        "request_activation",
        lambda *args, **kwargs: pytest.fail("PvE changed ladder"),
    )
    cycle._process_result(tmp_path, "pve", result(), "old", None)
    assert cycle_store.get(tmp_path, "pve", "phase") == "等待正式 40 局"
    assert not cycle_store.history(tmp_path, "pve")
    cycle._process_result(tmp_path, "pve", result(), "old", None)
    assert calls == [("new", "pve"), ("new", "pve")]
    assert cycle_store.get(tmp_path, "pve", "incumbent") == ("new" if outcome == "promoted" else "known-best")
    row, = cycle_store.history(tmp_path, "pve")
    assert (row["outcome"], row["official"]["submission"]) == (outcome, 2)
    assert row["official_baseline"] == {"submission": 1, "score": 9524.8}
    assert cycle.line_status(tmp_path, "pve")["official"] == row["official"]
    assert "practice" not in row


@pytest.mark.parametrize("already_evaluated", [True, False])
def test_same_snapshot_history_remains_the_formal_score_baseline(tmp_path, monkeypatch, already_evaluated):
    enable(tmp_path, "pve")
    best = {"id": 1, "version_id": "new", "score": 9524.8}
    candidate = {"id": 2, "version_id": "new", "score": 9000}
    first = [candidate, best] if already_evaluated else [best]
    boards = iter([{"submissions": first}, {"submissions": [candidate, best]}])
    monkeypatch.setattr(cycle.online, "refresh", lambda root: next(boards))
    monkeypatch.setattr(cycle_release, "official_score",
                        lambda *args, **kwargs: {"state": "completed", "submission": 2, "score": 9000})
    cycle._process_result(tmp_path, "pve", result(), "old", None)
    row, = cycle_store.history(tmp_path, "pve")
    assert row["outcome"] == ("already_evaluated" if already_evaluated else "rejected")
    assert row["official_baseline"] == {"submission": 1, "score": 9524.8}
    assert cycle_store.get(tmp_path, "pve", "incumbent") == "new"
    assert cycle_store.get(tmp_path, "pve", "score") == 9524.8
    assert cycle_store.get(tmp_path, "pve", "last_change") is None


def test_pve_runs_multiple_official_ticks_while_collection_is_blocked(tmp_path, monkeypatch):
    enable(tmp_path, "pve")
    entered, release = Event(), Event()
    ticks = []
    launches = []
    monkeypatch.setattr(cycle, "_launch", lambda root, worker: launches.append(worker))
    monkeypatch.setattr(cycle, "_experience", lambda root: None)
    monkeypatch.setattr(cycle, "_service_revision", lambda root: ())
    monkeypatch.setattr(cycle.time, "sleep", lambda seconds: None)

    def failed_sampler(root):
        entered.set()
        release.wait(timeout=10)
        raise ValueError("副号采样失败")

    def official_tick(root, line):
        ticks.append(line)
        if len(ticks) == 2:
            with cycle_store.database(root) as db:
                db.execute("UPDATE lines SET enabled=0 WHERE line='pve'")

    monkeypatch.setattr(cycle, "_pve_collection", failed_sampler)
    monkeypatch.setattr(cycle, "tick", official_tick)
    worker = Thread(target=cycle.service, args=(tmp_path, cycle.PVE_COLLECTION), daemon=True)
    worker.start()
    try:
        assert entered.wait(timeout=5)
        cycle.service(tmp_path, "pve")
        assert worker.is_alive()
    finally:
        release.set()
        worker.join(timeout=5)
    assert not worker.is_alive()
    assert ticks == ["pve", "pve"]
    assert launches == [cycle.PVE_COLLECTION]
    status = cycle.line_status(tmp_path, "pve")
    assert status["error"] is None
    assert status["collection"] == {"state": "failed", "message": "ValueError: 副号采样失败"}


@pytest.mark.parametrize("manually_paused", [True, False])
def test_pve_resume_only_recovers_the_current_collection(tmp_path, monkeypatch, manually_paused):
    cycle_store.put(tmp_path, "pve", collection_baseline="fixed", sampler="parent", dedicated_collection="parent",
                    gate={"status": "collecting", "batches": {"boss": "legacy"}})
    launches = []
    monkeypatch.setattr(cycle, "_launch", lambda root, line: launches.append(line))
    states = {"parent": "paused" if manually_paused else "failed"}
    calls = []

    def sampler_status(root, key):
        return {"id": key, "state": states[key], "games": 12, "sdk_games": 9, "message": ""}

    def sampler_resume(root, key, foreground):
        calls.append((key, foreground))
        states[key] = "waiting" if key == "parent" else "scheduled"
        return sampler_status(root, key)

    monkeypatch.setattr(cycle.sampling, "status", sampler_status)
    monkeypatch.setattr(cycle.sampling, "resume", sampler_resume)
    monkeypatch.setattr(cycle.sampling, "record", lambda root, key: {"paused": manually_paused})
    monkeypatch.setattr(cycle_pve, "ensure_sampler", lambda *args: pytest.fail("dedicated plan was reconfigured"))
    cycle_store.finish(tmp_path, "pve", result(), "promoted", "刷新人机主力")
    cycle.dispatch(tmp_path, SimpleNamespace(op="resume", line="pve"))
    assert launches == ["pve"]
    assert not calls
    cycle._pve_collection(tmp_path)
    cycle._pve_collection(tmp_path)
    assert calls == ([] if manually_paused else [("parent", False)])
    assert cycle.line_status(tmp_path, "pve")["collection"]["sdk_games"] == 9


@pytest.mark.parametrize("score,expected_calls", [(4332.99, 0), (4333, 1)])
def test_pvp_qualification_and_pending(tmp_path, monkeypatch, score, expected_calls):
    enable(tmp_path, "pvp")
    calls = []
    monkeypatch.setattr(
        cycle_release,
        "official_score",
        lambda *args, **kwargs: {"state": "completed", "submission": 7, "score": score},
    )

    def pending(root, version, submission, **kwargs):
        calls.append(submission)
        return {"active_version": "old", "activation": {"status": "pending"}}

    monkeypatch.setattr(cycle_ladder, "request_activation", pending)
    cycle._process_result(tmp_path, "pvp", result(), "old", 3)
    assert len(calls) == expected_calls
    hist = cycle_store.history(tmp_path, "pvp")
    assert not hist if expected_calls else hist[0]["outcome"] == "rejected"


def test_frozen_collection_map_resume(tmp_path):
    plan = {
        "width": 2,
        "seed": 123,
        "cycle": {"roster": {"incumbent": "A", "candidate": "B"}},
    }
    first = cycle_pve.collection_case(tmp_path, "parent", plan, 0)
    plan["cycle"]["roster"]["candidate"] = "C"
    second = cycle_pve.collection_case(tmp_path, "parent", plan, 1)
    assert {first[2], second[2]} == {"A", "B"} and first[0] == second[0]
    assert {cycle_pve.collection_case(tmp_path, "parent", plan, i)[2] for i in (2, 3)} == {"A", "C"}


def test_external_replacement_and_duplicate_recovery(tmp_path):
    enable(tmp_path, "pvp")
    cycle_store.put(tmp_path, "pvp", selection_target=5)
    cycle._process_result(tmp_path, "pvp", result(), "other", 8)
    assert cycle_store.get(tmp_path, "pvp", "selection_target") is None
    prior = cycle_store.history(tmp_path, "pvp")
    assert prior[0]["outcome"] == "superseded"
    cycle_store.put(tmp_path, "pvp", selection_target=9)
    cycle_store.finish(tmp_path, "pvp", result(), "promoted", "旧操作重试", changes={"selection_target": 5})
    assert cycle_store.history(tmp_path, "pvp") == prior
    assert cycle_store.get(tmp_path, "pvp", "selection_target") == 9


def test_gate_reserves_maps_before_sampling(tmp_path):
    _, maps, source, _ = cycle_pve._gate_maps(tmp_path, "parent", "new", "old", 1, "boss")
    assert source == "fresh"
    with cycle_pve.sampling_data.database(tmp_path) as db:
        held = {r[0] for r in db.execute("SELECT grid FROM sampling_holdouts")}
    assert len(maps) == 5 and set(maps.values()) <= held


def test_report_advances_without_new_replays(tmp_path):
    args = SimpleNamespace(op="report", line="pvp", since=0)
    first = cycle.dispatch(tmp_path, args)
    cycle_store.finish(tmp_path, "pvp", result(), "rejected", "本地未提升")
    args.since = first["as_of"]
    second = cycle.dispatch(tmp_path, args)
    assert len(second["pvp"]["history"]) == 1
    args.since = second["as_of"]
    assert cycle.dispatch(tmp_path, args)["pvp"]["history"] == []


def test_late_completed_round_is_resumed_and_recorded_once(tmp_path):
    cycle_store.finish(tmp_path, "pve", result(candidate=None), "superseded", "工作进程已中断")
    cycle_store.resume_completed_result(tmp_path, "pve", 1)
    assert not cycle_store.history(tmp_path, "pve")
    cycle_store.finish(tmp_path, "pve", result(), "promoted", "正式成绩提升", changes={"incumbent": "new"})
    (row,) = cycle_store.history(tmp_path, "pve")
    assert row["outcome"] == "promoted" and row["prior_decision"]["outcome"] == "superseded"
    assert cycle_store.get(tmp_path, "pve", "incumbent") == "new"


@pytest.mark.parametrize("state", ["unsubmitted", "waiting", "completed"])
def test_sdk_upgrade_keeps_old_evidence_and_polls_only_existing_evaluation(tmp_path, monkeypatch, state):
    from tank.eval_store import shard_lock
    from tank.workspace import read_json, write_json

    enable(tmp_path, "pve")
    out = cycle_store.round_dir(tmp_path, "pve", 1)
    request = {"line": "pve", "round": 1, "incumbent": "old", "recipient": "pvp", "signature": "old-sdk"}
    legacy = request | {"candidate": "new", "accepted": True}
    write_json(out / "request.json", request)
    write_json(out / "plan.json", {"sdk": "0.4.3", "rules": "2.6-prelim"})
    write_json(out / "result.json", legacy)
    monkeypatch.setattr(cycle, "_spawn", lambda *_: pytest.fail("old checkpoint relaunched"))
    calls = []

    def existing(root, version, *, line, already_submitted_only=False):
        calls.append((root, version, line, already_submitted_only))
        return {"state": state} if state == "unsubmitted" else {"state": state, "submission": 12}

    monkeypatch.setattr(cycle_release, "official_score", existing)
    with shard_lock(out, "fit"):
        assert cycle._round(tmp_path, "pve", "old", 1, "pvp") is None
        assert not calls
    assert cycle._round(tmp_path, "pve", "old", 1, "pvp") is None
    assert calls == [(tmp_path, "new", "pve", True)]
    assert read_json(out / "result.json") == legacy
    history = cycle_store.history(tmp_path, "pve")
    if state == "waiting":
        assert not history
        assert cycle_store.get(tmp_path, "pve", "official") == {"state": "waiting", "submission": 12}
    else:
        (record,) = history
        assert record["outcome"] == "superseded" and record["sdk_superseded"]
        if state == "completed":
            assert record["official"] == {"state": "completed", "submission": 12}


def test_sdk_upgrade_lets_pending_ladder_activation_settle(tmp_path, monkeypatch):
    from tank.workspace import write_json

    enable(tmp_path, "pvp")
    out = cycle_store.round_dir(tmp_path, "pvp", 1)
    request = {"line": "pvp", "round": 1, "incumbent": "old", "recipient": "pve", "signature": "old-sdk"}
    write_json(out / "request.json", request)
    write_json(out / "plan.json", {"sdk": "0.4.3", "rules": "2.6-prelim"})
    write_json(out / "result.json", request | {"candidate": "new", "accepted": True})
    monkeypatch.setattr(cycle_release, "official_score",
                        lambda *_, **__: {"state": "completed", "submission": 12, "score": 8000})
    cycle_store.put(tmp_path, "pvp", selection_target=12,
                    ladder={"pending_submission": 12, "action": "waiting"})
    assert cycle._round(tmp_path, "pvp", "old", 1, "pve") is None
    assert not cycle_store.history(tmp_path, "pvp")
    assert cycle_store.get(tmp_path, "pvp", "selection_target") == 12

    activation = {"current": "new", "previous": "old", "previous_submission": 7, "since": 100}
    write_json(out / "activation.json", activation)
    cycle_store.put(tmp_path, "pvp", ladder={"pending_submission": None, "action": "waiting_activation_selection",
                                             "active_submission": 12, "active_version": "new"})
    assert cycle._round(tmp_path, "pvp", "new", 1, "pve") is None
    assert cycle_store.history(tmp_path, "pvp")[0]["sdk_superseded"]
    assert cycle_store.get(tmp_path, "pvp", "selection_target") is None
    assert cycle_store.get(tmp_path, "pvp", "review") == activation


@pytest.mark.parametrize("state", ["frozen", "missing-plan", "old-sdk", "result", "failure"])
def test_pvp_network_outage_only_resumes_frozen_local_fit(tmp_path, monkeypatch, state):
    from tank.workspace import write_json

    enable(tmp_path, "pvp")
    cycle_store.put(tmp_path, "pvp", number=1)
    out = cycle_store.round_dir(tmp_path, "pvp", 1)
    request = {"line": "pvp", "round": 1, "incumbent": "old", "recipient": "pve", "signature": "same"}
    write_json(out / "request.json", request)
    if state != "missing-plan":
        sdk, rules = ("0.4.3", "2.6-prelim") if state == "old-sdk" else ("0.4.5", "2.7-prelim")
        write_json(out / "plan.json", request | {"sdk": sdk, "rules": rules})
    if state in ("result", "failure"):
        write_json(out / f"{state}.json", {})

    def offline(*_, **__):
        raise online.RequestUncertain("官网暂时不可用")

    launched = []
    monkeypatch.setattr(cycle_ladder, "tick", offline)
    monkeypatch.setattr(cycle, "_budget", lambda _: 2)
    monkeypatch.setattr(cycle, "_spawn", lambda _root, module, args, _log: launched.append((module, args)))
    monkeypatch.setattr(cycle_release, "official_score", lambda *_a, **_kw: pytest.fail("queried official score"))
    monkeypatch.setattr(cycle, "_process_result", lambda *_: pytest.fail("processed result while offline"))
    with pytest.raises(online.RequestUncertain):
        cycle.tick(tmp_path, "pvp")
    assert launched == ([("tank.cycle_fit", ["pvp", "1"])] if state == "frozen" else [])
    assert not cycle_store.history(tmp_path, "pvp")


def test_single_slot_legacy_sampler_still_pairs_both_versions(tmp_path):
    plan = {
        "width": 1,
        "seed": 501,
        "cycle": {"from_step": 10, "roster": {"incumbent": "A", "candidate": "B", "reference": "R"}},
    }
    first, second = [cycle_pve.collection_case(tmp_path, "legacy", plan, i) for i in (10, 11)]
    assert first[0] == second[0] and {first[2], second[2]} == {"A", "B"}


def test_equal_tier_weight_and_map_pairing():
    m = cycle_pve.paired_interval({"boss": [3] * 5, "strong": [1] * 5, "mid": [-1] * 5, "rookie": [-1] * 5})
    assert m == {"estimated_40_game_gain": 20, "ci95": [20, 20]}


def test_rollback_needs_comparable_teams_and_sufficient_series():
    games = []
    for opponent in range(4):
        for idx in range(3):
            for version, t, outcome in (("old", 10, 1), ("new", 100, -1)):
                games.append(
                    {
                        "version_id": version,
                        "started_at": t + idx,
                        "ended_at": t + idx + 0.5,
                        "outcome": outcome,
                        "status": "finished",
                        "opponent_id": opponent,
                    }
                )
    assert cycle_release.comparable_series(games, "old", "new", 80)["rollback"]
    assert not cycle_release.comparable_series(games[:-1], "old", "new", 80)["rollback"]
    assert not cycle_release.comparable_series(games[6:], "old", "new", 80)["rollback"]


def test_three_failed_rounds_only_pause_training_on_same_line(tmp_path, monkeypatch):
    for i in range(3):
        cycle_store.finish(tmp_path, "pvp", result(round=i + 1), "rejected", "未提升", signature="one")
    monkeypatch.setattr(cycle, "_signature", lambda _: "one")
    monkeypatch.setattr(cycle, "_round", lambda *args: pytest.fail("unchanged search repeated"))
    cycle._experiment(tmp_path, "pvp", "old", 1, "pve")
    assert "等待新打法" in cycle_store.get(tmp_path, "pvp", "phase")
    assert not cycle_store.history(tmp_path, "pve")


def test_start_resume_and_independent_pause(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cycle, "_launch", lambda _, line: calls.append(line))
    cycle.dispatch(tmp_path, SimpleNamespace(op="start", line="all"))
    cycle.dispatch(tmp_path, SimpleNamespace(op="pause", line="pve"))
    cycle.resume_enabled(tmp_path)
    assert calls == ["pvp", "pve", "pvp"]
    assert cycle_store.enabled(tmp_path, "pvp")
    assert not cycle_store.enabled(tmp_path, "pve")
