import math
import pytest

from autobounds.backends import scip_logs as pu
from autobounds.ProgramUtils import pip_join_expr


class _FakeProcess:
    def __init__(self):
        self.terminated = 0
        self.alive = True
        self.exitcode = None
        self.sentinel = object()

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminated += 1


def test_streaming_progress_does_not_consume_an_unfinished_row(tmp_path):
    path = tmp_path / 'progress.log'
    row = '0.1s | 1 | -0.5 | 0.5 | 100% | x'
    path.write_text(row)
    assert pu.parse_particular_bound_scip(path, 0) == (0, [])
    with path.open('a') as stream:
        stream.write('\n')
    count, rows = pu.parse_particular_bound_scip(path, 0)
    assert count == 1
    assert rows == [{'time': .1, 'dual': -.5, 'primal': .5}]
    assert pu.parse_particular_bound_scip(path, count) == (count, [])


def test_monitor_ignores_progress_headers_while_worker_starts(tmp_path):
    path = tmp_path / 'header.log'
    path.write_text('time | node | dualbound | primalbound | gap | rest\n')
    assert pu.parse_particular_bound_scip(path, 0) == (0, [])
    lower, upper = _FakeProcess(), _FakeProcess()
    result = pu.parse_bounds_scip(lower, upper, filelower=path, fileupper=path,
                                 maxtime=0, verbose=False)
    assert math.isnan(result[0]['dual'])
    assert math.isnan(result[1]['dual'])


def test_unavailable_progress_values_are_numeric_nan():
    for token in ('--', 'cutoff', 'dualbound', '1.2e'):
        assert math.isnan(pu.tofloat(token))


def _write_final_log(path, bound):
    path.write_text(
        "SCIP Status : problem is solved [optimal solution found]\n"
        f"Primal Bound : {bound}\nDual Bound : {bound}\nSolving Time : 0.01\n"
    )


def test_monitor_preserves_primal_and_dual_bounds_when_stopping_early(monkeypatch):
    lower, upper = _FakeProcess(), _FakeProcess()
    rows = {'lower': {'primal': .402, 'dual': .4, 'time': .1},
            'upper': {'primal': .403, 'dual': .405, 'time': .1}}
    monkeypatch.setattr(pu, 'parse_particular_bound_scip',
                        lambda filename, count: (1, [rows[filename].copy()]))
    monkeypatch.setattr(pu, 'check_process_end_scip', lambda *args: -1)
    monkeypatch.setattr(pu, 'wait_for_processes',
                        lambda *args, **kwargs: pytest.fail('Stopping threshold was ignored'))
    result = pu.parse_bounds_scip(lower, upper, filelower='lower', fileupper='upper',
                                 theta=.01, verbose=False)
    for index, name in enumerate(('lower', 'upper')):
        assert result[index]['primal'] == rows[name]['primal']
        assert result[index]['dual'] == rows[name]['dual']
        assert result[index]['end'] == -1
    assert result[2] == pytest.approx(.005)
    assert lower.terminated == upper.terminated == 1


def test_zero_deadline_does_not_wait_for_workers(monkeypatch, tmp_path):
    lower, upper = _FakeProcess(), _FakeProcess()
    log = tmp_path / 'empty.log'
    log.touch()
    monkeypatch.setattr(pu, 'wait_for_processes',
                        lambda *args, **kwargs: pytest.fail('Expired deadline was ignored'))
    result = pu.parse_bounds_scip(lower, upper, filelower=log, fileupper=log,
                                 maxtime=0, verbose=False)
    assert lower.terminated == upper.terminated == 1
    assert result[0]['end'] == result[1]['end'] == -1


def test_monitor_wakes_on_worker_completion_and_preserves_bounds(monkeypatch, tmp_path, capsys):
    lower, upper = _FakeProcess(), _FakeProcess()
    lower_log, upper_log = tmp_path / "lower.log", tmp_path / "upper.log"
    lower_log.touch()
    upper_log.touch()
    # One worker has already finished; waiting on it would spin instead of
    # blocking for the remaining worker.
    _write_final_log(lower_log, -0.5)
    lower.alive, lower.exitcode = False, 0
    waits = []

    def finish_upper(handles, timeout):
        assert handles == [upper.sentinel]
        waits.append(timeout)
        _write_final_log(upper_log, 0.5)
        upper.alive, upper.exitcode = False, 0
        return handles

    def reject_sleep(*args):
        pytest.fail("Finished SCIP results must not be delayed by a fixed sleep")

    monkeypatch.setattr(pu, "wait_for_processes", finish_upper)
    monkeypatch.setattr(pu.time, "sleep", reject_sleep)
    result = pu.parse_bounds_scip(lower, upper, filelower=lower_log,
                                 fileupper=upper_log, verbose=True)
    output = capsys.readouterr().out
    assert output.count("LOWER BOUND: Optimal solution found") == 1
    assert output.count("UPPER BOUND: Optimal solution found") == 1
    assert len(waits) == 1
    assert result[0]["primal"] == result[0]["dual"] == -0.5
    assert result[1]["primal"] == result[1]["dual"] == 0.5
    assert result[0]["end"] == result[1]["end"] == 1
    assert lower.terminated == upper.terminated == 0


def test_monitor_limits_wait_to_remaining_deadline(monkeypatch, tmp_path):
    lower, upper = _FakeProcess(), _FakeProcess()
    log = tmp_path / "empty.log"
    log.touch()
    clock = [0.0]
    waits = []

    def wait_until_deadline(handles, timeout):
        waits.append(timeout)
        clock[0] += timeout
        return []

    monkeypatch.setattr(pu.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(pu, "wait_for_processes", wait_until_deadline)
    result = pu.parse_bounds_scip(lower, upper, filelower=log, fileupper=log,
                                 maxtime=0.025, verbose=False)
    assert waits == [0.025]
    assert lower.terminated == upper.terminated == 1
    assert result[0]["end"] == result[1]["end"] == -1


def test_final_status_waits_for_worker_to_finish_writing(monkeypatch, tmp_path):
    worker = _FakeProcess()
    log = tmp_path / "partial.log"
    log.write_text("SCIP Status : problem is solved [optimal solution found]\n")
    assert pu.check_process_end_scip(worker, log, False) == -1
    assert worker.terminated == 0
    _write_final_log(log, 0.25)
    worker.alive, worker.exitcode = False, 0
    assert pu.check_process_end_scip(worker, log, False) == 1
    assert worker.terminated == 0


@pytest.mark.parametrize("exitcode", [0, 1])
def test_exited_worker_without_results_does_not_poll_forever(tmp_path, exitcode):
    worker = _FakeProcess()
    worker.alive, worker.exitcode = False, exitcode
    log = tmp_path / "failed.log"
    log.touch()
    with pytest.raises(RuntimeError, match="SCIP worker exited"):
        pu.check_process_end_scip(worker, log, False)


def test_parse_bounds_scip_handles_partial_completion(monkeypatch):
    monkeypatch.setattr(pu.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        pu,
        "parse_particular_bound_scip",
        lambda _filename, n_bound: (n_bound, []),
    )
    monkeypatch.setattr(
        pu,
        "check_process_end_scip",
        lambda _proc, filename, _verbose=True: 1 if filename == "lower.log" else 0,
    )
    monkeypatch.setattr(
        pu,
        "get_final_bound_scip",
        lambda _filename: {"primal": -0.25, "dual": -0.2, "time": 0.1},
    )

    p_lower = _FakeProcess()
    p_upper = _FakeProcess()
    i, j, _theta, _epsilon = pu.parse_bounds_scip(
        p_lower,
        p_upper,
        filelower="lower.log",
        fileupper="upper.log",
        verbose=False,
    )

    assert i["end"] == 1
    assert j["end"] == 0
    assert math.isnan(j["primal"])
    assert math.isnan(j["dual"])
    assert math.isnan(j["time"])


def test_parse_bounds_scip_infeasible_writes_safe_output(monkeypatch, tmp_path):
    monkeypatch.setattr(pu.time, "sleep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        pu,
        "parse_particular_bound_scip",
        lambda _filename, n_bound: (n_bound, []),
    )
    monkeypatch.setattr(
        pu,
        "check_process_end_scip",
        lambda _proc, _filename, _verbose=True: 0,
    )

    output_file = tmp_path / "bounds.csv"
    p_lower = _FakeProcess()
    p_upper = _FakeProcess()
    i, j, _theta, _epsilon = pu.parse_bounds_scip(
        p_lower,
        p_upper,
        filelower="lower.log",
        fileupper="upper.log",
        output=str(output_file),
        verbose=False,
    )

    assert i["end"] == 0
    assert j["end"] == 0
    lines = output_file.read_text().strip().splitlines()
    assert lines[0] == "bound,primal,dual,time"
    assert lines[1].startswith("lb,")
    assert lines[2].startswith("ub,")
    assert "nan" in lines[1]
    assert "nan" in lines[2]


@pytest.mark.parametrize('term,expected', [
    ([], '1'), (['0', 'x'], '0'), (['2', '3', 'x'], '6 x'),
    (['-1', '0.5', 'x', 'x'], '-0.5 x * x'),
    (['x'], 'x'), (['0.5'], '0.5'),
])
def test_pip_export_preserves_numeric_products(term, expected):
    assert pip_join_expr(term, ['x']) == expected


def test_missing_dual_bounds_do_not_assume_an_ate_range(monkeypatch):
    lower, upper = _FakeProcess(), _FakeProcess()
    clock = [0.0]
    waited = []
    monkeypatch.setattr(pu.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(pu, 'parse_particular_bound_scip',
                        lambda *args: (1, [{'primal': 2.0, 'dual': float('nan'), 'time': 0.0}]))
    monkeypatch.setattr(pu, 'check_process_end_scip', lambda *args: -1)
    def wait(handles, timeout):
        waited.append(timeout)
        clock[0] += timeout
    monkeypatch.setattr(pu, 'wait_for_processes', wait)
    result = pu.parse_bounds_scip(lower, upper, maxtime=.1, theta=3, verbose=False)
    assert waited  # A fictitious [-1, 1] interval would have stopped immediately.
    assert result[0]['dual'] == -float('inf')
    assert result[1]['dual'] == float('inf')


@pytest.mark.parametrize("status, message", [
    ("unbounded", "unbounded objective"),
    ("infeasible or unbounded", "infeasible or unbounded"),
    ("time limit reached", "time limit reached"),
])
def test_finished_worker_reports_actual_status(tmp_path, status, message):
    worker = _FakeProcess()
    worker.alive, worker.exitcode = False, 0
    log = tmp_path / "status.log"
    log.write_text(f"SCIP Status : problem is solved [{status}]\n")
    with pytest.raises(RuntimeError, match=message):
        pu.check_process_end_scip(worker, log, False)
