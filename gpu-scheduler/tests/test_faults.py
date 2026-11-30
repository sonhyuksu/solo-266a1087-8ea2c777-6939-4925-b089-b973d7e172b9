"""故障隔离 / 模拟自检 / 等待修复 相关测试：用 FakeClock 精确控制几秒后的结果。"""

import pytest

from app.scheduler import Scheduler, SchedulerError


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, sec):
        self.t += sec


@pytest.fixture()
def sched():
    clk = FakeClock()
    # 自检时长固定为 3 秒，用例里推进 3 秒即可出结果
    return Scheduler(clock=clk, self_check_seconds=3.0), clk


def gpu_state(s, mid, gid):
    return s.check_state(mid, gid)


# ---------------------------------------------------------------------- #
# 报故障：隔离 / 作业失败 / 健康卡归还
# ---------------------------------------------------------------------- #
def test_fault_isolates_gpu_and_stops_allocation(sched):
    s, clk = sched
    s.report_fault("m1", "1")
    assert gpu_state(s, "m1", "1")["isolated"] is True
    # 只请求 1 卡的作业只能拿健康卡，不会拿到故障卡
    j = s.submit("one", 1, 10)
    assert j["status"] == "running"
    assert j["machine"] == "m1" and j["gpu_ids"] == ["0"]
    # m1 只剩 1 张健康卡，2 卡作业只能去 m2
    two = s.submit("two", 2, 10)
    assert two["status"] == "running" and two["machine"] == "m2"


def test_fault_fails_whole_job_and_returns_healthy_gpus(sched):
    s, clk = sched
    running = s.submit("a", 2, 30)
    other = s.submit("b", 1, 30)
    assert running["machine"] == "m1" and running["gpu_ids"] == ["0", "1"]
    assert other["machine"] == "m2"

    result = s.report_fault("m1", "1")
    assert result["machine_id"] == "m1" and result["gpu_id"] == "1"
    assert result["failed_job_id"] == running["id"] or result[
        "failed_job"
    ]["id"] == running["id"]

    job = s.jobs[running["id"]]
    assert job["status"] == "failed"
    assert job["gpu_ids"] == []
    # 同作业占用的健康卡 m1-0 已归还
    assert s.machines["m1"].gpus["0"].occupant is None
    # 其他在跑作业照常运行
    assert s.jobs[other["id"]]["status"] == "running"
    snap = s.snapshot()
    assert snap["summary"]["failed"] == 1


def test_healthy_gpu_freed_can_take_next_job_immediately(sched):
    s, clk = sched
    a = s.submit("a", 2, 30)
    s.report_fault("m1", "0")
    assert s.jobs[a["id"]]["status"] == "failed"
    nxt = s.submit("next", 1, 5)  # m1-1 是健康卡，已立刻归还
    assert nxt["status"] == "running"
    assert nxt["machine"] == "m1" and nxt["gpu_ids"] == ["1"]


def test_fault_invalidates_existing_self_check(sched):
    s, clk = sched
    s.report_fault("m1", "0")
    s.start_self_check("m1", "0", "pass")
    assert gpu_state(s, "m1", "0")["check"]["status"] == "checking"
    # 自检还没出结果又报一次故障：旧自检作废
    s.report_fault("m1", "0")
    st = gpu_state(s, "m1", "0")
    assert st["isolated"] is True
    assert st["check"] is None
    clk.advance(5)
    s.tick()
    assert gpu_state(s, "m1", "0")["isolated"] is True


# ---------------------------------------------------------------------- #
# 模拟自检
# ---------------------------------------------------------------------- #
def test_self_check_pass_restores_gpu_after_delay(sched):
    s, clk = sched
    s.submit("fill1", 2, 60)  # 占满 m1
    s.submit("fill2", 2, 60)  # 占满 m2
    s.report_fault("m1", "0")  # fill1 整项失败，m1 两张卡归还
    s.start_self_check("m1", "0", "pass")
    st = gpu_state(s, "m1", "0")
    assert st["isolated"] is True and st["check"]["status"] == "checking"
    # 自检期间同机器的健康卡 m1-1 照常可分配
    one = s.submit("one", 1, 60)
    assert one["status"] == "running"
    assert one["machine"] == "m1" and one["gpu_ids"] == ["1"]
    # 2 卡作业在自检期间凑不齐健康卡，继续排队
    j = s.submit("w", 2, 5)
    assert j["status"] == "waiting"

    clk.advance(2)
    s.tick()
    assert gpu_state(s, "m1", "0")["check"]["status"] == "checking"
    assert gpu_state(s, "m1", "0")["isolated"] is True

    clk.advance(1)
    s.tick()
    st = gpu_state(s, "m1", "0")
    assert st["check"]["status"] == "passed"
    assert st["isolated"] is False
    # 卡恢复后，等待的作业仍需等健康卡归还（m1-1 和 m2 都在 60s 还）
    assert s.jobs[j["id"]]["status"] == "waiting"
    assert s.snapshot()["head_eta_in_sec"] == 57
    clk.advance(57)
    s.tick()
    assert s.jobs[j["id"]]["status"] == "running"
    assert s.jobs[j["id"]]["machine"] == "m1"


def test_self_check_fail_keeps_gpu_isolated(sched):
    s, clk = sched
    s.report_fault("m1", "1")
    r = s.start_self_check("m1", "1", "fail")
    assert r["preset"] == "fail"
    clk.advance(3)
    s.tick()
    st = gpu_state(s, "m1", "1")
    assert st["isolated"] is True
    assert st["check"]["status"] == "failed"


def test_self_check_requires_isolated_gpu_and_valid_preset(sched):
    s, clk = sched
    with pytest.raises(SchedulerError):
        s.start_self_check("m1", "0", "pass")  # 健康卡不能自检
    s.report_fault("m1", "0")
    with pytest.raises(SchedulerError):
        s.start_self_check("m1", "0", "maybe")  # 预设只能是通过/失败
    s.start_self_check("m1", "0", "pass")
    with pytest.raises(SchedulerError):
        s.start_self_check("m1", "0", "pass")  # 进行中不重复发起


def test_self_check_presets_accept_chinese(sched):
    s, clk = sched
    s.report_fault("m1", "0")
    s.start_self_check("m1", "0", "通过")
    clk.advance(3)
    s.tick()
    assert gpu_state(s, "m1", "0")["isolated"] is False


def test_healthy_gpus_allocated_during_self_check(sched):
    s, clk = sched
    s.report_fault("m1", "1")
    s.start_self_check("m1", "1", "pass")
    # 自检期间同机器的健康卡照常分配
    j = s.submit("during", 1, 10)
    assert j["status"] == "running"
    assert j["machine"] == "m1" and j["gpu_ids"] == ["0"]
    # 自检通过后也不抢占正在跑的作业
    clk.advance(3)
    s.tick()
    assert s.jobs[j["id"]]["status"] == "running"


# ---------------------------------------------------------------------- #
# 队首 ETA：只用健康卡
# ---------------------------------------------------------------------- #
def test_head_eta_uses_only_healthy_gpus(sched):
    s, clk = sched
    s.submit("a", 2, 10)  # 占满 m1，10s 后还
    s.submit("b", 2, 20)  # 占满 m2，20s 后还
    # 两台机器都占满：队首 2 卡作业 ETA = 10s（m1 先还）
    head = s.submit("head", 2, 5)
    assert s.snapshot()["head_eta_in_sec"] == 10
    # 隔离 m1-1：m1 只剩 1 张健康卡，凑不齐 2 张；ETA 改为只看 m2
    s.report_fault("m1", "1")
    assert s.snapshot()["head_eta_in_sec"] == 20  # m2-0 在 20s 时归还
    assert s.jobs[head["id"]]["status"] == "waiting"

    # 再隔离 m2-1：两台机器都只剩 1 张健康卡 -> 等待修复，不再推算 ETA
    s.report_fault("m2", "1")
    assert s.jobs[head["id"]]["status"] == "waiting_repair"
    assert s.snapshot()["head_eta_in_sec"] is None

    # 恢复 m2-1 后，m2 立刻凑齐 2 张健康卡，2 卡作业恢复供卡并开跑
    s.start_self_check("m2", "1", "pass")
    clk.advance(3)
    s.tick()
    assert s.jobs[head["id"]]["status"] == "running"
    assert s.jobs[head["id"]]["machine"] == "m2"


def test_isolated_gpu_not_counted_for_backfill(sched):
    s, clk = sched
    s.submit("big", 2, 30)   # m1 占满
    s.submit("long", 1, 30)  # m2-0
    s.report_fault("m2", "1")  # m2-1 隔离
    head = s.submit("head", 2, 5)
    # m2 只剩 1 张健康卡，永远凑不齐 2 卡；m1 要 30s -> ETA 30
    assert s.snapshot()["head_eta_in_sec"] == 30
    # m2 的“空闲”其实是隔离卡，不能让 1 卡作业插跑
    j = s.submit("插入", 1, 5)
    assert j["status"] == "waiting"
    assert s.jobs[head["id"]]["status"] == "waiting"


# ---------------------------------------------------------------------- #
# 所需卡数超过每台机器的健康卡总数 -> 等待修复并跳过
# ---------------------------------------------------------------------- #
def test_job_needing_more_than_healthy_total_is_waiting_repair(sched):
    s, clk = sched
    # 两台机器各隔离一张卡：健康卡总数都是 1，2 卡作业无法在任何机器上开跑
    s.report_fault("m1", "1")
    s.report_fault("m2", "1")
    stuck = s.submit("stuck", 2, 5)
    assert stuck["status"] == "waiting_repair"
    snap = s.snapshot()
    assert snap["queue"][0]["job_id"] == stuck["id"]
    assert snap["queue"][0]["waiting_repair"] is True
    assert snap["head_eta_in_sec"] is None  # 没有有效队首，不推算 ETA

    # 后到的 1 卡作业照常运行，不受“等待修复”作业阻挡
    ok = s.submit("ok", 1, 10)
    assert ok["status"] == "running"
    assert ok["machine"] == "m1" and ok["gpu_ids"] == ["0"]


def test_waiting_repair_skipped_for_following_jobs(sched):
    s, clk = sched
    s.submit("meet1", 1, 10)  # 占 m1-0，10s 还
    s.report_fault("m1", "1")
    s.report_fault("m2", "1")
    stuck = s.submit("stuck", 2, 5)   # 等待修复，跳过
    head = s.submit("head", 1, 10)    # 有效队首：m2-0 空闲，立刻开跑
    snap = s.snapshot()
    assert snap["queue"][0]["job_id"] == stuck["id"]
    assert snap["queue"][0]["is_head"] is False
    assert s.jobs[head["id"]]["status"] == "running"
    assert s.jobs[head["id"]]["machine"] == "m2"
    assert snap["head_eta_in_sec"] is None  # 队列中已无排队作业

    nxt = s.submit("next", 1, 5)  # 队首 ETA = m1-0 的还卡时刻 10s
    assert s.jobs[stuck["id"]]["status"] == "waiting_repair"
    assert s.jobs[nxt["id"]]["status"] == "waiting"
    snap = s.snapshot()
    assert snap["queue"][0]["job_id"] == stuck["id"]
    assert snap["queue"][1]["job_id"] == nxt["id"]
    assert snap["queue"][1]["is_head"] is True
    assert snap["head_eta_in_sec"] == 10
    clk.advance(10)
    s.tick()
    assert s.jobs[nxt["id"]]["status"] == "running"
    assert s.jobs[nxt["id"]]["machine"] == "m1"
    assert s.jobs[stuck["id"]]["status"] == "waiting_repair"


def test_waiting_repair_job_resumes_after_restore_in_submit_order(sched):
    s, clk = sched
    s.report_fault("m1", "1")
    s.report_fault("m2", "1")
    first = s.submit("first", 2, 5)    # 等待修复
    second = s.submit("second", 2, 5)  # 也是等待修复
    assert s.jobs[first["id"]]["status"] == "waiting_repair"
    assert s.jobs[second["id"]]["status"] == "waiting_repair"

    # 恢复 m1-1：m1 健康卡=2，第一个作业重新满足同机健康卡数要求并立刻开跑
    s.start_self_check("m1", "1", "pass")
    clk.advance(3)
    s.tick()
    assert s.jobs[first["id"]]["status"] == "running"
    assert s.jobs[first["id"]]["machine"] == "m1"
    # 此时两台机器的健康卡总数都 >= 2，第二个作业不再超出上限：
    # 它仍是普通排队作业（暂无可用健康卡），保持原提交顺序排在第一
    assert s.jobs[second["id"]]["status"] == "waiting"
    assert s.snapshot()["queue"][0]["job_id"] == second["id"]
    assert s.snapshot()["head_eta_in_sec"] == 5  # m1 的两张卡 5s 后归还

    # 恢复 m2-1 后，m2 立刻能凑齐 2 张健康卡，第二个作业按原提交顺序开跑
    s.start_self_check("m2", "1", "pass")
    clk.advance(3)
    s.tick()
    assert s.jobs[second["id"]]["status"] == "running"
    assert s.jobs[second["id"]]["machine"] == "m2"


def test_restore_reverts_waiting_repair_to_normal_waiting(sched):
    s, clk = sched
    s.report_fault("m1", "1")
    s.report_fault("m2", "1")
    s.submit("two", 2, 5)
    assert s.snapshot()["summary"]["waiting_repair"] == 1
    s.start_self_check("m1", "1", "pass")
    s.start_self_check("m2", "1", "pass")
    clk.advance(3)
    s.tick()
    assert s.snapshot()["summary"]["waiting_repair"] == 0


def test_fault_on_idle_gpu_does_not_fail_others(sched):
    s, clk = sched
    a = s.submit("a", 1, 10)  # m1-0
    b = s.submit("b", 1, 10)  # m1-1
    s.report_fault("m2", "0")  # 空闲卡
    assert s.jobs[a["id"]]["status"] == "running"
    assert s.jobs[b["id"]]["status"] == "running"
    snap = s.snapshot()
    assert snap["summary"]["failed"] == 0
    assert snap["summary"]["isolated_gpus"] == 1


def test_extend_rejected_after_owning_job_failed_by_fault(sched):
    s, clk = sched
    fill = s.submit("fill", 2, 10)    # m1 20s 还
    victim = s.submit("victim", 2, 30)  # m2
    head = s.submit("head", 2, 5)
    assert s.snapshot()["head_eta_in_sec"] == 10
    # 故障让 victim 整项失败：不能再续时
    s.report_fault("m2", "0")
    assert s.jobs[victim["id"]]["status"] == "failed"
    with pytest.raises(SchedulerError):
        s.extend(victim["id"], 5)
    # 队首照常按健康卡归还时间在 10s 开跑（m1 与 m2 都在 10s 凑齐健康卡）
    clk.advance(10)
    s.tick()
    assert s.jobs[head["id"]]["status"] == "running"
    assert s.jobs[head["id"]]["machine"] in ("m1", "m2")
    used = s.jobs[head["id"]]["gpu_ids"]
    assert "m2" != s.jobs[head["id"]]["machine"] or "0" not in used


def test_backfill_not_allowed_on_isolated_card(sched):
    s, clk = sched
    s.submit("big", 2, 30)   # m1 占满
    s.submit("long", 1, 30)  # m2-0，30s 还
    s.report_fault("m2", "1")
    head = s.submit("short", 1, 5)  # 等 m2-0 的 30s（m1 两张 30s 还）
    assert s.snapshot()["head_eta_in_sec"] == 30
    assert s.jobs[head["id"]]["status"] == "waiting"
    # 隔离卡 m2-1 不能用来插跑任何作业
    later = s.submit("later", 1, 5)
    assert later["status"] == "waiting"
    clk.advance(30)
    s.tick()
    # 30s 时 m1、m2-0 全归还：head 与 later 依次开跑，但都用不到隔离卡
    all_running = [
        (j["machine"], j["gpu_ids"]) for j in s.jobs.values()
        if j["status"] == "running"
    ]
    assert all("m2" not in m or "1" not in g for m, g in all_running)


def test_waiting_repair_does_not_block_insertion_before_valid_head(sched):
    s, clk = sched
    s.report_fault("m1", "1")
    s.report_fault("m2", "1")
    # 每台机器只剩 1 张健康卡：2 卡作业标为等待修复
    hold = s.submit("hold", 1, 10)    # 占住 m1-0
    stuck = s.submit("stuck", 2, 5)   # 等待修复，跳过
    assert s.jobs[stuck["id"]]["status"] == "waiting_repair"
    # m2-0 空着：后到的 1 卡作业作为有效队首直接开跑
    one = s.submit("one", 1, 10)
    assert one["status"] == "running"
    assert one["machine"] == "m2" and one["gpu_ids"] == ["0"]
    # 再来一个 1 卡作业：两台机器唯一健康卡都被占，等 m1-0 在 10s 归还
    two = s.submit("two", 1, 5)
    assert two["status"] == "waiting"
    assert s.snapshot()["head_eta_in_sec"] == 10
    clk.advance(10)
    s.tick()
    assert s.jobs[two["id"]]["status"] == "running"
    assert s.jobs[two["id"]]["machine"] == "m1"
    # 等待修复的作业保持原顺序留在队列
    assert [q["job_id"] for q in s.snapshot()["queue"]] == [stuck["id"]]


def test_self_check_restores_multiple_cards_in_order(sched):
    s, clk = sched
    # 两台机器各占满 2 张；让 m1、m2 的健康卡数都降到 1
    s.submit("big1", 2, 10)  # m1
    s.submit("big2", 2, 30)  # m2
    s.report_fault("m1", "1")  # big1 整项失败，m1 两张卡归还；m1 健康卡=1
    s.report_fault("m2", "1")  # big2 整项失败，m2 两张卡归还；m2 健康卡=1
    # 两台机器都只剩 1 张健康卡：2 卡作业无法开跑 -> 等待修复
    stuck = s.submit("stuck", 2, 5)
    assert s.jobs[stuck["id"]]["status"] == "waiting_repair"
    assert s.snapshot()["head_eta_in_sec"] is None
    # 同一时刻两台机器都各有 1 张健康卡空闲，但不要被 1 卡作业抢去：
    s.submit("hold1", 1, 60)  # m1-0
    s.submit("hold2", 1, 60)  # m2-0

    # 恢复 m1-1：m1 健康卡=2（但 m1-0 仍被 hold1 占用到 60s）-> ETA 60s
    s.start_self_check("m1", "1", "pass")
    clk.advance(3)
    s.tick()
    assert s.jobs[stuck["id"]]["status"] == "waiting"
    assert s.snapshot()["head_eta_in_sec"] == 57

    # 恢复 m2-1：m2 也凑齐 2 张健康卡（m2-0 同样被占），ETA 仍 57s
    s.start_self_check("m2", "1", "pass")
    clk.advance(3)
    s.tick()
    assert s.jobs[stuck["id"]]["status"] == "waiting"
    assert s.snapshot()["summary"]["isolated_gpus"] == 0

    clk.advance(57)
    s.tick()
    assert s.jobs[stuck["id"]]["status"] == "running"
    assert s.jobs[stuck["id"]]["machine"] == "m1"


def test_gpu_fault_after_job_finished_is_not_failure(sched):
    s, clk = sched
    j = s.submit("short", 2, 5)
    clk.advance(5)
    s.tick()  # 作业已正常完成
    res = s.report_fault("m1", "0")
    assert s.jobs[j["id"]]["status"] == "done"
    assert "failed_job" not in res or not res["failed_job"]


def test_reset_clears_isolation_and_checks(sched):
    s, clk = sched
    s.report_fault("m1", "0")
    s.start_self_check("m1", "0", "pass")
    s.reset()
    st = gpu_state(s, "m1", "0")
    assert st["isolated"] is False and st["check"] is None
    j = s.submit("x", 2, 5)
    assert j["status"] == "running"
    assert j["machine"] == "m1" and j["gpu_ids"] == ["0", "1"]
