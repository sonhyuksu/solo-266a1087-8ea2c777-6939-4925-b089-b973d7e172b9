"""GPU 排程核心引擎。

规则要点：
- 两台模拟双卡机器，作业必须一次拿齐同一台机器上的卡。
- 值班员可以逐卡报故障；故障卡立即隔离并停止分配。
- 正在使用故障卡的作业整项失败，该作业占用的健康卡立即归还，其他在跑作业照常运行。
- 隔离卡可发起模拟自检，由值班员预设“通过”或“失败”，几秒后出结果；
  自检期间该卡仍不可分配，但同机器的健康卡照常分配。
- 只有最近一次报故障之后发起的自检通过，隔离卡才恢复健康、重新供卡。
- 队首 ETA 只用健康卡推算；排队作业所需卡数超过每一台机器的健康卡总数时，
  该作业标为“等待修复”并暂时跳过，其余作业沿用原调度规则。
- 卡恢复后，重新满足同机健康卡数量要求的作业按原提交顺序参加调度。
- 后到作业插跑（backfill）或运行中作业续时，只要存在一种安排能保住有效队首
  ETA 就准许，否则拒绝；续时只有获准后才修改还卡时刻。
- 作业到时自动还卡，自检到期自动出结果；每次状态变化后立即重新调度。
- 所有公开方法都在同一把锁内完成“检查 + 修改”，并发申请同样守住队首 ETA。
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

# 内置两台模拟的双卡机器
MACHINES = [
    {"id": "m1", "name": "机器 1", "gpu_ids": ["0", "1"]},
    {"id": "m2", "name": "机器 2", "gpu_ids": ["0", "1"]},
]

MAX_GPUS_PER_JOB = max(len(m["gpu_ids"]) for m in MACHINES)
MAX_DURATION = 24 * 3600

# 模拟自检从发起到出结果所需的秒数（“几秒后出结果”）
SELF_CHECK_SECONDS = 2.0

CHECK_PASS = "pass"
CHECK_FAIL = "fail"


@dataclass
class Gpu:
    """单张卡的运行状态：占用、隔离（故障）与最近一次自检。"""

    id: str
    occupant: Optional[str] = None
    # 故障隔离标记：为 True 时这张卡不会被分配
    isolated: bool = False
    # 故障序号：每报一次故障加一；只有该序号之后发起的自检才可能恢复此卡
    fault_seq: int = 0
    fault_at: Optional[float] = None
    # 最近一次自检：None 或
    # {"status": checking|passed|failed, "preset": pass|fail,
    #  "started_at": float, "due_at": float, "finished_at": float|None,
    #  "fault_seq": int}
    check: Optional[dict] = None


@dataclass
class Machine:
    id: str
    name: str
    gpu_ids: list[str]
    gpus: dict[str, Gpu] = field(default_factory=dict)

    @property
    def occupant(self) -> "_OccupantView":
        """兼容旧视图：gpu_id -> 占用作业 id，可读也可写（写入即更新对应 Gpu）。"""
        return _OccupantView(self)


class SchedulerError(ValueError):
    """输入或操作不合法（映射为 HTTP 400）。"""


class _OccupantView:
    """machine.occupant 的兼容视图：读返回 {gpu_id: job_id}，写同步到底层 Gpu。"""

    def __init__(self, machine: Machine) -> None:
        self._machine = machine

    def _readable(self) -> dict[str, Optional[str]]:
        machine = self._machine
        return {gid: machine.gpus[gid].occupant for gid in machine.gpu_ids}

    def __getitem__(self, gpu_id: str):
        return self._machine.gpus[gpu_id].occupant

    def __setitem__(self, gpu_id: str, job_id: Optional[str]) -> None:
        self._machine.gpus[gpu_id].occupant = job_id

    def __iter__(self):
        return iter(self._machine.gpu_ids)

    def __len__(self) -> int:
        return len(self._machine.gpu_ids)

    def __contains__(self, gpu_id) -> bool:
        return gpu_id in self._machine.gpus

    def keys(self):
        return self._readable().keys()

    def values(self):
        return self._readable().values()

    def items(self):
        return self._readable().items()

    def get(self, gpu_id: str, default=None):
        gpu = self._machine.gpus.get(gpu_id)
        return default if gpu is None else gpu.occupant

    def __eq__(self, other) -> bool:
        if isinstance(other, _OccupantView):
            return self._readable() == other._readable()
        if isinstance(other, dict):
            return self._readable() == other
        return NotImplemented

    def __repr__(self) -> str:
        return repr(self._readable())


def _split_gpu_ref(machine_ref, gpu_ref=None) -> tuple[str, str]:
    """接受 ("m1", "0") 或合并引用 ("m1:0" / "m1/gpu0")。"""
    if gpu_ref is None and machine_ref is not None:
        text = str(machine_ref)
        for sep in (":", "/", ".", "-"):
            if sep in text:
                left, _, right = text.partition(sep)
                if left and right:
                    return left, right
        raise SchedulerError("缺少参数：machine_id / gpu_id")
    if machine_ref is None or gpu_ref is None:
        raise SchedulerError("缺少参数：machine_id / gpu_id")
    return str(machine_ref), str(gpu_ref)


class Scheduler:
    def __init__(
        self,
        clock: Optional[Callable[[], float]] = None,
        self_check_seconds: Optional[float] = None,
        **options,
    ) -> None:
        self._clock = clock or time.monotonic
        # 兼容不同的参数命名（例如 check_seconds / check_delay / self_check_delay）
        for alias in ("check_seconds", "check_delay", "self_check_delay", "check_duration"):
            if self_check_seconds is None and options.get(alias) is not None:
                self_check_seconds = options[alias]
        env_seconds = os.environ.get("SELF_CHECK_SECONDS")
        if self_check_seconds is None and env_seconds:
            try:
                self_check_seconds = float(env_seconds)
            except ValueError:
                self_check_seconds = None
        if self_check_seconds is None:
            self_check_seconds = SELF_CHECK_SECONDS
        if (
            isinstance(self_check_seconds, bool)
            or not isinstance(self_check_seconds, (int, float))
            or self_check_seconds <= 0
        ):
            raise SchedulerError("自检时长必须是正数秒")
        self._self_check_seconds = float(self_check_seconds)
        self.machines: dict[str, Machine] = {
            m["id"]: Machine(
                id=m["id"],
                name=m["name"],
                gpu_ids=list(m["gpu_ids"]),
                gpus={
                    g: Gpu(id=g)
                    for g in m["gpu_ids"]
                },
            )
            for m in MACHINES
        }
        self.jobs: dict[str, dict] = {}
        # 等待队列，保存作业 id，顺序即提交顺序（包含暂时跳过的“等待修复”作业）
        self.queue: list[str] = []
        self._seq = 0
        self.lock = threading.RLock()
        self._timer: Optional[threading.Timer] = None
        self._timer_deadline: Optional[float] = None

    # ------------------------------------------------------------------ #
    # 对外操作
    # ------------------------------------------------------------------ #
    def submit(self, name: str, gpus: int, duration: int) -> dict:
        """提交一个新作业，入队后立即尝试调度。"""
        gpus, duration = self._validate_request(gpus, duration)
        with self.lock:
            self._seq += 1
            jid = f"J{self._seq:03d}"
            now = self._clock()
            job = {
                "id": jid,
                "name": (name or "").strip() or jid,
                "gpus": gpus,
                "duration": duration,
                "status": "waiting",
                "machine": None,
                "gpu_ids": [],
                "submitted_at": now,
                "start_at": None,
                "release_at": None,
                "extensions": [],
                "failed_at": None,
                "failure": None,
            }
            self.jobs[jid] = job
            self.queue.append(jid)
            self._schedule(now)
            return job

    def extend(self, job_id: str, extra: int) -> dict:
        """运行中的作业申请续时；会推迟队首 ETA 则拒绝，且不改还卡时刻。"""
        if not isinstance(extra, int) or isinstance(extra, bool) or extra <= 0:
            raise SchedulerError("续时时长必须是正整数秒")
        if extra > MAX_DURATION:
            raise SchedulerError(f"续时时长不能超过 {MAX_DURATION} 秒")
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise SchedulerError(f"作业 {job_id} 不存在")
            if job["status"] != "running":
                raise SchedulerError("只有运行中的作业可以续时")
            now = self._clock()
            self._expire_locked(now)
            if job["status"] != "running":
                raise SchedulerError("只有运行中的作业可以续时")
            new_release = job["release_at"] + extra
            eta = self._head_eta_locked(now)
            if eta is not None and new_release > eta:
                # 续时跨过了队首开跑时间：必须仍能在 eta 把队首安排下去
                feasible = self._head_feasible_at_locked(
                    eta, extra_busy={job["machine"]: job["gpus"]}
                )
                if not feasible:
                    raise SchedulerError(
                        "续时会推迟队首作业的最早开跑时间，已拒绝"
                    )
            # 获准之后才修改还卡时刻
            job["release_at"] = new_release
            job["extensions"].append(
                {"at": now, "extra": extra, "release_at": new_release}
            )
            self._arm_timer_locked(now)
            return job

    def report_fault(self, machine_id, gpu_id=None) -> dict:
        """值班员逐卡报故障：立即隔离该卡；若它正被作业使用，该作业整项失败。

        machine_id/gpu_id 也接受合并引用（如 "m1:0"、"m1/gpu0"）。返回
        {"machine_id", "gpu_id", "isolated", "failed_job_id", "failed_job"}。
        同一张卡可以重复报故障，每次报故障都会作废此前发起的自检
        （只认最近一次故障之后发起的自检）。
        """
        machine_ref, gpu_ref = _split_gpu_ref(machine_id, gpu_id)
        with self.lock:
            machine, gpu = self._get_gpu_locked(machine_ref, gpu_ref)
            now = self._clock()
            # 已经到时的作业先正常完成，避免把刚好跑完的作业算成故障失败
            self._expire_locked(now)

            failed_job: Optional[dict] = None
            occupant = gpu.occupant
            if occupant is not None:
                job = self.jobs[occupant]
                if job["status"] == "running":
                    self._fail_job_locked(job, machine.id, gpu.id, now)
                    failed_job = job

            gpu.isolated = True
            gpu.fault_seq += 1
            gpu.fault_at = now
            # 这次故障晚于已有的自检，旧自检作废
            gpu.check = None

            self._schedule(now)
            return {
                "machine_id": machine.id,
                "gpu_id": gpu.id,
                "isolated": True,
                "failed_job_id": failed_job["id"] if failed_job else None,
                "failed_job": failed_job,
            }

    def start_self_check(self, machine_id, gpu_id=None, result=None) -> dict:
        """为隔离卡发起模拟自检，result 预设为 pass/通过 或 fail/失败。

        结果在 self_check_seconds 秒后由定时器自动揭晓；自检期间该卡仍隔离，
        同机器健康卡照常分配。返回自检状态摘要。
        """
        machine_ref, gpu_ref = _split_gpu_ref(machine_id, gpu_id)
        if result is None:
            raise SchedulerError("缺少自检预设结果（pass 或 fail）")
        outcome = self._normalize_check_result(result)
        with self.lock:
            machine, gpu = self._get_gpu_locked(machine_ref, gpu_ref)
            if not gpu.isolated:
                raise SchedulerError("只有隔离卡可以发起自检")
            if gpu.check is not None and gpu.check["status"] == "checking":
                raise SchedulerError("该卡的自检正在进行中，请等待结果")
            now = self._clock()
            self._expire_locked(now)
            due_at = now + self._self_check_seconds
            gpu.check = {
                "status": "checking",
                "preset": outcome,
                "started_at": now,
                "due_at": due_at,
                "finished_at": None,
                "fault_seq": gpu.fault_seq,
            }
            self._schedule(now)
            return {
                "machine_id": machine.id,
                "gpu_id": gpu.id,
                "status": "checking",
                "preset": outcome,
                "preset_text": "通过"
                if outcome == CHECK_PASS
                else "失败",
                "due_at": due_at,
                "seconds": self._self_check_seconds,
                "check": dict(gpu.check),
            }

    # 常用别名，方便从不同入口调用
    def mark_fault(self, machine_id, gpu_id=None) -> dict:
        return self.report_fault(machine_id, gpu_id)

    fault = mark_fault

    def run_self_check(self, machine_id, gpu_id=None, result=None) -> dict:
        return self.start_self_check(machine_id, gpu_id, result)

    self_check = run_self_check
    start_check = run_self_check

    def reset(self) -> None:
        """清空全部作业，并清除隔离/自检状态（演示页“重置”按钮使用）。"""
        with self.lock:
            self._cancel_timer_locked()
            self.jobs.clear()
            self.queue.clear()
            self._seq = 0
            for machine in self.machines.values():
                for gpu in machine.gpus.values():
                    gpu.occupant = None
                    gpu.isolated = False
                    gpu.fault_seq = 0
                    gpu.fault_at = None
                    gpu.check = None

    def shutdown(self) -> None:
        with self.lock:
            self._cancel_timer_locked()

    def tick(self) -> None:
        """手动推进一轮“自检/到时处理 + 调度”，主要给测试用。"""
        with self.lock:
            now = self._clock()
            self._schedule(now)

    # 常用别名
    def advance(self) -> None:
        self.tick()

    def check_state(self, machine_id, gpu_id=None) -> dict:
        """查询单卡状态（供页面/调试使用）。"""
        machine_ref, gpu_ref = _split_gpu_ref(machine_id, gpu_id)
        with self.lock:
            machine, gpu = self._get_gpu_locked(machine_ref, gpu_ref)
            now = self._clock()
            self._schedule(now)
            return {
                "machine_id": machine.id,
                "gpu_id": gpu.id,
                "isolated": gpu.isolated,
                "fault_seq": gpu.fault_seq,
                "occupant": gpu.occupant,
                "check": dict(gpu.check) if gpu.check else None,
            }

    def self_check_status(self, machine_id, gpu_id=None) -> dict:
        return self.check_state(machine_id, gpu_id)

    # ------------------------------------------------------------------ #
    # 故障处理
    # ------------------------------------------------------------------ #
    def _fail_job_locked(
        self, job: dict, machine_id: str, gpu_id: str, now: float
    ) -> None:
        """故障卡上的作业整项失败，并立即归还该作业占用的全部健康卡。"""
        if job["machine"] is not None:
            machine = self.machines[job["machine"]]
            for gid in job["gpu_ids"]:
                gpu = machine.gpus.get(gid)
                if gpu is not None and gpu.occupant == job["id"]:
                    gpu.occupant = None
        job["status"] = "failed"
        job["machine"] = None
        job["gpu_ids"] = []
        job["release_at"] = None
        job["failed_at"] = now
        job["failure"] = {
            "machine": machine_id,
            "machine_name": self.machines[machine_id].name,
            "gpu_id": gpu_id,
            "at": now,
            "reason": f"{self.machines[machine_id].name} GPU {gpu_id} 报故障",
        }

    def _process_checks_locked(self, now: float) -> None:
        """揭晓到期的模拟自检结果。只有最近一次故障之后发起的自检能恢复卡。"""
        for machine in self.machines.values():
            for gpu in machine.gpus.values():
                check = gpu.check
                if check is None or check["status"] != "checking":
                    continue
                if check["due_at"] > now:
                    continue
                check["finished_at"] = now
                if (
                    check["preset"] == CHECK_PASS
                    and check["fault_seq"] == gpu.fault_seq
                    and gpu.isolated
                ):
                    gpu.isolated = False
                    check["status"] = "passed"
                else:
                    check["status"] = "failed"

    # ------------------------------------------------------------------ #
    # 调度主流程
    # ------------------------------------------------------------------ #
    def _schedule(self, now: float) -> None:
        self._process_checks_locked(now)
        self._expire_locked(now)
        self._refresh_queue_status_locked()
        self._allocate_locked(now)
        self._arm_timer_locked(now)

    def _expire_locked(self, now: float) -> None:
        """到时自动还卡：释放所有 release_at <= now 的运行中作业。"""
        for job in self.jobs.values():
            if (
                job["status"] == "running"
                and job["release_at"] is not None
                and job["release_at"] <= now
            ):
                machine = self.machines[job["machine"]]
                for g in job["gpu_ids"]:
                    if machine.gpus[g].occupant == job["id"]:
                        machine.gpus[g].occupant = None
                job["status"] = "done"
                job["gpu_ids"] = []
                job["machine"] = None

    def _refresh_queue_status_locked(self) -> None:
        """维护“等待修复”状态：所需卡数超过每一台机器的健康卡总数时暂时跳过。"""
        max_healthy = max(
            (self._healthy_total_locked(m) for m in self.machines.values()),
            default=0,
        )
        for jid in self.queue:
            job = self.jobs[jid]
            if job["status"] not in ("waiting", "waiting_repair"):
                continue
            if job["gpus"] > max_healthy:
                job["status"] = "waiting_repair"
            else:
                job["status"] = "waiting"

    def _allocate_locked(self, now: float) -> None:
        """从有效队首开始尝试分卡。

        “等待修复”的作业暂时跳过，不参与队首 ETA；其余作业沿用原规则：
        队首优先，后到作业只能做不影响队首 ETA 的插跑。
        """
        allocated = True
        while allocated:
            allocated = False
            head_id = self._effective_head_locked()
            # 每轮重新计算队首 ETA（插跑只可能让它不变或更早）
            eta = self._head_eta_locked(now)
            for jid in list(self.queue):
                job = self.jobs[jid]
                if job["status"] == "waiting_repair":
                    continue
                mid = self._find_machine_locked(job["gpus"], now, extra_busy=None)
                if mid is None:
                    continue
                if jid != head_id:
                    release = now + job["duration"]
                    if eta is None:
                        # 没有有效队首（队列里只有“等待修复”作业），可自由开跑
                        safe = True
                    else:
                        # 插跑作业在队首开跑前就能还卡，一定安全
                        safe = release <= eta
                        if not safe:
                            # 否则模拟它占住卡，看队首是否仍能在 eta 开跑
                            safe = self._head_feasible_at_locked(
                                eta, extra_busy={mid: job["gpus"]}
                            )
                    if not safe:
                        continue  # 不许插跑，留在队里，继续看后面的作业
                self._place_locked(job, mid, now)
                self.queue.remove(jid)
                allocated = True
                break  # 队首可能已变化，重新扫描

    def _place_locked(self, job: dict, mid: str, now: float) -> None:
        machine = self.machines[mid]
        free_gpus = [
            g
            for g in machine.gpu_ids
            if not machine.gpus[g].isolated and machine.gpus[g].occupant is None
        ]
        chosen = free_gpus[: job["gpus"]]
        assert len(chosen) == job["gpus"]
        for g in chosen:
            machine.gpus[g].occupant = job["id"]
        job["status"] = "running"
        job["machine"] = mid
        job["gpu_ids"] = chosen
        job["start_at"] = now
        job["release_at"] = now + job["duration"]

    # ------------------------------------------------------------------ #
    # 健康卡 / 可行性 / ETA 计算
    # ------------------------------------------------------------------ #
    @staticmethod
    def _healthy_total_locked(machine: Machine) -> int:
        return sum(1 for g in machine.gpu_ids if not machine.gpus[g].isolated)

    def _free_gpus_at_locked(
        self, machine: Machine, t: float, extra_busy: Optional[dict[str, int]]
    ) -> int:
        """时刻 t 机器上的空闲健康卡数；extra_busy 表示假设额外占住的卡数。"""
        free = 0
        for gid in machine.gpu_ids:
            gpu = machine.gpus[gid]
            if gpu.isolated:
                continue  # 隔离卡永远不参与分配/ETA
            occupant = gpu.occupant
            if occupant is None or self.jobs[occupant]["release_at"] <= t:
                free += 1
        if extra_busy:
            free -= extra_busy.get(machine.id, 0)
        return max(0, free)

    def _find_machine_locked(
        self, need: int, t: float, extra_busy: Optional[dict[str, int]]
    ) -> Optional[str]:
        for mid, machine in self.machines.items():
            # 同机健康卡总数都不够，就不可能在这台机器上开跑
            if self._healthy_total_locked(machine) < need:
                continue
            if self._free_gpus_at_locked(machine, t, extra_busy) >= need:
                return mid
        return None

    def _head_feasible_at_locked(
        self, t: float, extra_busy: Optional[dict[str, int]]
    ) -> bool:
        """有效队首作业在时刻 t 是否仍能在某台机器一次拿齐健康卡。"""
        head_id = self._effective_head_locked()
        if head_id is None:
            return True
        need = self.jobs[head_id]["gpus"]
        return self._find_machine_locked(need, t, extra_busy) is not None

    def _effective_head_locked(self) -> Optional[str]:
        """有效队首：按提交顺序第一个不处于“等待修复”的排队作业。"""
        for jid in self.queue:
            if self.jobs[jid]["status"] != "waiting_repair":
                return jid
        return None

    def _head_eta_locked(self, now: float) -> Optional[float]:
        """有效队首最早开跑时间：只用健康卡，取各台机器凑齐卡的最早时刻。"""
        head_id = self._effective_head_locked()
        if head_id is None:
            return None
        need = self.jobs[head_id]["gpus"]
        best: Optional[float] = None
        for machine in self.machines.values():
            healthy = [
                machine.gpus[g]
                for g in machine.gpu_ids
                if not machine.gpus[g].isolated
            ]
            if len(healthy) < need:
                continue
            releases = sorted(
                self.jobs[gpu.occupant]["release_at"]
                for gpu in healthy
                if gpu.occupant is not None
            )
            free_now = len(healthy) - len(releases)
            if free_now >= need:
                return now  # 有机器现在就能跑，全局最早就是 now
            wait_for = need - free_now  # 还需要等多少张健康卡还回来
            candidate = releases[wait_for - 1]
            best = candidate if best is None else min(best, candidate)
        return best

    # ------------------------------------------------------------------ #
    # 自动还卡 / 自检到期定时器
    # ------------------------------------------------------------------ #
    def _arm_timer_locked(self, now: float) -> None:
        events = [
            j["release_at"]
            for j in self.jobs.values()
            if j["status"] == "running" and j["release_at"] is not None
        ]
        for machine in self.machines.values():
            for gpu in machine.gpus.values():
                check = gpu.check
                if check is not None and check["status"] == "checking":
                    events.append(check["due_at"])
        if not events:
            self._cancel_timer_locked()
            return
        deadline = min(events)
        if self._timer is not None and self._timer_deadline == deadline:
            return
        self._cancel_timer_locked()
        delay = max(0.0, deadline - now)
        timer = threading.Timer(delay, self._timer_fired, args=(deadline,))
        timer.daemon = True
        self._timer = timer
        self._timer_deadline = deadline
        timer.start()

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
            self._timer_deadline = None

    def _timer_fired(self, deadline: float) -> None:
        with self.lock:
            # 过期定时器（已经被重新武装过）直接忽略
            if self._timer_deadline != deadline:
                return
            self._schedule(self._clock())

    # ------------------------------------------------------------------ #
    # 输入校验 / 视图快照
    # ------------------------------------------------------------------ #
    def _get_gpu_locked(self, machine_id: str, gpu_id: str) -> tuple[Machine, Gpu]:
        machine = self.machines.get(str(machine_id))
        if machine is None:
            raise SchedulerError(f"机器 {machine_id} 不存在")
        gid = str(gpu_id)
        gpu = machine.gpus.get(gid)
        if gpu is None:
            raise SchedulerError(f"机器 {machine_id} 上不存在 GPU {gpu_id}")
        return machine, gpu

    @staticmethod
    def _normalize_check_result(result) -> str:
        if isinstance(result, bool):
            return CHECK_PASS if result else CHECK_FAIL
        text = str(result).strip().lower() if result is not None else ""
        if text in {"pass", "passed", "ok", "success", "succeed", "true", "1", "通过", "正常"}:
            return CHECK_PASS
        if text in {"fail", "failed", "failure", "false", "0", "失败", "异常"}:
            return CHECK_FAIL
        raise SchedulerError("自检结果必须是“通过”或“失败”")

    @staticmethod
    def _validate_request(gpus, duration) -> tuple[int, int]:
        if isinstance(gpus, bool) or not isinstance(gpus, int):
            raise SchedulerError("卡数必须是整数")
        if not 1 <= gpus <= MAX_GPUS_PER_JOB:
            raise SchedulerError(f"每个作业申请卡数必须在 1~{MAX_GPUS_PER_JOB} 之间")
        if isinstance(duration, bool) or not isinstance(duration, int):
            raise SchedulerError("运行时长必须是整数秒")
        if not 1 <= duration <= MAX_DURATION:
            raise SchedulerError(f"运行时长必须在 1~{MAX_DURATION} 秒之间")
        return gpus, duration

    def snapshot(self) -> dict:
        """返回给网页/API 的可序列化全量视图。"""
        with self.lock:
            now = self._clock()
            # 让快照也推进到期的还卡/自检，读取时状态始终是最新的
            self._schedule(now)
            wall_now = time.time()

            def wall(t: Optional[float]) -> Optional[str]:
                if t is None:
                    return None
                return datetime.fromtimestamp(wall_now + (t - now)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )

            def remain(t: Optional[float]) -> Optional[int]:
                if t is None:
                    return None
                return max(0, math.ceil(t - now))

            machines_view = []
            isolated_total = 0
            checking_total = 0
            for mid, machine in self.machines.items():
                gpus_view = []
                healthy_count = 0
                checking_count = 0
                for gid in machine.gpu_ids:
                    gpu = machine.gpus[gid]
                    jid = gpu.occupant
                    job = self.jobs[jid] if jid else None
                    if not gpu.isolated:
                        healthy_count += 1

                    check = gpu.check
                    if check is None:
                        check_view = None
                    else:
                        if check["status"] == "checking":
                            checking_count += 1
                        check_view = {
                            "status": check["status"],
                            "preset": check["preset"],
                            "preset_text": "通过"
                            if check["preset"] == CHECK_PASS
                            else "失败",
                            "started_at": check["started_at"],
                            "started_wall": wall(check["started_at"]),
                            "due_at": check["due_at"],
                            "due_wall": wall(check["due_at"]),
                            "finished_wall": wall(check.get("finished_at")),
                            "remaining_sec": remain(check["due_at"])
                            if check["status"] == "checking"
                            else None,
                            "fault_seq": check["fault_seq"],
                        }

                    if gpu.isolated:
                        isolated_total += 1
                        gpu_status = "isolated"
                    elif check_view is not None and check_view["status"] == "checking":
                        gpu_status = "checking"
                    else:
                        gpu_status = "healthy"

                    gpus_view.append(
                        {
                            "gpu_id": gid,
                            "busy": jid is not None,
                            "job_id": jid,
                            "job_name": job["name"] if job else None,
                            "release_at": remain(job["release_at"]) if job else None,
                            "release_wall": wall(job["release_at"]) if job else None,
                            "healthy": not gpu.isolated,
                            "isolated": gpu.isolated,
                            "checking": check_view is not None
                            and check_view["status"] == "checking",
                            "status": gpu_status,
                            "isolated_since_wall": wall(gpu.fault_at)
                            if gpu.isolated
                            else None,
                            "self_check": check_view,
                            # 别名，便于调用方用更短的名字读取自检状态
                            "check": check_view,
                        }
                    )
                checking_total += checking_count
                machines_view.append(
                    {
                        "id": mid,
                        "name": machine.name,
                        "gpus": gpus_view,
                        "gpu_count": len(machine.gpu_ids),
                        "healthy_count": healthy_count,
                        "isolated_count": len(machine.gpu_ids) - healthy_count,
                        "checking_count": checking_count,
                    }
                )

            head_id = self._effective_head_locked()
            eta = self._head_eta_locked(now)
            queue_view = []
            for pos, jid in enumerate(self.queue, start=1):
                job = self.jobs[jid]
                is_head = jid == head_id
                skipped = job["status"] == "waiting_repair"
                queue_view.append(
                    {
                        "position": pos,
                        "job_id": jid,
                        "name": job["name"],
                        "gpus": job["gpus"],
                        "duration": job["duration"],
                        "status": job["status"],
                        "skipped": skipped,
                        "waiting_repair": skipped,
                        "is_head": is_head,
                        "eta_wall": wall(eta) if is_head else None,
                        "eta_in_sec": remain(eta) if is_head else None,
                    }
                )

            jobs_view = []
            for jid, job in sorted(
                self.jobs.items(), key=lambda kv: kv[1]["submitted_at"]
            ):
                failure = job.get("failure")
                jobs_view.append(
                    {
                        "id": job["id"],
                        "name": job["name"],
                        "gpus": job["gpus"],
                        "duration": job["duration"],
                        "status": job["status"],
                        "machine": job["machine"],
                        "gpu_ids": list(job["gpu_ids"]),
                        "start_wall": wall(job["start_at"]),
                        "release_wall": wall(job["release_at"]),
                        "remaining_sec": remain(job["release_at"])
                        if job["status"] == "running"
                        else None,
                        "extensions": len(job["extensions"]),
                        "failed_wall": wall(job.get("failed_at")),
                        "failure": {
                            "machine": failure["machine"],
                            "machine_name": failure["machine_name"],
                            "gpu_id": failure["gpu_id"],
                            "reason": failure["reason"],
                            "at_wall": wall(failure["at"]),
                        }
                        if failure
                        else None,
                    }
                )

            running = [j for j in jobs_view if j["status"] == "running"]
            return {
                "now_wall": datetime.fromtimestamp(wall_now).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "machines": machines_view,
                "queue": queue_view,
                "jobs": jobs_view,
                "head_job_id": head_id,
                "head_eta_wall": wall(eta),
                "head_eta_in_sec": remain(eta),
                "summary": {
                    "total": len(jobs_view),
                    "running": len(running),
                    "waiting": len(queue_view),
                    "waiting_repair": sum(
                        1 for q in queue_view if q["waiting_repair"]
                    ),
                    "done": sum(1 for j in jobs_view if j["status"] == "done"),
                    "failed": sum(1 for j in jobs_view if j["status"] == "failed"),
                    "isolated_gpus": isolated_total,
                    "checking_gpus": checking_total,
                },
            }
