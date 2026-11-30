"""Flask GPU 排程台：页面 + JSON API。"""

from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from .scheduler import (
    Scheduler,
    SchedulerError,
    _split_gpu_ref,
)


def create_app(scheduler: Scheduler | None = None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False
    sched = scheduler or Scheduler()

    def error(message: str, status: int = 400):
        return jsonify({"ok": False, "error": message}), status

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/state")
    def get_state():
        return jsonify({"ok": True, "state": sched.snapshot()})

    @app.post("/api/jobs")
    def submit_job():
        data = request.get_json(silent=True) or request.form
        try:
            name = str(data.get("name", "")).strip()
            gpus = _to_int(data.get("gpus"), "卡数")
            duration = _to_int(data.get("duration"), "运行时长")
            job = sched.submit(name, gpus, duration)
        except SchedulerError as exc:
            return error(str(exc))
        return jsonify({"ok": True, "job": _public_job(job, sched)})

    @app.post("/api/jobs/<job_id>/extend")
    def extend_job(job_id: str):
        data = request.get_json(silent=True) or request.form
        try:
            extra = _to_int(data.get("extra"), "续时时长")
            job = sched.extend(job_id, extra)
        except SchedulerError as exc:
            return error(str(exc))
        return jsonify({"ok": True, "job": _public_job(job, sched)})

    # ------------------------------------------------------------------ #
    # 逐卡报故障
    # ------------------------------------------------------------------ #
    def fault_response(machine_ref, gpu_ref):
        try:
            result = sched.report_fault(machine_ref, gpu_ref)
        except SchedulerError as exc:
            return error(str(exc))
        failed = result["failed_job"]
        return jsonify(
            {
                "ok": True,
                "fault": {
                    "machine_id": result["machine_id"],
                    "gpu_id": result["gpu_id"],
                    "isolated": result["isolated"],
                    "failed_job_id": result["failed_job_id"],
                },
                "gpu": {
                    "machine_id": result["machine_id"],
                    "gpu_id": result["gpu_id"],
                },
                "failed_job": _public_job(failed, sched) if failed else None,
                "state": sched.snapshot(),
            }
        )

    @app.post("/api/machines/<machine_id>/gpus/<gpu_id>/fault")
    def fault_by_machine(machine_id: str, gpu_id: str):
        return fault_response(machine_id, gpu_id)

    @app.post("/api/gpus/<machine_id>/<gpu_id>/fault")
    def fault_by_gpu_pair(machine_id: str, gpu_id: str):
        return fault_response(machine_id, gpu_id)

    @app.post("/api/fault")
    @app.post("/api/faults")
    def fault_from_body():
        data = request.get_json(silent=True) or request.form
        try:
            machine_ref, gpu_ref = _gpu_refs_from(data)
        except SchedulerError as exc:
            return error(str(exc))
        return fault_response(machine_ref, gpu_ref)

    # ------------------------------------------------------------------ #
    # 隔离卡模拟自检
    # ------------------------------------------------------------------ #
    def check_response(machine_ref, gpu_ref, result):
        try:
            outcome = sched.start_self_check(machine_ref, gpu_ref, result)
        except SchedulerError as exc:
            return error(str(exc))
        return jsonify(
            {
                "ok": True,
                "check": outcome,
                "gpu": {
                    "machine_id": outcome["machine_id"],
                    "gpu_id": outcome["gpu_id"],
                },
                "state": sched.snapshot(),
            }
        )

    def check_from_body(machine_ref, gpu_ref):
        data = request.get_json(silent=True) or request.form
        try:
            result = _result_from(data)
        except SchedulerError as exc:
            return error(str(exc))
        return check_response(machine_ref, gpu_ref, result)

    @app.post("/api/machines/<machine_id>/gpus/<gpu_id>/self-check")
    @app.post("/api/machines/<machine_id>/gpus/<gpu_id>/check")
    def check_by_machine(machine_id: str, gpu_id: str):
        return check_from_body(machine_id, gpu_id)

    @app.post("/api/gpus/<machine_id>/<gpu_id>/self-check")
    @app.post("/api/gpus/<machine_id>/<gpu_id>/check")
    def check_by_gpu_pair(machine_id: str, gpu_id: str):
        return check_from_body(machine_id, gpu_id)

    @app.post("/api/self-check")
    @app.post("/api/self-checks")
    @app.post("/api/checks")
    def check_from_body_route():
        data = request.get_json(silent=True) or request.form
        try:
            machine_ref, gpu_ref = _gpu_refs_from(data)
        except SchedulerError as exc:
            return error(str(exc))
        return check_from_body(machine_ref, gpu_ref)

    @app.post("/api/reset")
    def reset_all():
        sched.reset()
        return jsonify({"ok": True, "state": sched.snapshot()})

    @app.errorhandler(404)
    def not_found(_):
        return error("接口不存在", 404)

    return app


def _to_int(value, field: str) -> int:
    if isinstance(value, bool):
        raise SchedulerError(f"{field}必须是整数")
    if isinstance(value, int):
        return value
    if value is None or str(value).strip() == "":
        raise SchedulerError(f"缺少参数：{field}")
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        raise SchedulerError(f"{field}必须是整数") from None


def _gpu_refs_from(data) -> tuple[str, str]:
    """兼容多种写法：machine_id+gpu_id、machine+gpu，或合并的 gpu 引用。"""
    machine = data.get("machine_id") or data.get("machine") or data.get("mid")
    gpu = data.get("gpu_id") or data.get("gid")
    combined = data.get("gpu_ref") or data.get("ref")
    single = data.get("gpu")  # 可能是卡号，也可能是 "m1:0" 这类合并引用

    if machine is None:
        if single is not None:
            machine, gpu = _split_gpu_ref(single, gpu)
        elif combined is not None:
            machine, gpu = _split_gpu_ref(combined, gpu)
    elif gpu is None and single is not None:
        text = str(single)
        if any(sep in text for sep in (":", "/", "-")):
            machine, gpu = _split_gpu_ref(text)
        else:
            gpu = single

    if machine is None or gpu is None:
        raise SchedulerError("缺少参数：machine_id / gpu_id")
    return str(machine), str(gpu)


def _result_from(data):
    for key in ("result", "preset", "outcome", "expected", "expect", "check_result"):
        if key in data and data.get(key) not in (None, ""):
            return data.get(key)
    if "pass" in data:
        return data.get("pass")
    raise SchedulerError("缺少参数：自检预设结果（pass 或 fail）")


def _public_job(job: dict, sched: Scheduler) -> dict:
    """提交/续时/故障后直接返回作业，并顺带给出最新快照方便前端刷新。"""
    failure = job.get("failure")
    return {
        "id": job["id"],
        "name": job["name"],
        "gpus": job["gpus"],
        "duration": job["duration"],
        "status": job["status"],
        "machine": job["machine"],
        "gpu_ids": list(job["gpu_ids"]),
        "release_at": job["release_at"],
        "extensions": len(job["extensions"]),
        "failure": {
            "machine": failure["machine"],
            "machine_name": failure["machine_name"],
            "gpu_id": failure["gpu_id"],
            "reason": failure["reason"],
        }
        if failure
        else None,
        "state": sched.snapshot(),
    }


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    app = create_app()
    app.run(host="0.0.0.0", port=port, use_reloader=False)


if __name__ == "__main__":
    main()
