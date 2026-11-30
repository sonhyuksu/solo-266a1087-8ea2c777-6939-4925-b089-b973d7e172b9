"""Flask API 层测试。"""

import time

import pytest

from app import create_app
from app.scheduler import Scheduler


@pytest.fixture()
def client():
    app = create_app(Scheduler())
    app.testing = True
    return app.test_client()


def test_index_renders(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "GPU 排程台".encode() in resp.data


def test_state_snapshot_shape(client):
    resp = client.get("/api/state")
    assert resp.status_code == 200
    state = resp.get_json()["state"]
    assert {m["id"] for m in state["machines"]} == {"m1", "m2"}
    assert all(len(m["gpus"]) == 2 for m in state["machines"])
    assert state["summary"]["total"] == 0


def test_submit_and_extend_flow(client):
    r1 = client.post("/api/jobs", json={"name": "训练A", "gpus": 2, "duration": 30})
    assert r1.status_code == 200
    job = r1.get_json()["job"]
    assert job["id"] == "J001" and job["status"] == "running"
    assert job["machine"] == "m1"

    r2 = client.post("/api/jobs", json={"gpus": 2, "duration": 10})
    assert r2.get_json()["job"]["machine"] == "m2"

    r3 = client.post("/api/jobs", json={"gpus": 1, "duration": 5})
    body = r3.get_json()
    assert body["job"]["status"] == "waiting"
    state = body["job"]["state"]
    assert state["queue"][0]["job_id"] == "J003"
    assert state["head_eta_in_sec"] == 10

    # 续时会推迟队首 ETA -> 400，且还卡时刻不变
    bad = client.post("/api/jobs/J002/extend", json={"extra": 60})
    assert bad.status_code == 400
    assert "队首" in bad.get_json()["error"]

    ok = client.post("/api/jobs/J001/extend", json={"extra": 60})
    assert ok.status_code == 200
    assert ok.get_json()["job"]["extensions"] == 1


def test_validation_errors(client):
    assert client.post("/api/jobs", json={"gpus": 3, "duration": 10}).status_code == 400
    assert client.post("/api/jobs", json={"gpus": 1, "duration": 0}).status_code == 400
    assert client.post("/api/jobs", json={"gpus": "x", "duration": 10}).status_code == 400
    assert client.post("/api/jobs/J999/extend", json={"extra": 5}).status_code == 400


def test_reset(client):
    client.post("/api/jobs", json={"gpus": 2, "duration": 30})
    resp = client.post("/api/reset", json={})
    assert resp.status_code == 200
    state = resp.get_json()["state"]
    assert state["summary"]["total"] == 0
    assert all(not g["busy"] for m in state["machines"] for g in m["gpus"])


def test_auto_release_end_to_end(client):
    client.post("/api/jobs", json={"gpus": 2, "duration": 1})   # m1
    client.post("/api/jobs", json={"gpus": 2, "duration": 10})  # m2
    head = client.post("/api/jobs", json={"gpus": 2, "duration": 10}).get_json()["job"]
    assert head["status"] == "waiting"
    time.sleep(1.3)
    state = client.get("/api/state").get_json()["state"]
    assert state["summary"]["running"] == 2
    running = next(j for j in state["jobs"] if j["id"] == head["id"])
    assert running["status"] == "running"
    assert running["machine"] == "m1"


# ---------------------------------------------------------------------- #
# 逐卡报故障 / 模拟自检
# ---------------------------------------------------------------------- #
def test_state_exposes_gpu_health_fields(client):
    state = client.get("/api/state").get_json()["state"]
    for m in state["machines"]:
        assert m["healthy_count"] == 2 and m["isolated_count"] == 0
        for g in m["gpus"]:
            assert g["isolated"] is False and g["healthy"] is True
            assert g["self_check"] is None
    assert state["summary"]["isolated_gpus"] == 0
    assert state["summary"]["checking_gpus"] == 0


def test_fault_endpoint_isolates_and_fails_job(client):
    job = client.post("/api/jobs", json={"name": "训练A", "gpus": 2, "duration": 30})
    job = job.get_json()["job"]
    assert job["machine"] == "m1"

    resp = client.post("/api/machines/m1/gpus/1/fault", json={})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["ok"] is True
    assert body["fault"]["machine_id"] == "m1" and body["fault"]["gpu_id"] == "1"
    assert body["fault"]["isolated"] is True
    assert body["failed_job"]["id"] == job["id"]
    assert body["failed_job"]["status"] in ("failed", "done")

    state = body["state"]
    m1 = next(m for m in state["machines"] if m["id"] == "m1")
    gpu1 = next(g for g in m1["gpus"] if g["gpu_id"] == "1")
    assert gpu1["isolated"] is True and gpu1["healthy"] is False
    assert m1["healthy_count"] == 1
    assert state["summary"]["isolated_gpus"] == 1
    failed = next(j for j in state["jobs"] if j["id"] == job["id"])
    assert failed["status"] in ("failed", "done")
    assert failed["failure"] is not None or failed["status"] == "done"


def test_fault_endpoint_accepts_body_refs(client):
    # 用请求体指定机器/卡号，路径引用的别名也要能用
    r1 = client.post("/api/fault", json={"machine_id": "m2", "gpu_id": "0"})
    assert r1.status_code == 200
    r2 = client.post("/api/gpus/m1/1/fault", json={})
    assert r2.status_code == 200
    state = client.get("/api/state").get_json()["state"]
    assert state["summary"]["isolated_gpus"] == 2


def test_fault_validation_errors(client):
    assert client.post("/api/machines/m9/gpus/0/fault").status_code == 400
    assert client.post("/api/machines/m1/gpus/7/fault").status_code == 400


def test_self_check_endpoint_pass_restores_gpu(client):
    client.post("/api/machines/m1/gpus/0/fault", json={})
    resp = client.post(
        "/api/machines/m1/gpus/0/self-check", json={"result": "pass"}
    )
    assert resp.status_code == 200
    check = resp.get_json()["check"]
    assert check["status"] == "checking"
    assert check["preset"] == "pass" and check["preset_text"] == "通过"
    assert check["seconds"] > 0

    state = resp.get_json()["state"]
    g = next(g for m in state["machines"] for g in m["gpus"] if g["gpu_id"] == "0")
    assert g["self_check"]["status"] == "checking"

    time.sleep(check["seconds"] + 0.3)
    state = client.get("/api/state").get_json()["state"]
    g = next(g for m in state["machines"] if m["id"] == "m1"
             for g in m["gpus"] if g["gpu_id"] == "0")
    assert g["self_check"]["status"] == "passed"
    assert g["isolated"] is False
    assert state["summary"]["isolated_gpus"] == 0


def test_self_check_endpoint_fail_keeps_isolation(client):
    client.post("/api/machines/m2/gpus/1/fault", json={})
    resp = client.post("/api/machines/m2/gpus/1/self-check", json={"result": "fail"})
    assert resp.status_code == 200
    time.sleep(resp.get_json()["check"]["seconds"] + 0.3)
    state = client.get("/api/state").get_json()["state"]
    g = next(g for m in state["machines"] if m["id"] == "m2"
             for g in m["gpus"] if g["gpu_id"] == "1")
    assert g["self_check"]["status"] == "failed"
    assert g["isolated"] is True


def test_self_check_endpoint_validation(client):
    # 健康卡不能自检
    assert client.post("/api/machines/m1/gpus/0/self-check", json={"result": "pass"}).status_code == 400
    client.post("/api/machines/m1/gpus/0/fault", json={})
    # 缺少预设结果
    assert client.post("/api/machines/m1/gpus/0/self-check", json={}).status_code == 400
    # 非法预设
    assert client.post("/api/machines/m1/gpus/0/self-check", json={"result": "x"}).status_code == 400
    # 重复发起
    assert client.post("/api/machines/m1/gpus/0/self-check", json={"result": "pass"}).status_code == 200
    assert client.post("/api/machines/m1/gpus/0/self-check", json={"result": "pass"}).status_code == 400


def test_self_check_endpoint_accepts_chinese_preset(client):
    client.post("/api/machines/m1/gpus/1/fault", json={})
    resp = client.post(
        "/api/machines/m1/gpus/1/self-check", json={"result": "通过"}
    )
    assert resp.status_code == 200
    assert resp.get_json()["check"]["preset"] == "pass"


def test_waiting_repair_exposed_in_state(client):
    client.post("/api/machines/m1/gpus/1/fault", json={})
    client.post("/api/machines/m2/gpus/1/fault", json={})
    job = client.post("/api/jobs", json={"gpus": 2, "duration": 5}).get_json()["job"]
    assert job["status"] == "waiting_repair"
    state = job["state"]
    assert state["queue"][0]["job_id"] == job["id"]
    assert state["queue"][0]["waiting_repair"] is True
    assert state["summary"]["waiting_repair"] == 1
    assert state["head_eta_in_sec"] is None


def test_reset_clears_gpu_isolation(client):
    client.post("/api/machines/m1/gpus/0/fault", json={})
    client.post("/api/machines/m1/gpus/0/self-check", json={"result": "pass"})
    state = client.post("/api/reset", json={}).get_json()["state"]
    assert state["summary"]["isolated_gpus"] == 0
    assert all(
        not g["isolated"] and g["self_check"] is None
        for m in state["machines"]
        for g in m["gpus"]
    )
    job = client.post("/api/jobs", json={"gpus": 2, "duration": 5}).get_json()["job"]
    assert job["machine"] == "m1"
