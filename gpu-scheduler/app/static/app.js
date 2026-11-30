/* GPU 排程台前端：每 1 秒轮询一次，自动反映到时还卡、自检结果和重新调度。 */
(function () {
  const $ = (sel) => document.querySelector(sel);
  const flash = $("#flash");

  function showFlash(text, kind) {
    flash.textContent = text;
    flash.className = "flash " + kind;
    flash.hidden = false;
    setTimeout(() => { flash.hidden = true; }, 4000);
  }

  function esc(s) {
    return String(s ?? "").replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  async function api(url, body) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "请求失败");
    return data;
  }

  const CHECK_TEXT = { checking: "自检中", passed: "自检通过", failed: "自检失败" };
  const STATUS_TEXT = {
    running: "运行中", waiting: "排队中", waiting_repair: "等待修复",
    done: "已完成", failed: "已失败",
  };

  function gpuLabel(m, g) {
    return `${m.name} GPU ${g.gpu_id}`;
  }

  function renderGpu(m, g) {
    let cls = "free";
    let tag = '<span class="tag free">空闲</span>';
    let body;
    if (g.isolated) {
      cls = "isolated";
      tag = '<span class="tag isolated">隔离</span>';
      body = `<div class="meta warn">故障隔离，停止分配</div>
              <div class="meta">隔离发起：${esc(g.isolated_since_wall) || "—"}</div>`;
    } else if (g.busy) {
      cls = "busy";
      tag = '<span class="tag busy">占用</span>';
      body = `<div>${esc(g.job_name)} <span class="mono">(${esc(g.job_id)})</span></div>
              <div class="meta">还卡：${esc(g.release_wall)}（${g.release_at}s 后）</div>`;
    } else {
      body = `<div class="meta">可分配</div>`;
    }

    const c = g.self_check;
    let checkHtml = "";
    if (c) {
      const cls2 = c.status === "checking" ? "checking" : c.status;
      checkHtml = `<div class="check-line">
        <span class="check-tag ${cls2}">${CHECK_TEXT[c.status] || c.status}</span>
        <span class="mono">预设${esc(c.preset_text)}</span>
        ${c.status === "checking" ? `<span class="meta">约 ${c.remaining_sec}s 后出结果（${esc(c.due_wall)}）</span>`
                                   : `<span class="meta">${esc(c.finished_wall)}</span>`}
      </div>`;
    }

    const actions = g.isolated
      ? `<div class="gpu-actions">${
          c && c.status === "checking"
            ? '<span class="meta">自检进行中，请稍候…</span>'
            : `<button class="mini check" data-machine="${esc(m.id)}" data-gpu="${esc(g.gpu_id)}">模拟自检</button>`
        }</div>`
      : "";

    return `<div class="gpu ${cls}">
      <div class="gpu-name">GPU ${esc(g.gpu_id)} ${tag}</div>
      ${body}
      ${checkHtml}
      ${actions}
      ${g.isolated
        ? `<div class="gpu-actions"><button class="mini danger-line fault" data-machine="${esc(m.id)}" data-gpu="${esc(g.gpu_id)}">再次报故障</button></div>`
        : `<div class="gpu-actions"><button class="mini danger-line fault" data-machine="${esc(m.id)}" data-gpu="${esc(g.gpu_id)}">报故障</button></div>`}
    </div>`;
  }

  function renderMachines(state) {
    $("#machines").innerHTML = state.machines.map((m) => `
      <div class="machine">
        <div class="machine-title">${esc(m.name)} <span class="mono">(${esc(m.id)})</span>
          <span class="health-badge ${m.healthy_count === m.gpu_count ? "ok" : "warn"}">
            健康 ${m.healthy_count}/${m.gpu_count}
          </span>
        </div>
        <div class="gpu-row">${m.gpus.map((g) => renderGpu(m, g)).join("")}</div>
      </div>`).join("");
  }

  function renderQueue(state) {
    const etaBox = $("#head-eta");
    const head = state.queue.find((q) => q.is_head);
    if (state.queue.length === 0) {
      etaBox.className = "eta empty";
      etaBox.textContent = "当前没有排队作业";
    } else if (!head) {
      etaBox.className = "eta repair";
      etaBox.innerHTML = `队列中的作业所需卡数超过每台机器的健康卡总数，均<b>等待修复</b>，暂不参与队首 ETA。`;
    } else {
      etaBox.className = "eta";
      etaBox.innerHTML = `队首 <b>${esc(head.name)}</b>（${esc(head.job_id)}，需 ${head.gpus} 卡）
        最早开跑时间：<b>${esc(state.head_eta_wall)}</b>（约 ${state.head_eta_in_sec}s 后，只用健康卡推算）`;
    }

    if (state.queue.length === 0) {
      $("#queue-body").innerHTML =
        '<tr><td colspan="5" style="color:#94a3b8">队列为空</td></tr>';
      return;
    }
    $("#queue-body").innerHTML = state.queue.map((q) => `
      <tr class="${q.is_head ? "head" : ""} ${q.waiting_repair ? "repair" : ""}">
        <td>${q.position}${q.is_head ? " 👑" : ""}${q.waiting_repair ? " ⏸" : ""}</td>
        <td>${esc(q.name)} <span class="mono">(${esc(q.job_id)})</span></td>
        <td>${q.gpus}</td>
        <td>${q.duration}s</td>
        <td>${q.is_head ? `${esc(q.eta_wall)}（${q.eta_in_sec}s 后）`
              : (q.waiting_repair ? '<span class="status waiting_repair">等待修复</span>' : "—")}</td>
      </tr>`).join("");
  }

  function renderJobs(state) {
    const s = state.summary;
    $("#summary").textContent =
      `共 ${s.total} 个 · 运行 ${s.running} · 等待 ${s.waiting}` +
      (s.waiting_repair ? `（等待修复 ${s.waiting_repair}）` : "") +
      ` · 完成 ${s.done} · 失败 ${s.failed} · 隔离卡 ${s.isolated_gpus}`;
    $("#jobs-body").innerHTML = state.jobs.map((j) => `
      <tr class="${j.status === "failed" ? "failed-row" : ""}">
        <td>${esc(j.name)} <span class="mono">(${esc(j.id)})</span></td>
        <td><span class="status ${j.status}">${STATUS_TEXT[j.status] || j.status}</span></td>
        <td>${j.gpus}</td>
        <td>${j.machine ? `${esc(j.machine)} / [${j.gpu_ids.map(esc).join(", ")}]` : "—"}</td>
        <td>${esc(j.start_wall) || "—"}</td>
        <td>${esc(j.release_wall) || "—"}</td>
        <td>${j.remaining_sec != null ? `${j.remaining_sec}s` : "—"}</td>
        <td>${j.status === "running"
          ? `<button class="extend" data-id="${esc(j.id)}">续时</button>
             ${j.extensions ? `<span class="mono">×${j.extensions}</span>` : ""}`
          : (j.extensions ? `已续 ×${j.extensions}` : "—")}</td>
        <td class="note">${j.failure
          ? `<span class="fail-note">${esc(j.failure.reason)}</span>`
          : (j.extensions ? "" : "—")}</td>
      </tr>`).join("");
  }

  function render(state) {
    $("#now-wall").textContent = state.now_wall;
    renderMachines(state);
    renderQueue(state);
    renderJobs(state);
  }

  async function refresh() {
    try {
      const data = await fetch("/api/state").then((r) => r.json());
      if (data.ok) render(data.state);
    } catch (e) { /* 网络抖动时等下一轮 */ }
  }

  $("#submit-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const fd = new FormData(ev.target);
    try {
      await api("/api/jobs", {
        name: fd.get("name"),
        gpus: Number(fd.get("gpus")),
        duration: Number(fd.get("duration")),
      });
      ev.target.reset();
      ev.target.querySelector('select').value = "2";
      showFlash("作业已提交并完成一轮调度", "ok");
    } catch (e) {
      showFlash(e.message, "error");
    }
    refresh();
  });

  $("#jobs-body").addEventListener("click", async (ev) => {
    const btn = ev.target.closest("button.extend");
    if (!btn) return;
    const input = prompt("续时多少秒？（会推迟队首开跑时间的申请将被拒绝）", "10");
    if (input === null) return;
    try {
      const extra = Number(input);
      const data = await api(`/api/jobs/${encodeURIComponent(btn.dataset.id)}/extend`, { extra });
      render(data.job.state);
      showFlash("续时获准，还卡时刻已更新", "ok");
    } catch (e) {
      showFlash(e.message, "error");
      refresh();
    }
  });

  $("#machines").addEventListener("click", async (ev) => {
    const faultBtn = ev.target.closest("button.fault");
    if (faultBtn) {
      const m = faultBtn.dataset.machine;
      const g = faultBtn.dataset.gpu;
      if (!confirm(`确认将 ${m} 的 GPU ${g} 报故障？该卡立即隔离并停止分配；正在使用它的作业会整项失败。`)) return;
      try {
        const data = await api(
          `/api/machines/${encodeURIComponent(m)}/gpus/${encodeURIComponent(g)}/fault`, {});
        render(data.state);
        showFlash(data.failed_job
          ? `GPU ${g} 已隔离；作业 ${data.failed_job.id} 整项失败，其健康卡已归还`
          : `GPU ${g} 已隔离并停止分配`, "ok");
      } catch (e) {
        showFlash(e.message, "error");
      }
      return;
    }

    const checkBtn = ev.target.closest("button.check");
    if (!checkBtn) return;
    const m = checkBtn.dataset.machine;
    const g = checkBtn.dataset.gpu;
    const preset = prompt(
      `为 ${m} GPU ${g} 发起模拟自检，几秒后自动出结果。\n请输入预设结果：pass（通过）或 fail（失败）`, "pass");
    if (preset === null) return;
    try {
      const data = await api(
        `/api/machines/${encodeURIComponent(m)}/gpus/${encodeURIComponent(g)}/self-check`,
        { result: preset });
      render(data.state);
      showFlash(`GPU ${g} 开始自检，预设${data.check.preset_text}，约 ${Math.ceil(data.check.seconds)} 秒后出结果`, "ok");
    } catch (e) {
      showFlash(e.message, "error");
    }
  });

  $("#reset-btn").addEventListener("click", async () => {
    if (!confirm("确定清空全部作业并归还所有卡？隔离与自检状态也会清除。")) return;
    try {
      const data = await api("/api/reset", {});
      render(data.state);
      showFlash("已重置", "ok");
    } catch (e) {
      showFlash(e.message, "error");
    }
  });

  refresh();
  setInterval(refresh, 1000);
})();
