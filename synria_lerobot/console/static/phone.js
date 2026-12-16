/** Phone teleop panel: how to connect the phone, whether poses arrive, and the safety counters.
 *
 * Shown only when the console was launched with --phone. Polls /api/phone; the one action,
 * Recalibrate, takes no parameters. The page shows the phone link (Android) or the app to
 * open (iPhone), the pose age, whether the enable button is held, the end-effector target
 * and how often the workspace clamp, the speed limits and the IK hold acted. It also puts
 * the phone wording into the single simulation confirmation.
 */
(function () {
  let last = null, timer = null;

  /** Plain words for the stream and mapper state. */
  function lines(phone) {
    const stream = phone.stream || {};
    const mapper = phone.mapper || {};
    const counters = mapper.counters || {};
    const age = typeof phone.pose_age_s === "number" ? `${phone.pose_age_s.toFixed(2)} s old` : "no pose yet";
    const out = [
      `Phone: ${phone.phone_os}${phone.phone_model ? ` (${phone.phone_model})` : ""}, ${stream.connected ? "connected" : "not connected"}${stream.state ? `: ${stream.state}` : ""}`,
      `Latest pose: ${age}. ${mapper.calibrated ? "Calibrated" : "Not calibrated: hold the phone screen up, top edge toward the robot's front, and press the enable button"}.`,
      `Enable button: ${mapper.enabled ? "held, the sim arm follows the phone" : "released, the sim arm holds"}. Gripper target ${typeof mapper.gripper_m === "number" ? (mapper.gripper_m * 1000).toFixed(1) + " mm" : "unknown"}.`,
      `Safety rules acted: workspace clamp ${counters.workspace_clamps || 0}, speed limit ${counters.speed_limited || 0}, joint step cap ${counters.joint_capped || 0}, unreachable target held ${counters.ik_holds || 0}, stale pose released ${counters.stale_releases || 0}.`,
    ];
    if (stream.hint) out.push(stream.hint);
    if (phone.error) out.push(`Problem: ${phone.error}`);
    return out;
  }

  /** Draw the panel and the confirmation wording; pure DOM, no requests. */
  function render(phone) {
    last = phone;
    const panel = document.getElementById("phone-panel");
    const statement = document.getElementById("arm-check-text");
    if (statement && typeof state !== "undefined" && state && state.arm_check_statement) statement.textContent = state.arm_check_statement;
    if (!panel) return;
    panel.hidden = !phone || phone.available === false;
    if (panel.hidden) return;
    const badge = document.getElementById("phone-status");
    const live = phone.stream && phone.stream.connected && typeof phone.pose_age_s === "number" && phone.pose_age_s < 0.5;
    badge.textContent = live ? (phone.mapper && phone.mapper.enabled ? "Driving" : "Connected") : "Waiting for the phone";
    badge.className = `badge ${live ? "" : "demo"}`;
    const link = document.getElementById("phone-link");
    const url = phone.stream && phone.stream.url;
    link.hidden = !url; link.textContent = url || ""; if (url) link.href = url;
    const list = document.getElementById("phone-lines"); list.replaceChildren();
    for (const line of lines(phone)) { const li = document.createElement("li"); li.textContent = line; list.append(li); }
  }

  /** Fetch and draw while the console has a phone. */
  async function poll() {
    if (typeof state === "undefined" || !state || !state.phone) { render(null); return; }
    try { render(await api("phone")); } catch (reason) { /* the next poll retries */ }
  }

  window.SynriaPhone = {render, lines, last: () => last};
  if (typeof window !== "undefined" && typeof document !== "undefined") {
    window.addEventListener("console-ready", () => {
      const button = document.getElementById("phone-recalibrate");
      if (button) button.onclick = () => safe(async () => render(await api("phone/recalibrate", {})));
      timer = setInterval(() => safe(poll), 1000); safe(poll);
    });
  }
})();
