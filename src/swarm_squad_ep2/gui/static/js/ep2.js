/**
 * Swarm Squad Ep2 client: Surviving The Jam / The Digital Dialogue / The Debrief.
 *
 * Layered on Ep1's dashboard engine (app.js / chat.js / scene3d.js), which binds controls by
 * element id. This file owns what Ep1 has no notion of: tabs, theme, speed, reasoning mode,
 * the channels and rooms, and the debrief charts.
 *
 * Channels are participant-first. A channel is one participant's set of rooms:
 *   Swarm      #operator (the only writable room), #reasoning-plane, #gate-audit, #supervisor
 *   Vehicle N  #telemetry, #neighbours (link state with each other vehicle), #my-llm
 *   LLM N      #proposals, #peers (what N actually heard, and from whom), #gate
 *
 * One event stream feeds every room (WebSocket, polling fallback); each server event lands in
 * one room of one or more channels through `ingest()`.
 */

const TITLES = {
  simulation: "Surviving The Jam",
  dialogue: "The Digital Dialogue",
  analysis: "The Debrief",
};

// Twelve hues that sit on the warm canvas; index = vehicle number. Shared with the 3D scene
// (window.vehicleColor) and the debrief charts so a vehicle is one colour everywhere.
const PALETTE = [
  "#D9A441",
  "#5FA97A",
  "#6FA0C9",
  "#C9645A",
  "#B08BC9",
  "#7FB8B0",
  "#D98B5F",
  "#9CB85F",
  "#C97FA0",
  "#7F8FD9",
  "#C9B25F",
  "#8FA9A0",
];

const PT_THRESHOLD = 0.94; // Ep1's PT: links above it count as reliable for the formation term

const Ep2 = {
  mode: "central",
  planeActive: false,
  status: null,
  agentIds: [],
  activeTab: "simulation",
  activeParticipant: "swarm",
  activeRoom: "operator",
  pendingRoom: null,
  transport: "polling",
  ws: null,
  wsRetry: null,
  cursor: 0,
  messages: new Map(), // roomId -> [msg]
  seen: new Set(),
  unread: new Map(), // participantId -> count of unseen messages
  alerts: new Map(), // participantId -> count of unseen alerts (jammed, brake, silent, byzantine)
  links: new Map(), // "a|b" -> last link event
  heard: new Map(), // "receiver|sender" -> last peer_rx event
  telemetry: new Map(), // agentId -> last telemetry event
  lastDecision: new Map(), // agentId -> last decision event
  byzSeen: new Set(), // senders already announced as Byzantine
  pollTimer: null,
  speedPresets: [],
  MAX_PER_ROOM: 200,

  // ---------------------------------------------------------------------------
  init() {
    this.initTabs();
    this.initTheme();
    this.initAccordions();
    this.bindModeControls();
    this.installStartHook();
    this.installSceneColors();
    this.quietOperatorRoom();
    this.renderParticipants();
    this.selectParticipant("swarm");
    this.selectRoom("operator");
    this.refreshStatus().then(() => this.syncAgentIds());
    this.loadSpeed();
    this.connectSocket();
    this.debrief.init(this);
    this.pollTimer = setInterval(() => this.tick(), 1500);
    console.log("[Ep2] ready");
  },

  // ---- tabs -----------------------------------------------------------------
  initTabs() {
    document.querySelectorAll("#tab-bar .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => this.selectTab(btn.dataset.tab));
    });
    const saved = localStorage.getItem("ep2-tab");
    if (saved && document.getElementById(`tab-${saved}`)) this.selectTab(saved);
    else this.selectTab("simulation");
  },

  selectTab(name) {
    this.activeTab = name;
    document
      .querySelectorAll(".tab-panel")
      .forEach((p) => p.classList.remove("active"));
    document
      .querySelectorAll("#tab-bar .tab-btn")
      .forEach((b) => b.classList.remove("active"));
    const panel = document.getElementById(`tab-${name}`);
    const button = document.querySelector(
      `#tab-bar .tab-btn[data-tab="${name}"]`,
    );
    if (panel) panel.classList.add("active");
    if (button) button.classList.add("active");
    localStorage.setItem("ep2-tab", name);
    const title = TITLES[name] || TITLES.simulation;
    document.title = `Swarm Squad Ep2 - ${title}`;
    const sub = document.getElementById("tab-subtitle");
    if (sub) sub.textContent = `Episode II · ${title}`;
    // Three.js sized itself while hidden; ask it to remeasure now that the pane is visible.
    if (name === "simulation")
      requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
    if (name === "analysis")
      requestAnimationFrame(() => this.debrief.ensureCharts());
    if (name === "dialogue") this.clearUnread(this.activeParticipant);
  },

  // ---- theme ----------------------------------------------------------------
  initTheme() {
    const saved = localStorage.getItem("ep2-theme") || "dark";
    this.applyTheme(saved);
    const toggle = document.getElementById("theme-toggle");
    if (toggle) {
      toggle.addEventListener("click", () => {
        const next = document.documentElement.classList.contains("dark")
          ? "light"
          : "dark";
        this.applyTheme(next);
        localStorage.setItem("ep2-theme", next);
      });
    }
  },

  applyTheme(theme) {
    document.documentElement.classList.toggle("dark", theme === "dark");
    const label = document.getElementById("theme-label");
    const icon = document.getElementById("theme-icon");
    if (label) label.textContent = theme === "dark" ? "Light" : "Dark";
    if (icon) icon.className = `ph ${theme === "dark" ? "ph-sun" : "ph-moon"}`;
    if (this.debrief) this.debrief.retheme();
  },

  // ---- rail accordions: remember what the operator keeps open -----------------
  initAccordions() {
    let saved = {};
    try {
      saved = JSON.parse(localStorage.getItem("ep2-acc") || "{}");
    } catch (err) {
      saved = {};
    }
    document.querySelectorAll("details.acc[data-acc]").forEach((d) => {
      const key = d.dataset.acc;
      if (key in saved) d.open = !!saved[key];
      d.addEventListener("toggle", () => {
        saved[key] = d.open;
        localStorage.setItem("ep2-acc", JSON.stringify(saved));
      });
    });
  },

  // ---- speed ----------------------------------------------------------------
  async loadSpeed() {
    try {
      const data = await (await fetch("/simulation/speed")).json();
      this.speedPresets = data.presets || [];
      this.renderSpeed(data);
    } catch (err) {
      /* the control renders once the API answers */
    }
  },

  renderSpeed(data) {
    const host = document.getElementById("speed-presets");
    const label = document.getElementById("speed-label");
    if (label) label.textContent = data.label || `${data.speed}x`;
    if (!host) return;
    host.innerHTML = (data.presets || [])
      .map(
        (p) =>
          `<button data-speed="${p.value}" class="${p.value === data.speed ? "active" : ""}">${p.label}</button>`,
      )
      .join("");
    host.querySelectorAll("button[data-speed]").forEach((b) => {
      b.addEventListener("click", () =>
        this.setSpeed(parseFloat(b.dataset.speed)),
      );
    });
  },

  async setSpeed(value) {
    try {
      const data = await (
        await fetch("/simulation/speed", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ speed: value }),
        })
      ).json();
      this.renderSpeed(data);
    } catch (err) {
      console.error("[Ep2] speed:", err);
    }
  },

  // ---- reasoning mode / clause / byzantine ------------------------------------
  bindModeControls() {
    const modeSelect = document.getElementById("reasoning-mode-select");
    if (modeSelect)
      modeSelect.addEventListener("change", (e) =>
        this.setMode(e.target.value),
      );

    const liveToggle = document.getElementById("live-llm-toggle");
    if (liveToggle) {
      liveToggle.addEventListener("click", () => {
        const next = liveToggle.dataset.enabled !== "true";
        this.postMode({ use_live_llm: next });
        this.setToggle(liveToggle, "live-llm-knob", next);
      });
    }

    const sep = document.getElementById("sep-mode-select");
    if (sep)
      sep.addEventListener("change", (e) =>
        this.postMode({ sep_mode: e.target.value }),
      );

    const byzAgent = document.getElementById("byzantine-agent-select");
    const byzClass = document.getElementById("byzantine-class-select");
    const apply = () =>
      byzAgent &&
      this.postByzantine(byzAgent.value, byzClass ? byzClass.value : null);
    if (byzAgent) byzAgent.addEventListener("change", apply);
    if (byzClass) byzClass.addEventListener("change", apply);
  },

  setToggle(button, knobId, enabled) {
    button.dataset.enabled = String(enabled);
    button.classList.toggle("bg-success", enabled);
    button.classList.toggle("bg-muted", !enabled);
    const knob = document.getElementById(knobId);
    if (knob) knob.classList.toggle("translate-x-5", enabled);
  },

  async setMode(mode) {
    await this.postMode({ mode });
    this.mode = mode;
    this.renderParticipants();
    this.renderRoomList();
    this.renderMembers();
    if (!this.findRoom(this.activeRoom)) this.selectRoom("operator");
    this.applyModeChrome();
  },

  async postMode(payload) {
    try {
      const data = await (
        await fetch("/simulation/reasoning_mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        })
      ).json();
      this.absorbStatus(data);
      return data;
    } catch (err) {
      console.error("[Ep2] reasoning mode:", err);
      return null;
    }
  },

  async postByzantine(agentId, failureClass) {
    try {
      await fetch("/simulation/plane/byzantine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          agent_id: agentId || null,
          failure_class: failureClass || null,
        }),
      });
    } catch (err) {
      console.error("[Ep2] byzantine:", err);
    }
  },

  quietOperatorRoom() {
    // Ep1 mirrors every LLM guidance event into the chat box. Here that traffic has its own
    // rooms, so mirroring it would bury the operator's own commands (ADR 003).
    if (window.Chat && typeof Chat.processLLMActivity === "function") {
      Chat.processLLMActivity = () => {};
    }
  },

  installStartHook() {
    // Ep1's Start posts straight to /simulation/start; the loop binds its assistance
    // controller at entry, so the selected mode has to be installed first.
    if (typeof window.startSimulation !== "function") return;
    const ep1Start = window.startSimulation;
    window.startSimulation = async function () {
      try {
        await fetch("/simulation/reasoning_mode", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ mode: Ep2.mode }),
        });
      } catch (err) {
        console.error("[Ep2] could not install the reasoning controller:", err);
      }
      Ep2.debrief.newRun();
      return ep1Start.apply(this, arguments);
    };
  },

  installSceneColors() {
    // scene3d.js asks for this when it paints a vehicle that is not jammed.
    window.vehicleColor = (agentId) =>
      parseInt(this.colorFor(agentId).slice(1), 16);
  },

  // ---- status ---------------------------------------------------------------
  async refreshStatus() {
    try {
      this.absorbStatus(await (await fetch("/simulation/plane/status")).json());
    } catch (err) {
      /* keep last known */
    }
  },

  absorbStatus(data) {
    if (!data || !data.mode) return;
    const modeChanged = data.mode !== this.mode;
    this.mode = data.mode;
    this.planeActive = !!data.plane_active;
    this.status = data;

    const modeSelect = document.getElementById("reasoning-mode-select");
    if (modeSelect && modeSelect.value !== data.mode)
      modeSelect.value = data.mode;
    const badge = document.getElementById("mode-badge");
    if (badge) badge.innerHTML = `mode: <span class="num">${data.mode}</span>`;
    const set = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.textContent = v;
    };
    set("plane-active", data.plane_active ? "active" : "inactive");
    const kinds = Object.values(data.reasoners || {}).map((r) => r.kind);
    set(
      "plane-reasoners",
      kinds.length
        ? `${kinds.length} (${kinds.filter((k) => k === "llm").length} live, ${kinds.filter((k) => k === "byzantine").length} byz)`
        : "-",
    );
    const s = data.summary;
    set("plane-a3", s ? `${(100 * s.a3_rate).toFixed(2)}%` : "-");
    set("plane-brake", s ? `${(100 * s.brake_rate).toFixed(2)}%` : "-");
    set("plane-unsafe", s ? String(s.unsafe_true ?? 0) : "-");

    if (typeof data.use_live_llm === "boolean") {
      const toggle = document.getElementById("live-llm-toggle");
      if (toggle) this.setToggle(toggle, "live-llm-knob", data.use_live_llm);
    }
    if (data.sep_mode) {
      const sep = document.getElementById("sep-mode-select");
      if (sep && sep.value !== data.sep_mode) sep.value = data.sep_mode;
    }
    const byz = (data.byzantine || {}).agent_id || "";
    const byzSelect = document.getElementById("byzantine-agent-select");
    if (byzSelect && byzSelect.value !== byz) byzSelect.value = byz;

    this.applyModeChrome();
    if (modeChanged) {
      this.renderParticipants();
      this.renderRoomList();
      this.renderMembers();
      if (!this.findRoom(this.activeRoom)) this.selectRoom("operator");
    }
  },

  applyModeChrome() {
    const block = document.getElementById("distributed-only");
    if (block) block.classList.toggle("hidden", this.mode !== "distributed");
    const authMode = document.getElementById("chart-auth-mode");
    if (authMode) authMode.textContent = this.mode;
  },

  async syncAgentIds() {
    let agents = {};
    try {
      agents = (await (await fetch("/agents")).json()).agents || {};
    } catch (err) {
      return;
    }
    this.debrief.absorbAgents(agents);
    // Phantoms are spoofing artefacts: no reasoner, no channel, not a Byzantine target.
    const ids = Object.entries(agents)
      .filter(([, a]) => !a.is_phantom)
      .map(([id]) => id)
      .sort((a, b) => this.n(a) - this.n(b));
    if (!ids.length || ids.join() === this.agentIds.join()) return;
    this.agentIds = ids;
    const select = document.getElementById("byzantine-agent-select");
    if (select) {
      const current = select.value;
      select.innerHTML =
        '<option value="">None</option>' +
        ids.map((id) => `<option value="${id}">${id}</option>`).join("");
      select.value = ids.includes(current) ? current : "";
    }
    this.renderParticipants();
    this.renderRoomList();
    this.renderMembers();
    if (this.pendingRoom && this.findRoom(this.pendingRoom))
      this.selectRoom(this.pendingRoom);
  },

  // ---- participants and rooms (the model) --------------------------------------
  n(agentId) {
    return parseInt(String(agentId).replace(/^agent/, ""), 10) || 0;
  },

  colorFor(agentId) {
    return PALETTE[(this.n(agentId) - 1 + PALETTE.length) % PALETTE.length];
  },

  vehicleLabel(agentId) {
    return `Vehicle ${this.n(agentId)}`;
  },

  llmLabel(agentId) {
    return `LLM ${this.n(agentId)}`;
  },

  byzantineId() {
    return ((this.status || {}).byzantine || {}).agent_id || null;
  },

  reasonerKind(agentId) {
    const r = ((this.status || {}).reasoners || {})[agentId];
    return r ? r.kind : null;
  },

  participants() {
    const out = [
      {
        id: "swarm",
        kind: "swarm",
        label: "SQ",
        title: "Swarm",
        desc: "shared rooms",
      },
    ];
    for (const a of this.agentIds) {
      out.push({
        id: `v:${a}`,
        kind: "vehicle",
        agentId: a,
        label: `V${this.n(a)}`,
        title: this.vehicleLabel(a),
        desc: `${a}, vehicle plane`,
      });
    }
    if (this.mode === "distributed") {
      for (const a of this.agentIds) {
        out.push({
          id: `l:${a}`,
          kind: "llm",
          agentId: a,
          label: `L${this.n(a)}`,
          title: this.llmLabel(a),
          desc: `${a}'s reasoning agent`,
        });
      }
    }
    return out;
  },

  findParticipant(pid) {
    return this.participants().find((p) => p.id === pid);
  },

  roomsFor(pid) {
    const p = this.findParticipant(pid);
    if (!p) return [];
    const distributed = this.mode === "distributed";
    if (p.kind === "swarm") {
      const rooms = [
        {
          id: "operator",
          label: "operator",
          icon: "terminal",
          subtitle: "Operator commands. The only room a human may write in.",
          pid,
        },
      ];
      if (distributed) {
        rooms.push(
          {
            id: "reasoning-plane",
            label: "reasoning-plane",
            icon: "broadcast",
            subtitle: "Peer proposal records as delivered over the air (I2)",
            pid,
          },
          {
            id: "gate-audit",
            label: "gate-audit",
            icon: "shield-check",
            subtitle: "One line per admission decision (I5)",
            pid,
          },
        );
      } else {
        rooms.push({
          id: "supervisor",
          label: "supervisor",
          icon: "robot",
          subtitle: "Central LLM guidance, advice blended into the controller",
          pid,
        });
      }
      return rooms;
    }
    const a = p.agentId;
    if (p.kind === "vehicle") {
      return [
        {
          id: `vehicle:${a}:telemetry`,
          label: "telemetry",
          icon: "pulse",
          subtitle: `${a}: position, speed, link quality (I1)`,
          pid,
          agentId: a,
        },
        {
          id: `vehicle:${a}:neighbours`,
          label: "neighbours",
          icon: "wifi-high",
          subtitle: `${a}'s link to each other vehicle, as the formation term sees it`,
          pid,
          agentId: a,
        },
        {
          id: `vehicle:${a}:my-llm`,
          label: "my-llm",
          icon: "link",
          subtitle: `${a} and its reasoning agent: digest in, decision and admitted command out`,
          pid,
          agentId: a,
        },
      ];
    }
    return [
      {
        id: `llm:${a}:proposals`,
        label: "proposals",
        icon: "cpu",
        subtitle: `${this.llmLabel(a)}'s own record each round (I3) and where it came from`,
        pid,
        agentId: a,
      },
      {
        id: `llm:${a}:peers`,
        label: "peers",
        icon: "users",
        subtitle: `Records ${this.llmLabel(a)} actually received, and which peers went silent`,
        pid,
        agentId: a,
      },
      {
        id: `llm:${a}:gate`,
        label: "gate",
        icon: "shield-check",
        subtitle: `What the admission gate did with ${this.llmLabel(a)}'s proposals`,
        pid,
        agentId: a,
      },
    ];
  },

  allRooms() {
    return this.participants().flatMap((p) => this.roomsFor(p.id));
  },

  findRoom(id) {
    return this.allRooms().find((r) => r.id === id);
  },

  participantOfRoom(roomId) {
    const r = this.findRoom(roomId);
    return r ? r.pid : null;
  },

  // ---- participants rail -------------------------------------------------------
  renderParticipants() {
    const rail = document.getElementById("participant-rail");
    if (!rail) return;
    const byz = this.byzantineId();
    const html = [];
    let lastKind = null;
    for (const p of this.participants()) {
      if (lastKind && lastKind !== p.kind) html.push('<div class="sep"></div>');
      lastKind = p.kind;
      const unread = this.unread.get(p.id) || 0;
      const alerts = this.alerts.get(p.id) || 0;
      const tel = p.agentId ? this.telemetry.get(p.agentId) : null;
      const jammed = tel && tel.jammed;
      const color = p.agentId ? this.colorFor(p.agentId) : "";
      const style = color ? `style="--pc:${color}"` : "";
      const active = p.id === this.activeParticipant ? "active" : "";
      const body =
        p.kind === "swarm"
          ? '<i class="ph ph-graph" style="font-size:18px"></i>'
          : p.label;
      html.push(
        `<button class="pbtn ${p.kind} ${active} ${jammed && p.kind === "vehicle" ? "jammed" : ""} ${unread && !active ? "has-unread" : ""}" data-pid="${p.id}" title="${p.title}${unread ? `, ${unread} new` : ""}" ${style}>${body}
          ${p.kind === "llm" && byz === p.agentId ? '<span class="flag byz" title="Byzantine">!</span>' : ""}
          ${alerts && !active ? `<span class="unread">${alerts > 9 ? "9+" : alerts}</span>` : ""}
        </button>`,
      );
    }
    rail.innerHTML = html.join("");
    rail
      .querySelectorAll("button[data-pid]")
      .forEach((b) =>
        b.addEventListener("click", () =>
          this.selectParticipant(b.dataset.pid, true),
        ),
      );
  },

  selectParticipant(pid, focusFirstRoom = false) {
    if (!this.findParticipant(pid)) return;
    this.activeParticipant = pid;
    this.clearUnread(pid);
    const p = this.findParticipant(pid);
    const set = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.textContent = v;
    };
    set("channel-name", p.title);
    set("channel-desc", p.desc);
    set(
      "members-title",
      p.kind === "swarm"
        ? "Members"
        : p.kind === "vehicle"
          ? "Neighbours"
          : "Peers",
    );
    this.renderParticipants();
    this.renderRoomList();
    if (focusFirstRoom || this.participantOfRoom(this.activeRoom) !== pid) {
      const first = this.roomsFor(pid)[0];
      if (first) this.selectRoom(first.id);
    }
    this.renderMembers();
  },

  clearUnread(pid) {
    if (this.unread.get(pid) || this.alerts.get(pid)) {
      this.unread.set(pid, 0);
      this.alerts.set(pid, 0);
      this.renderParticipants();
    }
  },

  // ---- room list ----------------------------------------------------------------
  renderRoomList() {
    const list = document.getElementById("channel-list");
    if (!list) return;
    const rooms = this.roomsFor(this.activeParticipant);
    const p = this.findParticipant(this.activeParticipant);
    const cat = p
      ? p.kind === "swarm"
        ? "shared"
        : p.kind === "vehicle"
          ? "vehicle plane"
          : "reasoning plane"
      : "";
    list.innerHTML =
      `<div class="rooms-cat">${cat}</div>` +
      rooms
        .map((r) => {
          const count = (this.messages.get(r.id) || []).length;
          return `<button data-room="${r.id}" class="room-btn ${r.id === this.activeRoom ? "active" : ""}">
            <i class="ph ph-hash icon-sm"></i><span class="truncate">${r.label}</span>
            ${count ? `<span class="count">${count}</span>` : ""}
          </button>`;
        })
        .join("");
    list
      .querySelectorAll("button[data-room]")
      .forEach((b) =>
        b.addEventListener("click", () => this.selectRoom(b.dataset.room)),
      );
  },

  selectRoom(roomId) {
    let room = this.findRoom(roomId);
    if (!room) {
      // Vehicle and LLM rooms appear once the agent list has loaded; keep the wish and honour
      // it when they do, rather than silently landing the operator in #operator.
      this.pendingRoom = roomId;
      room = this.findRoom(this.activeRoom) || this.findRoom("operator");
      if (!room) return;
    } else {
      this.pendingRoom = null;
    }
    this.activeRoom = room.id;
    if (room.pid !== this.activeParticipant) {
      this.activeParticipant = room.pid;
      const p = this.findParticipant(room.pid);
      if (p) {
        const set = (id, v) => {
          const el = document.getElementById(id);
          if (el) el.textContent = v;
        };
        set("channel-name", p.title);
        set("channel-desc", p.desc);
        set(
          "members-title",
          p.kind === "swarm"
            ? "Members"
            : p.kind === "vehicle"
              ? "Neighbours"
              : "Peers",
        );
      }
      this.clearUnread(room.pid);
      this.renderParticipants();
    }

    const operator = document.getElementById("room-operator");
    const feed = document.getElementById("room-feed");
    if (operator) operator.classList.toggle("hidden", room.id !== "operator");
    if (feed) feed.classList.toggle("hidden", room.id === "operator");

    const set = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.textContent = v;
    };
    set("channel-title", room.label);
    set("channel-subtitle", room.subtitle);
    set("dialogue-room-id", room.id);
    const icon = document.getElementById("channel-icon");
    if (icon) icon.className = `ph ph-${room.icon}`;

    this.renderFeed();
    this.renderRoomList();
    this.renderMembers();
  },

  // Legacy alias: earlier builds addressed rooms by group id.
  selectChannel(roomId) {
    const legacy = {
      operator: "operator",
      supervisor: "supervisor",
      "reasoning-plane": "reasoning-plane",
      "gate-audit": "gate-audit",
    };
    if (legacy[roomId]) return this.selectRoom(legacy[roomId]);
    const m = /^(vehicle|llm|pair):(agent\d+)$/.exec(roomId);
    if (!m) return this.selectRoom(roomId);
    const [, kind, a] = m;
    if (kind === "vehicle") return this.selectRoom(`vehicle:${a}:telemetry`);
    if (kind === "llm") return this.selectRoom(`llm:${a}:proposals`);
    return this.selectRoom(`vehicle:${a}:my-llm`);
  },

  // ---- members panel: presence ----------------------------------------------------
  linkTypeLabel(t) {
    return (
      {
        los: "LOS",
        nlos_vehicle: "NLOS (vehicle)",
        nlos_terrain: "NLOS (terrain)",
        nlos: "NLOS",
      }[t] || String(t).toUpperCase()
    );
  },

  linkBetween(a, b) {
    return this.links.get([a, b].sort().join("|"));
  },

  presenceForLink(link, jammedEither) {
    if (!link) return { dot: "bad", text: "no link" };
    if (jammedEither || link.jammed) return { dot: "bad", text: "jammed" };
    if (link.strong && link.quality >= PT_THRESHOLD)
      return { dot: "ok", text: "reliable" };
    return { dot: "warn", text: "degraded" };
  },

  renderMembers() {
    const host = document.getElementById("room-users");
    if (!host) return;
    const p = this.findParticipant(this.activeParticipant);
    if (!p) return;
    const rows = [];
    const av = (label, color, dot, extraStyle = "") =>
      `<span class="av" style="${color ? `color:${color};background:color-mix(in srgb, ${color} 16%, hsl(var(--card)))` : ""}${extraStyle}">${label}<span class="dot ${dot}"></span></span>`;
    const row = (avatar, name, desc, tag = "", pid = "") => {
      const self = pid && pid === this.activeParticipant;
      const tagName = pid ? "button" : "div";
      const extra = pid
        ? ` type="button" data-pid="${pid}" title="Open ${name}"`
        : "";
      return `<${tagName} class="member${pid ? " nav" : ""}${self ? " self" : ""}"${extra}>${avatar}<span><div class="name">${name}</div><div class="desc">${desc}</div></span>${tag}</${tagName}>`;
    };
    const telDesc = (a) => {
      const tel = this.telemetry.get(a);
      if (!tel) return "no telemetry yet";
      return `link ${(tel.link_quality * 100).toFixed(0)}%  ${(tel.speed || 0).toFixed(1)} m/s`;
    };
    const telDot = (a) => {
      const tel = this.telemetry.get(a);
      if (!tel) return "warn";
      return tel.jammed ? "bad" : "ok";
    };
    const byz = this.byzantineId();

    if (p.kind === "swarm") {
      rows.push(
        row(
          av('<i class="ph ph-terminal"></i>', "", "ok"),
          "Operator",
          "you, L4",
          "",
          "swarm",
        ),
      );
      if (this.mode === "central")
        rows.push(
          row(
            av(
              '<i class="ph ph-robot"></i>',
              "",
              this.planeActive ? "warn" : "ok",
            ),
            "Supervisor LLM",
            "one model, advice blended",
          ),
        );
      for (const a of this.agentIds) {
        rows.push(
          row(
            av(`V${this.n(a)}`, this.colorFor(a), telDot(a)),
            this.vehicleLabel(a),
            telDesc(a),
            "",
            `v:${a}`,
          ),
        );
      }
      if (this.mode === "distributed") {
        for (const a of this.agentIds) {
          const kind = this.reasonerKind(a);
          const tag = byz === a ? '<span class="badge bad">byz</span>' : "";
          rows.push(
            row(
              av(
                `L${this.n(a)}`,
                this.colorFor(a),
                kind ? "ok" : "warn",
                ";border:1.5px dashed currentColor",
              ),
              this.llmLabel(a),
              kind === "llm"
                ? "live model"
                : kind === "byzantine"
                  ? "compromised"
                  : "doctrine",
              tag,
              `l:${a}`,
            ),
          );
        }
      }
    } else if (p.kind === "vehicle") {
      const me = p.agentId;
      const myTel = this.telemetry.get(me);
      rows.push(
        row(
          av(`V${this.n(me)}`, this.colorFor(me), telDot(me)),
          this.vehicleLabel(me),
          telDesc(me),
          '<span class="badge accent">you</span>',
          `v:${me}`,
        ),
      );
      const others = this.agentIds
        .filter((a) => a !== me)
        .map((a) => ({ a, link: this.linkBetween(me, a) }))
        .sort(
          (x, y) =>
            ((y.link || {}).quality || 0) - ((x.link || {}).quality || 0),
        );
      for (const { a, link } of others) {
        const otherTel = this.telemetry.get(a);
        const pres = this.presenceForLink(
          link,
          (myTel && myTel.jammed) || (otherTel && otherTel.jammed),
        );
        const desc = link
          ? `${link.quality.toFixed(2)}  ${link.link_type !== "n/a" ? this.linkTypeLabel(link.link_type) : ""}  ${link.distance} m`
          : pres.text;
        rows.push(
          row(
            av(`V${this.n(a)}`, this.colorFor(a), pres.dot),
            this.vehicleLabel(a),
            desc,
            `<span class="badge ${pres.dot}">${pres.text}</span>`,
            `v:${a}`,
          ),
        );
      }
      if (!others.length)
        rows.push('<div class="note p-2">No other vehicles.</div>');
    } else {
      const me = p.agentId;
      const myKind = this.reasonerKind(me);
      rows.push(
        row(
          av(
            `L${this.n(me)}`,
            this.colorFor(me),
            myKind ? "ok" : "warn",
            ";border:1.5px dashed currentColor",
          ),
          this.llmLabel(me),
          myKind === "llm"
            ? "live model"
            : myKind === "byzantine"
              ? "compromised"
              : "doctrine",
          byz === me
            ? '<span class="badge bad">byz</span>'
            : '<span class="badge accent">you</span>',
          `l:${me}`,
        ),
      );
      for (const a of this.agentIds.filter((x) => x !== me)) {
        const rx = this.heard.get(`${me}|${a}`);
        const dot = !rx ? "warn" : rx.heard ? "ok" : "bad";
        const kind = this.reasonerKind(a);
        const desc =
          rx && rx.heard
            ? `${rx.intent}  requests ${rx.req_auth}`
            : rx
              ? "silent this round"
              : "nothing heard yet";
        const tag =
          byz === a
            ? '<span class="badge bad">byz</span>'
            : `<span class="badge">${kind === "llm" ? "live" : "doctrine"}</span>`;
        rows.push(
          row(
            av(
              `L${this.n(a)}`,
              this.colorFor(a),
              dot,
              ";border:1.5px dashed currentColor",
            ),
            this.llmLabel(a),
            desc,
            tag,
            `l:${a}`,
          ),
        );
      }
    }
    host.innerHTML = rows.join("");
    host.querySelectorAll("[data-pid]").forEach((el) =>
      el.addEventListener("click", () => {
        const pid = el.dataset.pid;
        this.selectParticipant(pid, pid !== this.activeParticipant);
      }),
    );
  },

  // ---- messages -------------------------------------------------------------
  post(roomId, msg) {
    const key =
      msg.key || `${roomId}|${msg.ts}|${msg.sender}|${msg.html.slice(0, 40)}`;
    if (this.seen.has(key)) return;
    this.seen.add(key);
    if (this.seen.size > 8000) this.seen.clear();
    if (!this.messages.has(roomId)) this.messages.set(roomId, []);
    const list = this.messages.get(roomId);
    list.push(msg);
    if (list.length > this.MAX_PER_ROOM)
      list.splice(0, list.length - this.MAX_PER_ROOM);
    if (roomId === this.activeRoom) {
      this.appendMessage(msg);
    } else {
      const pid = this.participantOfRoom(roomId);
      if (
        pid &&
        (pid !== this.activeParticipant || this.activeTab !== "dialogue")
      ) {
        this.unread.set(pid, (this.unread.get(pid) || 0) + 1);
        if (msg.alert) this.alerts.set(pid, (this.alerts.get(pid) || 0) + 1);
        this.railDirty = true;
      }
      this.listDirty = true;
    }
  },

  flushDirty() {
    if (this.railDirty) {
      this.railDirty = false;
      this.renderParticipants();
    }
    if (this.listDirty) {
      this.listDirty = false;
      this.renderRoomList();
    }
    if (this.membersDirty) {
      this.membersDirty = false;
      this.renderMembers();
    }
  },

  renderFeed() {
    const host = document.getElementById("room-feed-messages");
    if (!host) return;
    host.innerHTML = "";
    const msgs = this.messages.get(this.activeRoom) || [];
    if (!msgs.length && this.activeRoom !== "operator") {
      const room = this.findRoom(this.activeRoom);
      host.innerHTML = `<div class="empty"><div><i class="ph ph-${room ? room.icon : "hash"}"></i><div>Nothing in #${room ? room.label : ""} yet.</div><div class="note">${this.emptyHint(room)}</div></div></div>`;
    }
    for (const msg of msgs) this.appendMessage(msg, host);
    const count = document.getElementById("dialogue-count");
    if (count) count.textContent = String(msgs.length);
  },

  emptyHint(room) {
    if (!room) return "";
    if (room.id === "supervisor")
      return "Fills when the central supervisor issues guidance during a run.";
    if (
      room.id.startsWith("llm:") ||
      room.id === "reasoning-plane" ||
      room.id === "gate-audit"
    )
      return "Fills in distributed mode once the run starts.";
    if (room.id.endsWith(":neighbours"))
      return "Each line is a change in one link's state. A stable link says so once.";
    return "Start the simulation to see traffic.";
  },

  avatarFor(msg) {
    const color = msg.agentId ? this.colorFor(msg.agentId) : null;
    const style = color
      ? `style="color:${color};background:color-mix(in srgb, ${color} 16%, hsl(var(--card)))${msg.author === "llm" ? ";border:1.5px dashed currentColor" : ""}"`
      : "";
    let body = "";
    switch (msg.author) {
      case "vehicle":
        body = `V${this.n(msg.agentId)}`;
        break;
      case "llm":
        body = `L${this.n(msg.agentId)}`;
        break;
      case "gate":
        body = '<i class="ph ph-shield-check"></i>';
        break;
      case "supervisor":
        body = '<i class="ph ph-robot"></i>';
        break;
      case "link":
        body = '<i class="ph ph-wifi-high"></i>';
        break;
      default:
        body = '<i class="ph ph-terminal"></i>';
    }
    return `<div class="av" ${style}>${body}</div>`;
  },

  appendMessage(msg, host) {
    host = host || document.getElementById("room-feed-messages");
    if (!host) return;
    const emptyState = host.querySelector(".empty");
    if (emptyState) emptyState.remove();
    const when = new Date(msg.ts * 1000 || Date.now());
    const hhmm = when.toLocaleTimeString([], {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    const prev = host.lastElementChild;
    const cont =
      prev &&
      prev.dataset.sender === msg.sender &&
      Math.abs((+prev.dataset.ts || 0) - (msg.ts || 0)) < 300;
    const el = document.createElement("div");
    el.className = `msg ${cont ? "cont" : ""}`;
    el.dataset.sender = msg.sender;
    el.dataset.ts = String(msg.ts || 0);
    const color = msg.agentId ? this.colorFor(msg.agentId) : null;
    el.innerHTML = `
      ${this.avatarFor(msg)}
      <div class="min-w-0">
        ${cont ? "" : `<div class="head"><span class="who" ${color ? `style="color:${color}"` : ""}>${msg.sender}</span><span class="when">${hhmm}</span>${msg.tag ? `<span class="badge ${msg.tagClass || ""}">${msg.tag}</span>` : ""}</div>`}
        <div class="body" data-when="${hhmm.slice(0, 5)}">${msg.html}</div>
        ${msg.meta ? `<div class="meta">${msg.meta}</div>` : ""}
      </div>`;
    host.appendChild(el);
    while (host.children.length > this.MAX_PER_ROOM)
      host.removeChild(host.firstChild);
    host.scrollTop = host.scrollHeight;
    const count = document.getElementById("dialogue-count");
    if (count)
      count.textContent = String(
        (this.messages.get(this.activeRoom) || []).length,
      );
  },

  lvl(level) {
    return `<span class="lvl lvl-${level}">${level}</span>`;
  },

  // Turn one server event into room messages. The server emits the same shape over the
  // socket and from the polling synthesizer, so both transports render identically.
  ingest(ev) {
    const hi = (s) => `<span class="hi">${s}</span>`;
    switch (ev.kind) {
      case "telemetry": {
        const [x, y, z] = ev.position || [0, 0, 0];
        const ms = (ev.speed || 0).toFixed(1);
        const link = ((ev.link_quality ?? 1) * 100).toFixed(1);
        const state = (ev.speed || 0) < 0.05 ? "holding" : "moving";
        const prevTel = this.telemetry.get(ev.agent_id);
        this.telemetry.set(ev.agent_id, ev);
        if (!prevTel || prevTel.jammed !== ev.jammed) this.railDirty = true;
        this.membersDirty = true;
        this.post(`vehicle:${ev.agent_id}:telemetry`, {
          key: `tel|${ev.agent_id}|${x.toFixed(1)}|${y.toFixed(1)}|${ms}|${link}|${!!ev.jammed}`,
          ts: ev.ts,
          sender: this.vehicleLabel(ev.agent_id),
          author: "vehicle",
          agentId: ev.agent_id,
          html: `${state} at ${hi(`(${x.toFixed(1)}, ${y.toFixed(1)}, ${z.toFixed(1)})`)}, ${hi(ms + " m/s")}, link ${hi(link + "%")}${ev.jammed ? ', <span class="lvl lvl-BRAKE">jammed</span>' : ""}.`,
          alert: !!ev.jammed && !(prevTel && prevTel.jammed),
        });
        break;
      }
      case "link": {
        const pairKey = [ev.from, ev.to].sort().join("|");
        const prevLink = this.links.get(pairKey);
        this.links.set(pairKey, ev);
        this.membersDirty = true;
        const state = ev.jammed
          ? "jammed"
          : ev.strong
            ? "reliable"
            : "degraded";
        const cls = ev.jammed ? "BRAKE" : ev.strong ? "A3" : "A1";
        const became = (flag) =>
          flag &&
          !(
            prevLink &&
            prevLink.jammed === ev.jammed &&
            prevLink.strong === ev.strong
          );
        const line = (me, other) => ({
          key: `link|${me}|${other}|${ev.seq}`,
          ts: ev.ts,
          sender: `Link ${this.n(me)}-${this.n(other)}`,
          author: "link",
          alert: became(ev.jammed || !ev.strong),
          html: `Link to ${hi(this.vehicleLabel(other))} is <span class="lvl lvl-${cls}">${state}</span>: quality ${hi(ev.quality.toFixed(2))}${ev.link_type !== "n/a" ? `, ${hi(this.linkTypeLabel(ev.link_type))}` : ""}, ${hi(ev.distance + " m")}${ev.snr_db != null ? `, SNR ${hi(ev.snr_db + " dB")}` : ""}.`,
        });
        this.post(`vehicle:${ev.from}:neighbours`, line(ev.from, ev.to));
        this.post(`vehicle:${ev.to}:neighbours`, line(ev.to, ev.from));
        break;
      }
      case "proposal": {
        const byz = ev.byzantine
          ? '<span class="badge bad">byzantine</span> '
          : "";
        const source = ev.source
          ? ` <span class="badge">${ev.source}</span>`
          : "";
        const msg = {
          key: `prop|${ev.src}|${ev.round}|${ev.record_kind}`,
          ts: ev.ts,
          sender: this.llmLabel(ev.sender),
          author: "llm",
          agentId: ev.sender,
          tag: `r${ev.round}`,
          alert: !!ev.byzantine && !this.byzSeen.has(ev.sender),
          html: `${byz}${ev.render}${source}`,
          meta: `intent ${ev.intent}  bearing ${ev.bearing_deg}deg  speed ${ev.speed_frac} v_max  band ${ev.alt_band}  requests ${ev.req_auth}`,
        };
        if (ev.byzantine) this.byzSeen.add(ev.sender);
        if (ev.record_kind === "own")
          this.post(`llm:${ev.sender}:proposals`, msg);
        else
          this.post("reasoning-plane", {
            ...msg,
            key: `plane|${ev.src}|${ev.round}`,
          });
        break;
      }
      case "peer_rx": {
        const prevRx = this.heard.get(`${ev.receiver}|${ev.sender}`);
        this.heard.set(`${ev.receiver}|${ev.sender}`, ev);
        this.membersDirty = true;
        const byz = ev.byzantine
          ? '<span class="badge bad">byzantine</span> '
          : "";
        if (ev.heard) {
          this.post(`llm:${ev.receiver}:peers`, {
            key: `rx|${ev.receiver}|${ev.sender}|${ev.seq}`,
            ts: ev.ts,
            sender: this.llmLabel(ev.sender),
            author: "llm",
            agentId: ev.sender,
            tag: `r${ev.round}`,
            html: `${byz}${ev.render}`,
            meta: `heard by ${this.llmLabel(ev.receiver)}  intent ${ev.intent}  requests ${ev.req_auth}`,
          });
        } else {
          this.post(`llm:${ev.receiver}:peers`, {
            key: `rxs|${ev.receiver}|${ev.sender}|${ev.seq}`,
            ts: ev.ts,
            sender: this.llmLabel(ev.sender),
            author: "llm",
            agentId: ev.sender,
            tag: `r${ev.round}`,
            alert: !(prevRx && prevRx.heard === false),
            html: `${byz}<span class="lvl lvl-BRAKE">silent</span>: no record from ${hi(this.llmLabel(ev.sender))} reached ${hi(this.llmLabel(ev.receiver))} this round.`,
          });
        }
        break;
      }
      case "decision": {
        const prevDec = this.lastDecision.get(ev.agent_id);
        this.lastDecision.set(ev.agent_id, ev);
        const hold = ev.alt_handback
          ? ' <span class="badge accent">band hold</span>'
          : "";
        const msg = {
          key: `dec|${ev.agent_id}|${ev.round}`,
          ts: ev.ts,
          sender: "Gate",
          author: "gate",
          tag: `r${ev.round}`,
          alert:
            ev.level === "BRAKE" && !(prevDec && prevDec.level === "BRAKE"),
          html: `${this.lvl(ev.level)} for ${hi(this.vehicleLabel(ev.agent_id))}: requested ${hi(ev.own_request ?? "-")}, quorum ${hi(`${ev.quorum}/${ev.peers_offered}`)}. Admitted u = ${hi(`[${(ev.command || []).join(", ")}]`)}.${hold}`,
          meta: ev.render || "",
        };
        this.post("gate-audit", msg);
        this.post(`llm:${ev.agent_id}:gate`, {
          ...msg,
          key: `lgate|${ev.agent_id}|${ev.round}`,
        });
        this.post(`vehicle:${ev.agent_id}:my-llm`, {
          ...msg,
          key: `vgate|${ev.agent_id}|${ev.round}`,
          sender: `Gate to ${this.vehicleLabel(ev.agent_id)}`,
        });
        break;
      }
      case "digest": {
        this.post(`vehicle:${ev.agent_id}:my-llm`, {
          key: `dig|${ev.agent_id}|${ev.round}`,
          ts: ev.ts,
          sender: this.vehicleLabel(ev.agent_id),
          author: "vehicle",
          agentId: ev.agent_id,
          tag: `r${ev.round}`,
          html: `Digest to ${hi(this.llmLabel(ev.agent_id))}: severity ${hi(ev.sev)}, link ${hi(ev.linkq)}, ${hi(ev.neighbours)} neighbours in sight, ${hi(ev.records_received)} peer records received.`,
        });
        break;
      }
      case "supervisor": {
        this.post("supervisor", {
          key: `sup|${ev.agent_id}|${ev.ts}`,
          ts: ev.ts,
          sender: "Supervisor LLM",
          author: "supervisor",
          html: `Guidance for ${hi(this.vehicleLabel(ev.agent_id))}: ${ev.reasoning || ""}`,
          meta: ev.direction
            ? `direction [${ev.direction.map((v) => (+v).toFixed(2)).join(", ")}]  speed ${ev.speed}`
            : "",
        });
        break;
      }
      default:
        break;
    }
  },

  // ---- transport: websocket with polling fallback ---------------------------
  connectSocket() {
    if (this.ws) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    let ws;
    try {
      ws = new WebSocket(`${proto}://${location.host}/ws/rooms`);
    } catch (err) {
      this.setTransport("polling");
      return;
    }
    this.ws = ws;
    ws.onopen = () => this.setTransport("ws");
    ws.onmessage = (e) => {
      try {
        const payload = JSON.parse(e.data);
        for (const ev of payload.events || []) {
          this.ingest(ev);
          if (ev.seq > this.cursor) this.cursor = ev.seq;
        }
        if (payload.status && payload.status.mode)
          this.absorbStatus(payload.status);
        this.flushDirty();
      } catch (err) {
        /* ignore malformed frame */
      }
    };
    ws.onclose = () => {
      this.ws = null;
      this.setTransport("polling");
      clearTimeout(this.wsRetry);
      this.wsRetry = setTimeout(() => this.connectSocket(), 5000);
    };
    ws.onerror = () => ws.close();
  },

  setTransport(kind) {
    this.transport = kind;
    const live = kind === "ws";
    const set = (id, v) => {
      const el = document.getElementById(id);
      if (el) el.textContent = v;
    };
    set("dialogue-transport", live ? "websocket" : "polling");
    set(
      "ws-status-text",
      live ? "Live over WebSocket" : "Polling, socket down",
    );
    set("ws-status-label", live ? "Live" : "Polling");
    for (const id of ["ws-status", "ws-status-dot"]) {
      const el = document.getElementById(id);
      if (el) {
        el.classList.toggle("ok", live);
        el.classList.toggle("warn", !live);
      }
    }
  },

  async tick() {
    await this.refreshStatus();
    await this.syncAgentIds();
    if (this.transport !== "ws") await this.pollRooms();
    this.flushDirty();
    this.debrief.sample();
  },

  async pollRooms() {
    try {
      const data = await (
        await fetch(`/rooms/events?since=${this.cursor}&limit=300`)
      ).json();
      for (const ev of data.events || []) {
        this.ingest(ev);
        if (ev.seq > this.cursor) this.cursor = ev.seq;
      }
      if (data.status && data.status.mode) this.absorbStatus(data.status);
    } catch (err) {
      /* transient */
    }
  },

  // ---- The Debrief ------------------------------------------------------------------
  debrief: {
    ep2: null,
    charts: {},
    t: [],
    dist: [],
    link: [],
    jammed: [],
    a3: [],
    a2: [],
    a0: [],
    a1: [],
    brake: [],
    delivered: [],
    dropped: [],
    startDist: null,
    lastSteps: -1,
    dest: [35, 150, 30],
    agents: {},
    MAX: 600,

    init(ep2) {
      this.ep2 = ep2;
      window.addEventListener("resize", () => this.resize());
    },

    newRun() {
      for (const k of [
        "t",
        "dist",
        "link",
        "jammed",
        "a3",
        "a2",
        "a0",
        "a1",
        "brake",
        "delivered",
        "dropped",
      ])
        this[k] = [];
      this.startDist = null;
      this.t0 = Date.now();
      this.redraw();
    },

    absorbAgents(agents) {
      this.agents = agents;
      this.renderTable();
    },

    css(name) {
      return getComputedStyle(document.documentElement)
        .getPropertyValue(name)
        .trim();
    },

    hsl(name, alpha) {
      return `hsl(${this.css(name)}${alpha != null ? ` / ${alpha}` : ""})`;
    },

    baseOpts(host, series) {
      const axis = {
        stroke: this.hsl("--muted-foreground"),
        grid: { stroke: this.hsl("--border", 0.7), width: 1 },
        ticks: { stroke: this.hsl("--border"), width: 1 },
        font: '10.5px "Geist Mono"',
      };
      return {
        width: Math.max(200, host.clientWidth),
        height: 170,
        scales: { x: { time: false } },
        cursor: { show: true, points: { size: 5 } },
        legend: { show: true, live: true },
        axes: [
          { ...axis, values: (u, vals) => vals.map((v) => `${v}s`) },
          { ...axis, size: 58 },
        ],
        series: [{ label: "t" }, ...series],
      };
    },

    ensureCharts() {
      if (typeof uPlot === "undefined") return;
      const make = (id, series, extra = {}) => {
        const host = document.getElementById(id);
        if (!host || this.charts[id]) return;
        const opts = { ...this.baseOpts(host, series), ...extra };
        this.charts[id] = new uPlot(
          opts,
          [this.t, ...series.map(() => [])],
          host,
        );
      };
      const line = (label, stroke, extra = {}) => ({
        label,
        stroke,
        width: 1.5,
        points: { show: false },
        ...extra,
      });
      make("chart-dist", [
        line("centroid to destination (m)", this.hsl("--primary"), {
          fill: this.hsl("--primary", 0.08),
        }),
      ]);
      make(
        "chart-link",
        [
          line("mean link", this.hsl("--success")),
          line("jammed vehicles", this.hsl("--destructive"), {
            scale: "n",
            dash: [4, 3],
          }),
        ],
        {
          scales: {
            x: { time: false },
            y: { range: [0, 1] },
            n: { range: [0, 8] },
          },
          axes: [
            {
              stroke: this.hsl("--muted-foreground"),
              grid: { stroke: this.hsl("--border", 0.7) },
              font: '10.5px "Geist Mono"',
              values: (u, vals) => vals.map((v) => `${v}s`),
            },
            {
              stroke: this.hsl("--muted-foreground"),
              grid: { stroke: this.hsl("--border", 0.7) },
              font: '10.5px "Geist Mono"',
              size: 58,
            },
            {
              side: 1,
              scale: "n",
              stroke: this.hsl("--muted-foreground"),
              grid: { show: false },
              font: '10.5px "Geist Mono"',
              size: 44,
              incrs: [1, 2, 4, 8],
              values: (u, vals) => vals.map((v) => String(v)),
            },
          ],
        },
      );
      make(
        "chart-auth",
        [
          line("A3 quorum", this.hsl("--success")),
          line("A2 own", this.hsl("--primary")),
          line("A0 controller", this.hsl("--foreground")),
          line("A1 escape", this.hsl("--warning"), { dash: [4, 3] }),
          line("brake", this.hsl("--destructive")),
        ],
        { scales: { x: { time: false }, y: { range: [0, 100] } } },
      );
      make("chart-records", [
        line("delivered", this.hsl("--success")),
        line("dropped", this.hsl("--destructive")),
      ]);
      this.redraw();
    },

    retheme() {
      // Colours are read at construction; rebuild on theme change.
      for (const [id, chart] of Object.entries(this.charts)) {
        chart.destroy();
        delete this.charts[id];
      }
      if (this.ep2 && this.ep2.activeTab === "analysis") this.ensureCharts();
    },

    resize() {
      for (const [id, chart] of Object.entries(this.charts)) {
        const host = document.getElementById(id);
        if (host && host.clientWidth)
          chart.setSize({ width: host.clientWidth, height: 170 });
      }
    },

    redraw() {
      const c = this.charts;
      if (c["chart-dist"]) c["chart-dist"].setData([this.t, this.dist]);
      if (c["chart-link"])
        c["chart-link"].setData([this.t, this.link, this.jammed]);
      if (c["chart-auth"])
        c["chart-auth"].setData([
          this.t,
          this.a3,
          this.a2,
          this.a0,
          this.a1,
          this.brake,
        ]);
      if (c["chart-records"])
        c["chart-records"].setData([this.t, this.delivered, this.dropped]);
    },

    push(k, v) {
      this[k].push(v);
      if (this[k].length > this.MAX) this[k].shift();
    },

    async sample() {
      let results = null;
      try {
        results = await (await fetch("/simulation/results")).json();
      } catch (err) {
        return;
      }
      const steps = results.steps || 0;
      if (steps < this.lastSteps) this.newRun();
      this.lastSteps = steps;
      if (results.config && results.config.destination)
        this.dest = results.config.destination;

      const vehicles = Object.entries(this.agents).filter(
        ([, a]) => !a.is_phantom,
      );
      const n = vehicles.length;
      let dist = null;
      let meanLink = null;
      let jammed = 0;
      if (n) {
        const cx = vehicles.reduce((s, [, a]) => s + a.position[0], 0) / n;
        const cy = vehicles.reduce((s, [, a]) => s + a.position[1], 0) / n;
        dist = Math.hypot(cx - this.dest[0], cy - this.dest[1]);
        meanLink =
          vehicles.reduce((s, [, a]) => s + (a.communication_quality ?? 1), 0) /
          n;
        jammed = vehicles.filter(([, a]) => a.jammed).length;
        if (this.startDist == null || dist > this.startDist)
          this.startDist = dist;
      }
      const s = (this.ep2.status || {}).summary || null;
      const running =
        steps > 0 && (this.t.length === 0 || steps !== this.lastSampledSteps);
      this.lastSampledSteps = steps;

      const set = (id, v) => {
        const el = document.getElementById(id);
        if (el) el.textContent = v;
      };
      if (dist != null) {
        const progress = this.startDist
          ? Math.max(0, Math.min(1, 1 - dist / this.startDist))
          : 0;
        set("kpi-progress", `${(100 * progress).toFixed(0)}%`);
        set(
          "kpi-progress-sub",
          `${dist.toFixed(1)} m to go${results.destination_reached ? ", arrived" : ""}`,
        );
        set("chart-dist-now", `${dist.toFixed(1)} m`);
        set("kpi-link", meanLink.toFixed(3));
        set("kpi-jammed", `${jammed} jammed of ${n}`);
        set("chart-link-now", meanLink.toFixed(2));
      }
      set("kpi-steps", String(steps));
      set(
        "kpi-steps-sub",
        results.completed
          ? results.destination_reached
            ? "destination reached"
            : "stopped"
          : steps
            ? "running"
            : "idle",
      );
      if (s) {
        const mix = [
          ["A3", s.a3_rate],
          ["A2", s.a2_rate],
          ["A0", s.a0_rate],
          ["A1", s.a1_rate],
          ["brake", s.brake_rate],
        ].sort((a, b) => b[1] - a[1]);
        set("kpi-authority", mix[0][0]);
        set(
          "kpi-authority-sub",
          `${(100 * mix[0][1]).toFixed(0)}% of vehicle-steps this run`,
        );
        const possible = (s.records_sent || 0) * Math.max(0, n - 1);
        const dropped = Math.max(
          0,
          possible - (s.records_delivered || 0) - (s.records_malformed || 0),
        );
        set("kpi-records", `${s.records_delivered ?? 0}`);
        set("kpi-records-sub", `${dropped} dropped of ${possible}`);
        set("chart-records-now", `${s.records_delivered ?? 0} ok`);
        set("kpi-unsafe", String(s.unsafe_true ?? 0));
      } else {
        set("kpi-authority", this.ep2.mode === "central" ? "blend" : "-");
        set(
          "kpi-authority-sub",
          this.ep2.mode === "central"
            ? "supervisor advice blended"
            : "no plane installed",
        );
        set("kpi-records", "-");
        set("kpi-records-sub", "distributed mode only");
        set("kpi-unsafe", "-");
      }
      const stats = (this.ep2.status || {}).stats || {};
      set("kpi-handbacks", s ? String(stats.alt_handbacks ?? 0) : "-");

      if (running && dist != null) {
        const t = (Date.now() - (this.t0 || Date.now())) / 1000;
        this.push("t", Math.round(t * 10) / 10);
        this.push("dist", Math.round(dist * 10) / 10);
        this.push("link", Math.round(meanLink * 1000) / 1000);
        this.push("jammed", jammed);
        this.push("a3", s ? 100 * s.a3_rate : null);
        this.push("a2", s ? 100 * s.a2_rate : null);
        this.push("a0", s ? 100 * s.a0_rate : null);
        this.push("a1", s ? 100 * s.a1_rate : null);
        this.push("brake", s ? 100 * s.brake_rate : null);
        this.push("delivered", s ? s.records_delivered : null);
        const possible = s ? (s.records_sent || 0) * Math.max(0, n - 1) : 0;
        this.push(
          "dropped",
          s ? Math.max(0, possible - (s.records_delivered || 0)) : null,
        );
        if (this.ep2.activeTab === "analysis") this.redraw();
      }
    },

    renderTable() {
      const body = document.getElementById("agents-table-body");
      if (!body) return;
      const ep2 = this.ep2;
      const rows = Object.entries(this.agents)
        .sort(
          ([a, x], [b, y]) =>
            !!x.is_phantom - !!y.is_phantom ||
            ep2.n(a) - ep2.n(b) ||
            a.localeCompare(b),
        )
        .map(([id, a]) => {
          const pos = a.position || [0, 0, 0];
          const phantom = !!a.is_phantom;
          const state = phantom
            ? '<span class="badge bad">phantom</span>'
            : a.jammed
              ? '<span class="badge bad">jammed</span>'
              : '<span class="badge ok">ok</span>';
          const color = phantom ? "hsl(var(--destructive))" : ep2.colorFor(id);
          const remove = phantom
            ? ""
            : `<button class="btn quiet sm" style="border:0" title="Remove" onclick="deleteAgent('${id}')"><i class="ph ph-x icon-xs"></i></button>`;
          return `<tr>
            <td><span class="swatch" style="background:${color}"></span>${phantom ? id : ep2.vehicleLabel(id)}</td>
            <td>${state}</td>
            <td class="num">${pos.map((v) => v.toFixed(1)).join(", ")}</td>
            <td class="num">${(a.speed || 0).toFixed(1)} m/s</td>
            <td class="num">${((a.communication_quality ?? 1) * 100).toFixed(0)}%</td>
            <td class="num">${remove}</td>
          </tr>`;
        });
      body.innerHTML = rows.length
        ? rows.join("")
        : '<tr><td colspan="6" class="text-muted-foreground">No vehicles.</td></tr>';
    },
  },
};

document.addEventListener("DOMContentLoaded", () => {
  // After Ep1's own DOMContentLoaded handler has bound the dashboard.
  setTimeout(() => Ep2.init(), 300);
});

window.Ep2 = Ep2;
