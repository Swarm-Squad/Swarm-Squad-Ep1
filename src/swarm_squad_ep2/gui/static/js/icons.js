/**
 * Phosphor icons behind Lucide's API.
 *
 * Ep1's app.js calls `lucide.createIcons()` after it injects markup and expects `<i data-lucide>`
 * placeholders to become icons. Ep2 ships one icon family (Phosphor, as a font), so this shim
 * turns any `data-lucide="name"` into `<i class="ph ph-<mapped>">` and offers the same call.
 * Ep2's own markup uses Phosphor classes directly; the shim is for the Ep1 engine.
 */
(function () {
  const MAP = {
    // Lucide name -> Phosphor name
    activity: "pulse",
    "bar-chart-2": "chart-bar",
    "bar-chart-3": "chart-bar",
    bot: "robot",
    box: "cube",
    brain: "brain",
    bug: "bug",
    car: "car",
    "chevron-down": "caret-down",
    "chevron-right": "caret-right",
    cpu: "cpu",
    "file-json": "brackets-curly",
    "file-spreadsheet": "file-csv",
    gauge: "gauge",
    hand: "hand",
    hash: "hash",
    image: "image",
    "layout-list": "list",
    link: "link",
    "line-chart": "chart-line-up",
    lock: "lock",
    map: "map-trifold",
    "maximize-2": "arrows-out",
    "messages-square": "chats-circle",
    moon: "moon",
    "mouse-pointer-2": "cursor",
    "move-3d": "arrows-out-cardinal",
    paperclip: "paperclip",
    play: "play",
    plus: "plus",
    radio: "broadcast",
    "radio-tower": "cell-tower",
    "rotate-ccw": "arrow-counter-clockwise",
    search: "magnifying-glass",
    send: "paper-plane-right",
    "shield-alert": "shield-warning",
    "shield-check": "shield-check",
    shuffle: "shuffle",
    "sliders-horizontal": "sliders-horizontal",
    smile: "smiley",
    square: "stop",
    sun: "sun",
    terminal: "terminal",
    users: "users",
    waypoints: "graph",
    x: "x",
  };

  function convert(el) {
    const name = el.getAttribute("data-lucide");
    if (!name) return;
    const ph = MAP[name] || name;
    el.removeAttribute("data-lucide");
    el.setAttribute("data-icon", ph);
    // Strip a previous Phosphor class, then apply the new one; keep every other class.
    el.className = el.className
      .split(/\s+/)
      .filter((c) => c && c !== "ph" && !c.startsWith("ph-"))
      .concat(["ph", `ph-${ph}`])
      .join(" ");
  }

  function createIcons(opts) {
    const roots = opts && opts.nodes ? opts.nodes : [document];
    for (const root of roots) {
      if (!root) continue;
      if (
        root.nodeType === 1 &&
        root.hasAttribute &&
        root.hasAttribute("data-lucide")
      )
        convert(root);
      const scope = root.querySelectorAll ? root : document;
      scope.querySelectorAll("[data-lucide]").forEach(convert);
    }
  }

  window.lucide = { createIcons, MAP };
})();
