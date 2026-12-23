// Draws the charts of a report. No dependencies, no network.
// All text from the log goes through textContent, never through innerHTML.
"use strict";
(() => {
  const data = JSON.parse(document.getElementById("data").textContent);
  const isFleet = data.kind === "fleet";
  const MARGIN = { left: 44, right: 12, top: 18, bottom: 20 };
  const PLOT_HEIGHT = 116;
  const LANE_HEIGHT = 36;
  const TIME_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400];

  // --- Small helpers ----------------------------------------------------------------------

  function element(tag, attributes = {}, ...children) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    node.append(...children);
    return node;
  }

  function shape(tag, attributes = {}, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    if (text !== undefined) node.textContent = text;
    return node;
  }

  const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

  function clock(seconds) {
    const total = Math.max(0, Math.round(seconds));
    return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, "0")}`;
  }

  const position = (x) => (isFleet ? `Flight ${Math.round(x)}` : clock(x));

  function number(value) {
    if (Number.isInteger(value)) return String(value);
    const size = Math.abs(value);
    return value.toFixed(size >= 100 ? 0 : size >= 10 ? 1 : 2);
  }

  function quantity(value, unit) {
    if (value === null || value === undefined) return "no data";
    return number(value) + (unit === "" || unit === "°" ? unit : ` ${unit}`);
  }

  /** Round tick positions, about `count` of them. */
  function ticks(low, high, count) {
    const raw = (high - low) / count;
    const power = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= raw);
    const result = [];
    for (let i = Math.ceil(low / step - 1e-9); i * step <= high + step * 1e-9; i++) {
      result.push(Number((i * step).toPrecision(10)));
    }
    return result;
  }

  function xTicks([low, high], width) {
    const most = Math.max(2, Math.floor(width / 70));
    const steps = isFleet ? [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000] : TIME_STEPS;
    const step = steps.find((s) => (high - low) / s <= most) ?? steps.at(-1);
    const result = [];
    for (let x = Math.ceil(low / step) * step; x <= high; x += step) result.push(x);
    return result;
  }

  /** Index of the sample closest to x. */
  function nearest(t, x) {
    let low = 0;
    let high = t.length - 1;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (t[middle] < x) low = middle + 1;
      else high = middle;
    }
    return low > 0 && x - t[low - 1] < t[low] - x ? low - 1 : low;
  }

  function valueAt(series, x) {
    const index = nearest(series.t, x);
    const allowed = isFleet ? 0.5 : 3;
    return Math.abs(series.t[index] - x) <= allowed ? series.v[index] : null;
  }

  // --- One plot: shared axes, crosshair, zoom and keyboard --------------------------------

  class Plot {
    constructor(group, height, label) {
      this.group = group;
      this.height = height;
      this.svg = shape("svg", {
        class: "plot", tabindex: "0", role: "slider", "aria-label": label,
        "aria-valuemin": group.domain[0], "aria-valuemax": group.domain[1],
      });
      this.listen();
    }

    get full() {
      return this.height + MARGIN.top + MARGIN.bottom;
    }

    x(value) {
      const [low, high] = this.group.view;
      return MARGIN.left + ((value - low) / (high - low)) * this.inner;
    }

    /** Clear the drawing and add what every plot has: the time axis and a clip area. */
    begin(width) {
      this.inner = Math.max(width - MARGIN.left - MARGIN.right, 50);
      this.svg.replaceChildren();
      this.svg.setAttribute("width", width);
      this.svg.setAttribute("height", this.full);
      const id = `clip-${Plot.count++}`;
      const clip = shape("clipPath", { id });
      const pad = isFleet ? 6 : 0; // room for the dots at both ends
      clip.append(shape("rect", {
        x: MARGIN.left - pad, y: 0, width: this.inner + 2 * pad, height: this.full,
      }));
      this.svg.append(clip);
      const bottom = MARGIN.top + this.height;
      for (const tick of xTicks(this.group.view, this.inner)) {
        const x = this.x(tick);
        this.svg.append(shape("line", { class: "tick", x1: x, x2: x, y1: bottom, y2: bottom + 4 }));
        this.svg.append(shape("text", {
          class: "axis", x, y: bottom + 16, "text-anchor": x > MARGIN.left + this.inner - 14 ? "end" : "middle",
        }, isFleet ? String(tick) : clock(tick)));
      }
      this.marks = shape("g", { "clip-path": `url(#${id})` });
      this.svg.append(this.marks);
    }

    end() {
      this.svg.append(shape("line", {
        class: "baseline", x1: MARGIN.left, x2: MARGIN.left + this.inner,
        y1: MARGIN.top + this.height, y2: MARGIN.top + this.height,
      }));
      this.brush = shape("rect", { class: "brush", y: MARGIN.top, height: this.height, width: 0 });
      this.cross = shape("line", { class: "cross", y1: MARGIN.top, y2: MARGIN.top + this.height });
      this.dots = shape("g");
      this.svg.append(this.brush, this.cross, this.dots);
      this.moveCursor(this.group.cursor);
    }

    moveCursor(x) {
      const [low, high] = this.group.view;
      const visible = x !== null && x >= low && x <= high;
      this.cross.classList.toggle("on", visible);
      this.dots.replaceChildren();
      if (visible) {
        this.cross.setAttribute("x1", this.x(x));
        this.cross.setAttribute("x2", this.x(x));
      }
      return visible;
    }

    pointer(event) {
      const [low, high] = this.group.view;
      const offset = event.clientX - this.svg.getBoundingClientRect().left - MARGIN.left;
      const x = clamp(low + (offset / this.inner) * (high - low), low, high);
      return isFleet ? Math.round(x) : x;
    }

    listen() {
      let start = null;
      const finish = (event) => {
        if (start !== null && Math.abs(event.clientX - start.pixel) > 8) {
          this.group.zoom([start.x, this.pointer(event)].sort((a, b) => a - b));
        }
        start = null;
        this.brush.setAttribute("width", 0);
      };
      this.svg.addEventListener("pointerdown", (event) => {
        this.group.setCursor(this.pointer(event));
        // On a touch screen dragging scrolls the page, so zooming by dragging is for a mouse.
        if (event.pointerType === "mouse" && event.button === 0 && !isFleet) {
          start = { x: this.pointer(event), pixel: event.clientX };
          this.svg.setPointerCapture(event.pointerId);
        }
      });
      this.svg.addEventListener("pointermove", (event) => {
        const x = this.pointer(event);
        this.group.setCursor(x);
        if (start !== null) {
          const [a, b] = [this.x(start.x), this.x(x)].sort((p, q) => p - q);
          this.brush.setAttribute("x", a);
          this.brush.setAttribute("width", b - a);
        }
      });
      this.svg.addEventListener("pointerup", finish);
      this.svg.addEventListener("pointercancel", () => {
        start = null;
        this.brush.setAttribute("width", 0);
      });
      this.svg.addEventListener("pointerleave", (event) => {
        if (event.pointerType === "mouse" && start === null) this.group.setCursor(null);
      });
      this.svg.addEventListener("keydown", (event) => {
        const [low, high] = this.group.view;
        const step = isFleet ? 1 : (high - low) / (event.shiftKey ? 20 : 200);
        const now = this.group.cursor ?? low;
        const next = {
          ArrowRight: now + step, ArrowLeft: now - step, Home: low, End: high,
        }[event.key];
        if (next !== undefined) {
          event.preventDefault();
          this.group.setCursor(clamp(next, low, high));
        } else if (event.key === "Escape") {
          this.group.zoom(this.group.domain);
        }
      });
    }
  }
  Plot.count = 0;

  // --- Line chart -------------------------------------------------------------------------

  class LineChart extends Plot {
    constructor(group, spec) {
      super(group, PLOT_HEIGHT, spec.title);
      this.spec = spec;
      [this.low, this.high, this.limits] = LineChart.range(spec);
      this.readouts = [];
      const legend = element("ul", { class: "legend" });
      spec.series.forEach((series, i) => {
        const value = element("span", { class: "value" });
        const item = element("li");
        if (spec.series.length > 1) item.append(element("span", { class: `key s${i + 1}` }), series.name, " ");
        item.append(value);
        legend.append(item);
        this.readouts.push(value);
      });
      const title = element("strong");
      title.textContent = spec.title;
      const unit = element("span", { class: "unit" });
      unit.textContent = spec.unit;
      this.root = element("figure", {}, element("figcaption", {}, title, unit, legend), this.svg, this.table());
    }

    /** The first limit is always in view. The next ones only once the data gets past the last. */
    static range(spec) {
      const values = spec.series.flatMap((s) => s.v).filter((v) => v !== null);
      let low = Math.min(...values);
      let high = Math.max(...values);
      const limits = [];
      if (spec.limits.length) {
        const middle = [...values].sort((a, b) => a - b)[values.length >> 1];
        const upward = middle <= spec.limits[0].value;
        let passed = true;
        for (const limit of spec.limits) {
          if (!passed) break;
          limits.push(limit);
          passed = upward ? high > limit.value : low < limit.value;
        }
        low = Math.min(low, ...limits.map((l) => l.value));
        high = Math.max(high, ...limits.map((l) => l.value));
      }
      const room = (high - low || Math.abs(high) || 1) * 0.08;
      return [low >= 0 && low < 3 * room ? 0 : low - room, high + room, limits];
    }

    y(value) {
      return MARGIN.top + (1 - (value - this.low) / (this.high - this.low)) * this.height;
    }

    draw(width) {
      this.begin(width);
      const right = MARGIN.left + this.inner;
      for (const tick of ticks(this.low, this.high, 3)) {
        const y = this.y(tick);
        this.svg.insertBefore(shape("line", { class: "grid", x1: MARGIN.left, x2: right, y1: y, y2: y }), this.marks);
        this.svg.append(shape("text", { class: "axis", x: MARGIN.left - 6, y: y + 4, "text-anchor": "end" }, String(tick)));
      }
      for (const lane of this.group.lanes) {
        if (!this.spec.checks.includes(lane.check)) continue;
        for (const bar of lane.bars) {
          this.marks.append(shape("rect", {
            class: `shade ${lane.style}`, x: this.x(bar.start), y: MARGIN.top,
            width: Math.max(this.x(bar.end) - this.x(bar.start), 2), height: this.height,
          }));
        }
      }
      for (const limit of this.limits) {
        const y = this.y(limit.value);
        this.marks.append(shape("line", { class: "limit", x1: MARGIN.left, x2: right, y1: y, y2: y }));
      }
      this.spec.series.forEach((series, i) => {
        this.marks.append(shape("path", { class: `line s${i + 1}`, d: this.path(series) }));
        if (isFleet) {
          series.t.forEach((t, k) => this.marks.append(shape("circle", {
            class: `dot s${i + 1}`, cx: this.x(t), cy: this.y(series.v[k]), r: 4,
          })));
        }
      });
      const heights = this.limits.map((limit) => this.y(limit.value));
      this.limits.forEach((limit, i) => {
        const y = heights[i];
        // The name goes above its line, or below if another line is too close.
        const crowded = heights.some((other) => other < y && y - other < 18);
        this.svg.append(shape("text", {
          class: "limit-name", x: right - 4, y: crowded ? y + 13 : y - 5, "text-anchor": "end",
        }, `${limit.name} ${Number(number(limit.value))}`));
      });
      this.end();
    }

    path(series) {
      const [low, high] = this.group.view;
      const first = Math.max(0, nearest(series.t, low) - 2);
      const last = Math.min(series.t.length - 1, nearest(series.t, high) + 2);
      let d = "";
      let pen = "M";
      for (let i = first; i <= last; i++) {
        if (series.v[i] === null) {
          pen = "M";
          continue;
        }
        d += `${pen}${this.x(series.t[i]).toFixed(1)} ${this.y(series.v[i]).toFixed(1)}`;
        pen = "L";
      }
      return d;
    }

    moveCursor(x) {
      const visible = super.moveCursor(x);
      const spoken = [];
      this.spec.series.forEach((series, i) => {
        const value = visible ? valueAt(series, x) : null;
        this.readouts[i].textContent = visible ? quantity(value, this.spec.unit) : "";
        if (!visible) return;
        spoken.push(`${series.name} ${quantity(value, this.spec.unit)}`);
        if (value !== null) {
          this.dots.append(shape("circle", { class: `dot s${i + 1}`, cx: this.x(x), cy: this.y(value), r: 4 }));
        }
      });
      this.svg.setAttribute("aria-valuenow", (x ?? this.group.view[0]).toFixed(1));
      this.svg.setAttribute("aria-valuetext", visible ? `${position(x)}: ${spoken.join(", ")}` : "No position selected");
      return visible;
    }

    /** The same data as a table, built when it is opened. */
    table() {
      const details = element("details", {}, element("summary", {}, "Values as a table"));
      details.addEventListener("toggle", () => {
        if (!details.open || details.children.length > 1) return;
        const { series, unit, title, limits } = this.spec;
        const head = element("tr", {}, element("th", { scope: "col" }, isFleet ? "Flight" : "Time"));
        for (const s of series) head.append(element("th", { scope: "col" }, s.name));
        const body = element("tbody");
        const [low, high] = this.group.domain;
        const rows = isFleet ? high - low + 1 : 41;
        for (let i = 0; i < rows; i++) {
          const x = low + ((high - low) * i) / (rows - 1);
          const row = element("tr", {}, element("th", { scope: "row" }, isFleet ? String(x) : clock(x)));
          for (const s of series) row.append(element("td", {}, quantity(valueAt(s, x), unit)));
          body.append(row);
        }
        const names = limits.map((l) => `${l.name}: ${quantity(l.value, unit)}`).join(", ");
        details.append(element(
          "div", { class: "table tall", tabindex: "0", role: "region", "aria-label": `${title}, values` },
          element("table", {}, element("caption", {}, names || title), element("thead", {}, head), body),
        ));
      });
      return details;
    }
  }

  // --- Timeline ---------------------------------------------------------------------------

  const ICONS = { critical: "M4 1h5l3 3v5l-3 3H4L1 9V4z", warning: "M6.5 1 12 12H1z" };

  class Timeline extends Plot {
    constructor(group) {
      super(group, group.lanes.length * LANE_HEIGHT, "Flight timeline");
      this.root = element("figure", { class: "timeline" }, element("figcaption", {}, element("strong", {}, "Timeline")), this.svg);
    }

    draw(width) {
      this.begin(width);
      this.group.lanes.forEach((lane, i) => {
        const top = MARGIN.top + i * LANE_HEIGHT;
        const icon = ICONS[lane.style];
        if (icon) this.svg.append(shape("path", { class: `icon ${lane.style}`, d: icon, transform: `translate(${MARGIN.left} ${top + 1})` }));
        const severity = icon ? `, ${lane.style}` : "";
        this.svg.append(shape("text", { class: "lane", x: MARGIN.left + (icon ? 18 : 0), y: top + 12 }, lane.name + severity));
        for (const bar of lane.bars) {
          const x = this.x(bar.start);
          const size = Math.max(this.x(bar.end) - x - 2, 3);
          this.marks.append(shape("rect", { class: `bar ${lane.style}`, x, y: top + 17, width: size, height: 14, rx: 3 }));
          if (lane.style === "mode" && size > bar.label.length * 7 + 10) {
            this.marks.append(shape("text", { class: "bar-name", x: Math.max(x, MARGIN.left) + 5, y: top + 28 }, bar.label));
          }
        }
      });
      this.end();
    }

    moveCursor(x) {
      const visible = super.moveCursor(x);
      const now = visible
        ? this.group.lanes.flatMap((l) => l.bars.filter((b) => b.start <= x && x <= b.end).map((b) => b.label))
        : [];
      this.group.showStatus(visible ? `${position(x)}  ${[...new Set(now)].join(", ")}` : "");
      this.svg.setAttribute("aria-valuenow", (x ?? this.group.view[0]).toFixed(1));
      this.svg.setAttribute("aria-valuetext", visible ? `${position(x)}: ${now.join(", ")}` : "No position selected");
      return visible;
    }
  }

  // --- A group shares one time axis -------------------------------------------------------

  class Group {
    constructor(root, spec) {
      this.root = root;
      this.domain = spec.domain;
      this.view = spec.domain;
      this.lanes = spec.lanes;
      this.cursor = null;
      this.status = element("output", { "aria-live": "off" });
      this.reset = element("button", { type: "button", hidden: "" }, "Show the whole flight");
      this.reset.addEventListener("click", () => this.zoom(this.domain));
      this.plots = spec.charts.map((chart) => new LineChart(this, chart));
      if (spec.lanes.length) {
        this.plots.unshift(new Timeline(this));
        root.append(element("div", { class: "toolbar" }, this.status, this.reset));
      }
      const area = element("div", { class: isFleet ? "grid" : "stack" }, ...this.plots.map((p) => p.root));
      root.append(area);
      root.hidden = false;
      let width = 0;
      new ResizeObserver(() => {
        const next = this.width();
        if (next !== width) {
          width = next;
          this.draw();
        }
      }).observe(area);
    }

    /** Room for a drawing inside the padding of its figure. */
    width() {
      const figure = this.plots[0]?.root;
      if (!figure) return 0;
      const { paddingLeft, paddingRight } = getComputedStyle(figure);
      return figure.clientWidth - parseFloat(paddingLeft) - parseFloat(paddingRight);
    }

    draw() {
      const width = this.width();
      if (width > 0) for (const plot of this.plots) plot.draw(width);
    }

    setCursor(x) {
      this.cursor = x;
      for (const plot of this.plots) plot.moveCursor(x);
    }

    showStatus(text) {
      this.status.textContent = text || "No moment selected";
    }

    zoom([low, high]) {
      if (high - low < 2) return;
      this.view = [Math.max(low, this.domain[0]), Math.min(high, this.domain[1])];
      this.reset.hidden = this.view[0] === this.domain[0] && this.view[1] === this.domain[1];
      this.draw();
    }
  }

  const groups = new Map();
  for (const spec of data.groups) {
    const root = document.querySelector(`[data-group="${spec.id}"]`);
    if (spec.charts.length || spec.lanes.length) groups.set(spec.id, new Group(root, spec));
  }

  for (const button of document.querySelectorAll("button.show")) {
    const group = groups.get("flight");
    if (!group) break;
    button.hidden = false;
    button.addEventListener("click", () => {
      const start = Number(button.dataset.start);
      const end = Number(button.dataset.end);
      const margin = Math.max(5, (end - start) * 0.3);
      group.zoom([start - margin, end + margin]);
      group.setCursor(start);
      const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
      group.root.scrollIntoView({ behavior: calm ? "auto" : "smooth" });
    });
  }
})();
