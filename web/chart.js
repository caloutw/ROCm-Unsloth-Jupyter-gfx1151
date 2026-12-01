/* 極簡 SVG 折線圖 (不依賴外部套件，容器離線也能用) */
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    return n;
  };
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  function niceTicks(min, max, count) {
    if (min === max) { const d = Math.abs(min) * 0.1 || 1; min -= d; max += d; }
    const span = max - min;
    const step0 = span / Math.max(1, count);
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const norm = step0 / mag;
    const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
    const lo = Math.floor(min / step) * step, hi = Math.ceil(max / step) * step;
    const ticks = [];
    for (let v = lo; v <= hi + step * 1e-6; v += step) ticks.push(+v.toPrecision(12));
    return { lo, hi, ticks };
  }

  /**
   * series: [{name, points:[{x,y}], color, width, dash, opacity}]
   * opts: {fmt: v=>string, xLabel}
   */
  function draw(container, series, opts = {}) {
    container.innerHTML = "";
    const fmt = opts.fmt || ((v) => (Math.abs(v) >= 100 ? v.toFixed(0) : +v.toPrecision(3) + ""));
    const all = series.flatMap((s) => s.points).filter((p) => Number.isFinite(p.y));
    if (!all.length) {
      const e = document.createElement("div");
      e.className = "empty";
      e.textContent = opts.empty || "尚無資料";
      container.appendChild(e);
      return;
    }
    const W = container.clientWidth || 400, H = container.clientHeight || 200;
    const m = { l: 52, r: 10, t: 18, b: 24 };
    const xs = all.map((p) => p.x), ys = all.map((p) => p.y);
    let xMin = Math.min(...xs), xMax = Math.max(...xs);
    if (opts.xMax && opts.xMax > xMax) xMax = opts.xMax;
    if (xMin === xMax) xMax = xMin + 1;
    let yMin = Math.min(...ys), yMax = Math.max(...ys);
    if (opts.zero) yMin = Math.min(0, yMin);
    const yt = niceTicks(yMin, yMax, 4);
    const xt = niceTicks(xMin, xMax, Math.max(2, Math.floor(W / 90)));
    const X = (v) => m.l + ((v - xMin) / (xMax - xMin)) * (W - m.l - m.r);
    const Y = (v) => m.t + (1 - (v - yt.lo) / (yt.hi - yt.lo)) * (H - m.t - m.b);

    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": opts.label || "" });
    const grid = css("--grid"), muted = css("--muted");
    for (const t of yt.ticks) {
      const y = Y(t);
      svg.appendChild(el("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, stroke: grid, "stroke-width": 1 }));
      const lab = el("text", { x: m.l - 6, y: y + 4, "text-anchor": "end", "font-size": 10.5, fill: muted });
      lab.textContent = fmt(t);
      svg.appendChild(lab);
    }
    for (const t of xt.ticks) {
      if (t < xMin - 1e-9 || t > xMax + 1e-9 || !Number.isInteger(t)) continue;
      const lab = el("text", { x: X(t), y: H - 6, "text-anchor": "middle", "font-size": 10.5, fill: muted });
      lab.textContent = t;
      svg.appendChild(lab);
    }
    for (const s of series) {
      const pts = s.points.filter((p) => Number.isFinite(p.y));
      if (!pts.length) continue;
      const d = pts.map((p, i) => (i ? "L" : "M") + X(p.x).toFixed(1) + " " + Y(p.y).toFixed(1)).join("");
      svg.appendChild(el("path", {
        d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-linejoin": "round",
        "stroke-linecap": "round", "stroke-dasharray": s.dash || "", opacity: s.opacity ?? 1,
      }));
      if (pts.length === 1) svg.appendChild(el("circle", { cx: X(pts[0].x), cy: Y(pts[0].y), r: 3, fill: s.color }));
    }
    // hover
    const cross = el("line", { y1: m.t, y2: H - m.b, stroke: muted, "stroke-width": 1, opacity: 0 });
    svg.appendChild(cross);
    const dots = series.map((s) => {
      const c = el("circle", { r: 3.5, fill: s.color, stroke: css("--surface"), "stroke-width": 1.5, opacity: 0 });
      svg.appendChild(c);
      return c;
    });
    const tip = document.createElement("div");
    tip.className = "tip"; tip.hidden = true;
    const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
    svg.appendChild(hit);
    hit.addEventListener("pointermove", (ev) => {
      const r = svg.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * W;
      const xv = xMin + ((px - m.l) / (W - m.l - m.r)) * (xMax - xMin);
      const lines = [];
      let cx = null, topY = H;
      series.forEach((s, i) => {
        const pts = s.points.filter((p) => Number.isFinite(p.y));
        if (!pts.length) { dots[i].setAttribute("opacity", 0); return; }
        let best = pts[0];
        for (const p of pts) if (Math.abs(p.x - xv) < Math.abs(best.x - xv)) best = p;
        dots[i].setAttribute("cx", X(best.x)); dots[i].setAttribute("cy", Y(best.y)); dots[i].setAttribute("opacity", 1);
        if (cx === null) cx = X(best.x);
        topY = Math.min(topY, Y(best.y));
        lines.push(`${series.length > 1 ? s.name + " " : ""}step ${best.x}：${(opts.tipFmt || fmt)(best.y)}`);
      });
      cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("opacity", .4);
      tip.hidden = false;
      tip.textContent = lines.join("  ·  ");
      tip.style.left = Math.min(Math.max((cx / W) * 100, 15), 85) + "%";
      tip.style.top = (topY / H) * 100 + "%";
    });
    hit.addEventListener("pointerleave", () => {
      tip.hidden = true; cross.setAttribute("opacity", 0); dots.forEach((d) => d.setAttribute("opacity", 0));
    });
    container.appendChild(svg);
    container.appendChild(tip);
    const named = series.filter((s) => s.name && s.points.length);
    if (named.length > 1) {
      const lg = document.createElement("div");
      lg.className = "legend";
      for (const s of named) {
        const span = document.createElement("span");
        const i = document.createElement("i");
        i.style.background = s.color; i.style.opacity = s.opacity ?? 1;
        span.append(i, s.name);
        lg.appendChild(span);
      }
      container.appendChild(lg);
    }
  }
  window.MiniChart = { draw };
})();
