// All numbers are from the WACV 2027 paper and supplement: Tables 9-11 (Dice) and Fig. 5 (weights).
const CENTERS = ["C4", "C5", "LGG", "GBM", "NACT", "I-SPY1", "Duke", "I-SPY2"];
const FULL = { v: [76.1, 79.1, 61.6, 83.2, 72.1, 70.6, 59.4, 75.4], sd: [.5, .3, .4, .2, .5, .2, .5, .6], avg: [75.0, 69.4] };
const DICE = {
  50: { tavo: { v: [75.4, 82.6, 59.2, 84.0, 68.5, 69.6, 62.8, 76.6], sd: [.3, .2, .4, .1, .4, .5, .2, .5], avg: [75.3, 69.4] },
        rand: { v: [74.8, 81.6, 57.1, 83.6, 67.4, 67.6, 59.5, 75.5], sd: [.3, .5, .4, .2, 1.2, .6, .3, .4], avg: [74.3, 67.5] } },
  150: { tavo: { v: [79.9, 83.0, 63.7, 84.9, 72.9, 71.2, 64.2, 77.3], sd: [.6, .5, .9, .1, .3, .2, .5, .1], avg: [77.9, 71.4] },
         rand: { v: [75.9, 82.4, 60.9, 83.4, 67.8, 69.2, 63.5, 76.3], sd: [1.1, .8, .6, .3, .5, .6, .3, .8], avg: [75.6, 69.2] } },
  250: { tavo: { v: [79.0, 83.2, 63.1, 84.8, 75.6, 76.5, 67.5, 74.9], sd: [.3, .2, .9, .1, .5, .3, .4, .4], avg: [77.5, 73.7] },
         rand: { v: [76.8, 82.7, 60.7, 84.5, 71.6, 70.9, 63.0, 72.4], sd: [1.4, .4, .7, .5, .5, .3, .2, .2], avg: [76.2, 69.5] } },
  500: { tavo: { v: [79.6, 83.1, 64.2, 85.2, 74.8, 76.8, 66.3, 76.9], sd: [1.0, .4, .9, .1, .6, .2, .5, .4], avg: [78.0, 73.7] },
         rand: { v: [75.6, 82.2, 61.8, 84.9, 71.9, 72.3, 62.9, 73.4], sd: [.5, .7, .2, .5, .1, .4, .6, .2], avg: [76.1, 70.1] } },
};
// average Dice on brain and breast for 50, 150, 250 and 500 cases
const BEST = [["TAVO", [75.3, 77.9, 77.5, 78.0], [69.4, 71.4, 73.7, 73.7]],
  ["Strongest of 8 rules", [74.8, 76.9, 77.1, 77.4], [69.1, 69.5, 72.8, 72.1], ["RDS", "GradMatch", "3 tied", "KCenter"], ["GradMatch", "KCenter", "LESS", "LESS"]],
  ["Strongest of 4 adaptation methods", [74.1, 76.9, 76.6, 76.6], [67.2, 69.2, 71.9, 72.5], ["DANN", "SE-ASA", "DANN", "ADVENT"], ["ADVENT", "SE-ASA", "DANN", "ADVENT"]]];
// name, best rank, worst rank, times first, times first or second (ties included)
const RANKS = [["TAVO", 1, 3, 23, 31], ["GradMatch", 1, 13, 2, 7], ["RDS", 1, 13, 5, 7], ["ORIENT", 1, 14, 4, 8], ["KCenter", 1, 14, 1, 2], ["LESS", 1, 14, 1, 3], ["ADVENT", 2, 13, 0, 4],
  ["CRAIG", 3, 12, 0, 0], ["SE-ASA", 1, 14, 2, 2], ["KMeans", 2, 14, 0, 1], ["DANN", 1, 14, 1, 2], ["Random", 3, 14, 0, 0], ["MMD", 2, 14, 0, 1], ["Diversity", 3, 14, 0, 0]];
const WEIGHTS = [["Rules that compare each case with the target"], ["RDS", .18, .02, .11, .34], ["LESS", 0, .17, .17, 0], ["ORIENT", 0, .22, .03, .02], ["GradMatch", .29, .11, .30, 0],
  ["Rules that look only at the outside pool"], ["CRAIG", 0, .05, 0, .01], ["KMeans", .45, .04, .08, .50], ["KCenter", .08, .38, .09, 0], ["Diversity", 0, .02, .22, .12]];
const ORANGE = "#e4570f", SILVER = "#b9c3cd";

const $ = id => document.getElementById(id);
const el = (n, c, text) => { const e = document.createElement(n); if (c) e.className = c; if (text != null) e.textContent = text; return e; };
const svgEl = (n, a = {}, text) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", n);
  for (const k in a) e.setAttribute(k, a[k]);
  if (text != null) e.textContent = text;
  return e;
};
const diff = (a, b) => Math.round((a - b) * 10) / 10;
const signed = x => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(1);
const ord = n => n + ({ 1: "st", 2: "nd", 3: "rd" }[n] || "th");

/* tooltip: lines are [text, key colour, is heading] */
const tip = $("tip");
function tips(node, lines) {
  const show = (x, y) => {
    tip.replaceChildren(...lines.map(([t, color, head]) => {
      const d = el("div", head ? "h" : "");
      if (color) { const i = el("i"); i.style.background = color; d.append(i); }
      d.append(t);
      return d;
    }));
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(innerWidth - r.width - 8, x + 14)) + "px";
    tip.style.top = (y - r.height - 12 < 8 ? y + 18 : y - r.height - 12) + "px";
  };
  node.addEventListener("pointermove", e => show(e.clientX, e.clientY));
  node.addEventListener("focus", () => { if (node.matches(":focus-visible")) { const b = node.getBoundingClientRect(); show(b.x + b.width / 2, b.y); } });
  for (const t of ["pointerleave", "blur"]) node.addEventListener(t, () => { tip.hidden = true; });
}

/* title: 37 x 33 = 1,221 dots, 150 of them kept */
{
  const C = 37, R = 33, svg = $("pool"), idx = [...Array(C * R).keys()];
  let s = 866;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  const on = new Map(idx.slice(0, 150).map((v, k) => [v, k]));
  svg.setAttribute("viewBox", `0 0 ${C * 10} ${R * 10}`);
  for (let i = 0; i < C * R; i++) {
    const c = svgEl("circle", { cx: i % C * 10 + 5, cy: Math.floor(i / C) * 10 + 5, r: 3.3 });
    if (on.has(i)) { c.setAttribute("class", "on"); c.style.animationDelay = 300 + on.get(i) * 7 + "ms"; }
    svg.append(c);
  }
}

/* gain chart */
let budget = 150;
function bar(x, w, y0, y1) { // rounded at the data end, square at zero
  const r = Math.min(4, Math.abs(y1 - y0)), d = y1 < y0 ? 1 : -1;
  return `M${x} ${y0}V${y1 + d * r}Q${x} ${y1} ${x + r} ${y1}H${x + w - r}Q${x + w} ${y1} ${x + w} ${y1 + d * r}V${y0}Z`;
}
function drawGain() {
  const box = $("gain"), W = box.clientWidth, small = W < 620, H = small ? 300 : 380, L = small ? 26 : 40, T = 12, B = 58, lo = -6, hi = 9;
  const y = v => T + (hi - v) / (hi - lo) * (H - T - B), gap = small ? 10 : 36, band = (W - L - gap) / 8, bw = Math.min(24, band * .38), D = DICE[budget];
  const svg = svgEl("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": `Dice gain over the full pool at eight centers with ${budget} outside cases` });
  const marks = svgEl("g");
  CENTERS.forEach((c, i) => {
    const x = L + i * band + (i > 3 ? gap : 0), m = x + band / 2, g = svgEl("g", { class: "c", tabindex: 0, role: "img" });
    const tv = diff(D.tavo.v[i], FULL.v[i]), rv = diff(D.rand.v[i], FULL.v[i]);
    g.setAttribute("aria-label", `${c}: TAVO ${signed(tv)}, random ${signed(rv)}`);
    g.append(svgEl("rect", { class: "hit", x: x + 1, y: T, width: band - 2, height: H - T - 30, rx: 4 }));
    if (rv) g.append(svgEl("path", { d: bar(m - bw - 1, bw, y(0), y(rv)), fill: SILVER }));
    if (tv) g.append(svgEl("path", { d: bar(m + 1, bw, y(0), y(tv)), fill: ORANGE }));
    g.append(svgEl("text", { class: "val", x: tv < 0 ? m + 3 : m + 1 + bw / 2, y: tv >= 0 ? y(tv) - 7 : y(tv) + 17, "text-anchor": tv < 0 ? "start" : "middle" }, signed(tv)));
    g.append(svgEl("text", { class: "cat", x: m, y: H - 34, "text-anchor": "middle" }, c));
    tips(g, [[`${c}, ${budget} cases`, null, 1], [`TAVO ${D.tavo.v[i].toFixed(1)} (${signed(tv)})`, ORANGE], [`Random ${D.rand.v[i].toFixed(1)} (${signed(rv)})`, SILVER], [`Full pool ${FULL.v[i].toFixed(1)}`, "#fff"]]);
    marks.append(g);
  });
  for (const t of [-4, 0, 4, 8]) {
    svg.append(svgEl("line", { x1: L, x2: W, y1: y(t), y2: y(t), stroke: "#dde4eb" }));
    svg.append(svgEl("text", { x: L - 8, y: y(t) + 5, "text-anchor": "end" }, t ? signed(t).replace(".0", "") : "0"));
  }
  svg.append(marks, svgEl("line", { x1: L, x2: W, y1: y(0), y2: y(0), stroke: "#46566a" }));
  [["Brain (BraTS 2021)", 0], ["Breast (MAMA-MIA)", 4]].forEach(([t, k]) => {
    const x = L + k * band + (k ? gap : 0);
    svg.append(svgEl("line", { x1: x + 6, x2: x + 4 * band - 6, y1: H - 24, y2: H - 24, stroke: SILVER }));
    svg.append(svgEl("text", { x: x + 2 * band, y: H - 6, "text-anchor": "middle" }, t));
  });
  box.replaceChildren(svg);

  const wins = CENTERS.filter((_, i) => diff(D.tavo.v[i], FULL.v[i]) > 0).length;
  $("gain-note").textContent = `TAVO is above the full pool at ${wins} of 8 centers. Average gain: ${signed(diff(D.tavo.avg[0], FULL.avg[0]))} on brain, ${signed(diff(D.tavo.avg[1], FULL.avg[1]))} on breast.`;
  const row = (n, d, cls) => {
    const tr = el("tr", cls), h = el("th", "", n);
    h.scope = "row";
    tr.append(h);
    d.v.forEach((v, i) => { tr.append(el("td", "", `${v.toFixed(1)} ± ${d.sd[i].toFixed(1)}`)); if (i == 3) tr.append(el("td", "", d.avg[0].toFixed(1))); });
    tr.append(el("td", "", d.avg[1].toFixed(1)));
    return tr;
  };
  const head = el("tr");
  ["", ...CENTERS.slice(0, 4), "Brain avg.", ...CENTERS.slice(4), "Breast avg."].forEach(t => { const h = el("th", "", t); h.scope = "col"; head.append(h); });
  $("gain-table").replaceChildren(head, row("TAVO", D.tavo, "t"), row("Random", D.rand), row("Full pool", FULL));
}
for (const b of Object.keys(DICE)) {
  const l = el("label"), i = el("input");
  i.type = "radio"; i.name = "budget"; i.value = b; i.checked = b == budget;
  i.addEventListener("change", () => { budget = +b; drawGain(); });
  l.append(i, el("span", "", b));
  $("budgets").append(l);
}
drawGain();
let lastW = $("gain").clientWidth;
new ResizeObserver(() => { const w = $("gain").clientWidth; if (w != lastW) { lastW = w; drawGain(); } }).observe($("gain"));

/* TAVO against the strongest methods */
{
  const t = $("best"), r1 = el("tr"), r2 = el("tr");
  r1.append(el("td"));
  for (const n of ["Brain (BraTS 2021)", "Breast (MAMA-MIA)"]) { const h = el("th", "grp", n); h.colSpan = 4; h.scope = "colgroup"; r1.append(h); }
  const first = el("th", "", "Outside cases"); first.scope = "col"; r2.append(first);
  for (let k = 0; k < 2; k++) for (const b of Object.keys(DICE)) { const h = el("th", "", b); h.scope = "col"; r2.append(h); }
  t.append(r1, r2);
  for (const [n, a, b, na = [], nb = []] of BEST) {
    const tr = el("tr", n == "TAVO" ? "t" : ""), h = el("th", "", n);
    h.scope = "row";
    tr.append(h);
    const names = [...na, ...nb];
    [...a, ...b].forEach((v, i) => { const d = el("td", "", v.toFixed(1)); if (names[i]) d.append(el("small", "", names[i])); tr.append(d); });
    t.append(tr);
  }
}

/* rank ranges */
{
  const box = $("ranks"), h = el("div", "rk h"), t = el("div", "tr");
  for (const c of [1, 3, 12, 14]) { const s = el("span", "r" + c, ord(c)); s.style.gridColumn = c; s.style.gridRow = 1; t.append(s); }
  h.append(el("span"), t, el("span", "n", "First"), el("span", "n", "Top 2"));
  box.append(h);
  for (const [n, b, w, f, f2] of RANKS) {
    const r = el("div", n == "TAVO" ? "rk t" : "rk"), tr = el("div", "tr"), i = el("i");
    i.style.gridColumn = `${b} / ${w + 1}`;
    tr.append(i);
    r.tabIndex = 0;
    r.setAttribute("role", "img");
    r.setAttribute("aria-label", `${n}: best rank ${b}, worst rank ${w}, first in ${f} of 32 settings, first or second in ${f2}`);
    r.append(el("span", "", n), tr, el("span", "n", f), el("span", "n", f2));
    tips(r, [[n, null, 1], [`Best ${ord(b)}, worst ${ord(w)}`], [`First in ${f} of 32 settings`], [`First or second in ${f2}`]]);
    box.append(r);
  }
}

/* learned weights */
{
  const C = CENTERS.slice(0, 4), th = el("thead"), hr = el("tr"), tb = el("tbody");
  ["", ...C].forEach(c => { const e = el("th", "", c); e.scope = "col"; hr.append(e); });
  th.append(hr);
  const rows = WEIGHTS.filter(r => r.length > 1), max = C.map((_, j) => Math.max(...rows.map(r => r[j + 1])));
  for (const [name, ...v] of WEIGHTS) {
    const tr = el("tr", v.length ? "" : "g"), h = el("th", "", name);
    if (v.length) h.scope = "row"; else { h.scope = "colgroup"; h.colSpan = 5; }
    tr.append(h);
    v.forEach((x, j) => {
      const d = el("td", x == max[j] ? "m" : "", x ? x.toFixed(2) : "0");
      d.style.background = `color-mix(in oklab, #2669a1 ${Math.round(x / .5 * 100)}%, #f1f6fb)`;
      if (x > .4) d.style.color = "#fff";
      tr.append(d);
    });
    tb.append(tr);
  }
  $("weights").append(th, tb);
}

$("copy").addEventListener("click", async e => {
  const b = e.currentTarget;
  try { await navigator.clipboard.writeText($("bib").textContent); b.textContent = "Copied"; }
  catch { getSelection().selectAllChildren($("bib")); b.textContent = "Press Ctrl+C"; }
  setTimeout(() => { b.textContent = "Copy BibTeX"; }, 1800);
});
