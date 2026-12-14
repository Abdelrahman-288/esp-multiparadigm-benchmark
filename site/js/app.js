(function () {
  "use strict";
  var D = window.ESP;
  if (!D) {
    document.querySelector("main").insertAdjacentHTML("afterbegin",
      '<p class="wrap">Data file not found. Run <code>python scripts/build_site_data.py</code>.</p>');
    return;
  }
  var U = D.upstream;
  var C = D.continual;

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function f3(x) { return x == null || x === "" ? "–" : Number(x).toFixed(3); }
  function txt(x) { return typeof x === "number" ? f3(x) : esc(x == null ? "–" : x); }
  function pct(x) { return x == null ? "–" : (100 * x).toFixed(1) + " %"; }
  function pm(m, sd) { return m == null ? "–" : f3(m) + (sd == null ? "" : ' <span class="muted">± ' + f3(sd) + "</span>"); }
  function verdictHTML(v) {
    if (v === "better") return '<span class="better">better</span>';
    if (v === "worse") return '<span class="worse">worse</span>';
    if (v === "reference") return '<span class="muted">reference</span>';
    return '<span class="muted">not distinguishable</span>';
  }
  function fidLabel(f) {
    return { FAITHFUL: "faithful", ADAPTED: "adapted", "INSPIRED-BY": "inspired by" }[f] || esc(f);
  }
  function bar(v, max) {
    var w = v == null || !max ? 0 : Math.max(0, Math.min(100, (v / max) * 100));
    return '<span class="meter"><span class="bar"><i style="width:' + w.toFixed(1) + '%"></i></span></span>';
  }
  function byMax(rows, key) {
    return rows.reduce(function (m, r) { return r[key] != null && r[key] > m ? r[key] : m; }, 0);
  }

  // ---------- Paradigm cards and data stats ----------
  var clsBest = U.classical.slice().sort(function (a, b) { return b.macro_f1 - a.macro_f1; })[0];
  var trBest = U.transformers.slice().sort(function (a, b) { return b.macro_f1 - a.macro_f1; })[0];
  var fsBest = U.fewshot_study.filter(function (r) { return r.setting === "5-shot" && /Few-shot model/.test(r.model); })[0];
  var intBest = U.integrated.filter(function (r) { return /iCaRL/.test(r.method); })[0];
  var cards = [
    ["01", "Classical ML", clsBest.macro_f1, "Random Forest and XGBoost on the 7 provided features. " + clsBest.model + ", " + clsBest.features + ", leave-one-pump-out.", "#classical"],
    ["02", "Transformers", trBest.macro_f1, trBest.model + ", encoder-only Transformer on the full spectrum, leave-one-pump-out. Over-fits the 10 training pumps.", "#transformers"],
    ["03", "Few-shot learning", fsBest ? fsBest.macro_f1 : null, "Few-shot model with 5 labelled spectra per class of the new pump. A Random Forest given the same spectra scores 0.812.", "#fewshot"],
    ["04", "Continual learning", intBest ? intBest.macro_f1 : null, "iCaRL after three stages, 45 features, memory of 200 spectra. Finds 85 % of Misalignment on unseen pumps.", "#continual"]
  ];
  document.getElementById("paradigm-cards").innerHTML = cards.map(function (c) {
    return '<a class="pcard" href="' + c[4] + '"><span class="muted">' + c[0] + "</span><h3>" + esc(c[1]) +
      '</h3><b class="big">' + f3(c[2]) + '</b><span class="muted">macro-F1</span><p>' + esc(c[3]) + "</p></a>";
  }).join("");

  var ds = U.dataset;
  document.getElementById("data-stats").innerHTML = [
    [ds.n_samples.toLocaleString("en-US"), "vibration spectra, one labelled measurement each"],
    ["11", "physical pumps"],
    ["12,103", "bins per spectrum (order-normalised, 1X = bin 3003)"],
    ["68.6 : 1", "Normal (4,801) to Misalignment (70)"]
  ].map(function (s) { return '<div class="stat"><b>' + esc(s[0]) + "</b><span>" + esc(s[1]) + "</span></div>"; }).join("");

  document.getElementById("dataset-table").innerHTML =
    "<thead><tr><th>Class</th>" + ds.pumps.map(function (p) { return '<th class="num">Pump ' + p + "</th>"; }).join("") +
    '<th class="num">Total</th><th class="num">Share</th></tr></thead><tbody>' +
    ds.classes.map(function (c, i) {
      return "<tr><td>" + esc(c) + "</td>" + ds.counts[i].map(function (v) {
        return '<td class="num">' + (v === 0 ? '<span class="muted">0</span>' : v) + "</td>";
      }).join("") + '<td class="num"><strong>' + ds.class_totals[i].toLocaleString("en-US") + '</strong></td><td class="num">' +
        pct(ds.class_totals[i] / ds.n_samples) + "</td></tr>";
    }).join("") + "</tbody>";

  // ---------- Classical ML ----------
  document.getElementById("classical-table").innerHTML =
    "<thead><tr><th>Model</th><th>Feature set</th><th class=\"num\">Accuracy</th><th class=\"num\">Macro-F1</th><th class=\"num\">Balanced acc.</th><th class=\"num\">Normal FPR</th></tr></thead><tbody>" +
    U.classical.map(function (r) {
      var top = r === clsBest ? ' class="top"' : "";
      return "<tr" + top + "><td>" + esc(r.model) + "</td><td>" + esc(r.features) + '</td><td class="num">' + f3(r.accuracy) +
        '</td><td class="num">' + f3(r.macro_f1) + '</td><td class="num">' + f3(r.balanced_accuracy) + '</td><td class="num">' + f3(r.normal_fpr) + "</td></tr>";
    }).join("") + "</tbody>";

  // ---------- Transformers ----------
  document.getElementById("transformer-table").innerHTML =
    "<thead><tr><th>Model</th><th class=\"num\">Accuracy</th><th class=\"num\">Macro-F1</th><th class=\"num\">Balanced acc.</th><th class=\"num\">Normal FPR</th><th>Misalignment found</th></tr></thead><tbody>" +
    U.transformers.map(function (r) {
      return "<tr><td>" + esc(r.model) + '</td><td class="num">' + f3(r.accuracy) + '</td><td class="num">' + f3(r.macro_f1) +
        '</td><td class="num">' + f3(r.balanced_accuracy) + '</td><td class="num">' + f3(r.normal_fpr) + "</td><td>" + esc(r.misalignment) + "</td></tr>";
    }).join("") + "</tbody>";

  // ---------- Few-shot ----------
  document.getElementById("fewshot-study-table").innerHTML =
    "<thead><tr><th>Setting</th><th>Model</th><th class=\"num\">Macro-F1</th><th class=\"num\">Accuracy</th><th class=\"num\">Balanced acc.</th><th class=\"num\">False-alarm rate</th><th class=\"num\">Misalignment recall</th></tr></thead><tbody>" +
    U.fewshot_study.map(function (r) {
      return "<tr><td>" + esc(r.setting) + "</td><td>" + esc(r.model) + '</td><td class="num">' + f3(r.macro_f1) + '</td><td class="num">' +
        f3(r.accuracy) + '</td><td class="num">' + f3(r.balanced_accuracy) + '</td><td class="num">' + f3(r.false_alarm) + '</td><td class="num">' +
        f3(r.misalignment_recall) + "</td></tr>";
    }).join("") + "</tbody>";

  var fsSel = document.getElementById("fs-setting");
  var fsSettings = [];
  U.fewshot_tables.forEach(function (r) { if (fsSettings.indexOf(r.setting) < 0) fsSettings.push(r.setting); });
  fsSel.innerHTML = fsSettings.map(function (s) { return "<option>" + esc(s) + "</option>"; }).join("");
  function drawFewshot() {
    var s = fsSel.value;
    var rows = U.fewshot_tables.filter(function (r) { return r.setting === s; });
    var max = byMax(rows, "macro_f1");
    document.getElementById("fewshot-table").innerHTML =
      "<thead><tr><th>Model</th><th class=\"num\">Accuracy</th><th class=\"num\">Macro-F1</th><th class=\"num\">± sd (seeds)</th><th class=\"num\">Balanced acc.</th><th class=\"num\">Misalignment recall</th></tr></thead><tbody>" +
      rows.map(function (r) {
        return "<tr><td>" + esc(r.model) + '</td><td class="num">' + f3(r.accuracy) + '</td><td class="num">' + bar(r.macro_f1, max) + " " + f3(r.macro_f1) +
          '</td><td class="num">' + f3(r.sd) + '</td><td class="num">' + f3(r.balanced_accuracy) + '</td><td class="num">' + f3(r.misalignment_recall) + "</td></tr>";
      }).join("") + "</tbody>";
  }
  fsSel.addEventListener("change", drawFewshot);
  drawFewshot();

  // ---------- Continual: integrated benchmark ----------
  document.getElementById("integrated-table").innerHTML =
    "<thead><tr><th>Method</th><th>Family</th><th class=\"num\">Accuracy</th><th class=\"num\">Macro-F1</th><th class=\"num\">Balanced acc.</th><th class=\"num\">Misalign. recall</th><th class=\"num\">Rubbing recall</th></tr></thead><tbody>" +
    U.integrated.map(function (r) {
      return "<tr><td><code>" + esc(r.method) + "</code></td><td>" + esc(r.family) + '</td><td class="num">' + f3(r.accuracy) + '</td><td class="num">' +
        bar(r.macro_f1, 1) + " " + pm(r.macro_f1, r.macro_f1_sd) + '</td><td class="num">' + f3(r.balanced_accuracy) + '</td><td class="num">' +
        f3(r.misalignment_recall) + '</td><td class="num">' + f3(r.rubbing_recall) + "</td></tr>";
    }).join("") + "</tbody>";

  // ---------- Continual: 26-method leaderboard (ours) ----------
  document.getElementById("friedman-cl").textContent = C.friedman.S1_P3_26_methods.chi2.toFixed(1) +
    ", p = " + C.friedman.S1_P3_26_methods.p;

  var state = { key: "f1", desc: true, fidelity: "", onlyLearns: false, q: "" };
  var lb = C.leaderboard.slice();
  var table = document.getElementById("lb-table");

  function drawLeaderboard() {
    var rows = lb.filter(function (r) {
      if (state.fidelity && r.fidelity !== state.fidelity) return false;
      if (state.onlyLearns && !r.learns_all) return false;
      if (state.q && r.method.toLowerCase().indexOf(state.q) < 0) return false;
      return true;
    });
    rows.sort(function (a, b) {
      var x = a[state.key], y = b[state.key];
      if (state.key === "rank") { x = a.f1; y = b.f1; }
      if (state.key === "learns_all") { x = a.learns_all ? 1 : 0; y = b.learns_all ? 1 : 0; }
      if (typeof x === "string") return state.desc ? (y || "").localeCompare(x || "") : (x || "").localeCompare(y || "");
      if (x == null) return 1;
      if (y == null) return -1;
      return state.desc ? y - x : x - y;
    });
    table.querySelector("tbody").innerHTML = rows.map(function (r) {
      var rank = lb.indexOf(r) + 1;
      var flag = r.learns_all ? '<span class="badge">yes</span>' : '<span class="badge warn">no: never predicts a class</span>';
      return "<tr><td class=\"num\">" + rank + "</td><td><code>" + esc(r.method) + "</code></td><td>" + esc(r.family) + "</td><td>" + fidLabel(r.fidelity) +
        '</td><td class="num">' + pm(r.f1, r.f1_sd) + '</td><td class="num">' + f3(r.mis) + '</td><td class="num">' + f3(r.forgetting) +
        "</td><td>" + verdictHTML(r.vs_er) + "</td><td>" + flag + "</td></tr>";
    }).join("");
    table.querySelectorAll("th[data-key]").forEach(function (th) {
      var on = th.dataset.key === state.key;
      th.classList.toggle("sorted", on);
      th.classList.toggle("desc", on && state.desc);
      th.setAttribute("aria-sort", on ? (state.desc ? "descending" : "ascending") : "none");
    });
  }
  table.querySelectorAll("th[data-key]").forEach(function (th) {
    th.tabIndex = 0;
    function activate() {
      var k = th.dataset.key;
      if (state.key === k) state.desc = !state.desc;
      else { state.key = k; state.desc = k !== "method" && k !== "family" && k !== "fidelity"; }
      drawLeaderboard();
    }
    th.addEventListener("click", activate);
    th.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); activate(); } });
  });
  document.getElementById("lb-fidelity").addEventListener("change", function (e) { state.fidelity = e.target.value; drawLeaderboard(); });
  document.getElementById("lb-search").addEventListener("input", function (e) { state.q = e.target.value.trim().toLowerCase(); drawLeaderboard(); });
  document.getElementById("lb-only-learns").addEventListener("change", function (e) { state.onlyLearns = e.target.checked; drawLeaderboard(); });
  drawLeaderboard();

  // ---------- Continual: robustness ----------
  var RDESC = {
    "P1": "Random 5-fold split. LEAKY: the same pump is in training and test, so scores are inflated. Shown only to measure the leakage. Low power (no tests).",
    "P4": "Leave-3-pumps-out, five repeats. Too few blocks for significance tests (low power).",
    "P5_25pct": "Only 25 % of the training spectra: the low-data regime, on the same test pumps.",
    "S2-P2": "Class-order robustness: the mean over five class orders, on P2 folds. Low power.",
    "S3-P2": "Domain-incremental: pump groups arrive one after another (P2 folds). Low power.",
    "S3-P3": "Domain-incremental on the 11 leave-one-pump-out folds (pooled).",
    "S5-P3": "Online stream: one pass, batch 10, blurry class boundaries (pooled over 11 pumps).",
    "S1-P7_5shot": "Few-shot: five labelled spectra per class from the new pump are added. Shows the score after adaptation and the gain."
  };
  var settings = [];
  C.robustness.forEach(function (r) { if (settings.indexOf(r.setting) < 0) settings.push(r.setting); });
  var relSel = document.getElementById("rob-setting");
  relSel.innerHTML = settings.map(function (s) { return '<option value="' + esc(s) + '">' + esc(s) + "</option>"; }).join("");
  function drawRobust() {
    var s = relSel.value;
    document.getElementById("rob-desc").textContent = RDESC[s] || "";
    var rows = C.robustness.filter(function (r) { return r.setting === s; });
    var isFew = s.indexOf("P7") >= 0;
    document.getElementById("rob-table").innerHTML =
      "<thead><tr><th>Method</th><th>Fidelity</th><th class=\"num\">Macro-F1</th><th class=\"num\">Misalign. recall</th><th class=\"num\">Rubbing recall</th><th class=\"num\">Forgetting</th>" +
      (isFew ? '<th class="num">Before adaptation</th><th class="num">Gain</th>' : "") + '<th class="num">Runs</th></tr></thead><tbody>' +
      rows.map(function (r) {
        return "<tr><td><code>" + esc(r.method) + "</code></td><td>" + fidLabel(r.fidelity) + '</td><td class="num">' + esc(r.f1_txt || f3(r.f1)) +
          '</td><td class="num">' + txt(r.mis) + '</td><td class="num">' + txt(r.rub) + '</td><td class="num">' + f3(r.forg) + "</td>" +
          (isFew ? '<td class="num">' + esc(r.pre || "–") + '</td><td class="num">' + (r.gain == null ? "–" : "+" + f3(r.gain)) + "</td>" : "") +
          '<td class="num muted">' + esc(r.runs == null ? "–" : r.runs) + "</td></tr>";
      }).join("") + "</tbody>";
  }
  relSel.addEventListener("change", drawRobust);
  drawRobust();

  // ---------- Continual: memory size ----------
  var bufSel = document.getElementById("buf-method");
  var bufMethods = [];
  C.buffer.forEach(function (r) { if (bufMethods.indexOf(r.method) < 0) bufMethods.push(r.method); });
  bufSel.innerHTML = bufMethods.map(function (m) { return '<option value="' + esc(m) + '">' + esc(m) + "</option>"; }).join("");
  bufSel.value = bufMethods.indexOf("er") >= 0 ? "er" : bufMethods[0];
  function drawBuffer() {
    var m = bufSel.value;
    var rows = C.buffer.filter(function (r) { return r.method === m; }).sort(function (a, b) { return a.M - b.M; });
    var max = Math.max.apply(null, rows.map(function (r) { return r.f1; }).concat([0.01]));
    document.getElementById("buf-chart").innerHTML = rows.map(function (r) {
      return '<div class="row"><span>M = ' + esc(r.M) + '</span><span class="track"><i style="width:' +
        ((r.f1 / max) * 100).toFixed(1) + '%"></i></span><span class="val">' + f3(r.f1) + "</span></div>";
    }).join("") || '<p class="muted">No memory sweep for this method.</p>';
  }
  bufSel.addEventListener("change", drawBuffer);
  drawBuffer();

  // ---------- Continual: imbalance ----------
  var strategies = [], methods = [];
  C.imbalance.forEach(function (r) {
    if (strategies.indexOf(r.strategy) < 0) strategies.push(r.strategy);
    if (methods.indexOf(r.method) < 0) methods.push(r.method);
  });
  document.getElementById("imb-table").innerHTML =
    "<thead><tr><th>Method</th>" + strategies.map(function (s) { return '<th class="num">' + esc(s) + "</th>"; }).join("") + "</tr></thead><tbody>" +
    methods.map(function (m) {
      return "<tr><td><code>" + esc(m) + "</code></td>" + strategies.map(function (s) {
        var r = C.imbalance.find(function (x) { return x.method === m && x.strategy === s; });
        if (!r) return '<td class="num muted">–</td>';
        var mark = r.vs_none === "better" ? ' <span class="better">▲</span>' : r.vs_none === "worse" ? ' <span class="worse">▼</span>' : "";
        return '<td class="num">' + f3(r.f1) + mark + "</td>";
      }).join("") + "</tr>";
    }).join("") + "</tbody>";

  // ---------- Continual: input representation ----------
  document.getElementById("mod-table").innerHTML =
    "<thead><tr><th>Method</th><th>Input</th><th class=\"num\">Macro-F1</th><th class=\"num\">Misalign. recall</th><th>vs tabular</th></tr></thead><tbody>" +
    C.modality.map(function (r) {
      return "<tr><td><code>" + esc(r.method) + "</code></td><td>" + esc(r.modality) + '</td><td class="num">' + esc(r.f1_txt || f3(r.f1)) +
        '</td><td class="num">' + txt(r.mis) + "</td><td>" + verdictHTML(r.vs_tab) + "</td></tr>";
    }).join("") + "</tbody>";

  // ---------- Continual: paper audit ----------
  document.getElementById("audit-table").innerHTML =
    "<thead><tr><th>Method</th><th>Verdict</th><th>What the paper does</th><th>What our code does</th></tr></thead><tbody>" +
    C.audit.map(function (r) {
      return "<tr><td><code>" + esc(r.method) + '</code></td><td><span class="badge">' + esc(r.verdict) + '</span></td><td class="wrapcell">' +
        esc(r.paper) + '</td><td class="wrapcell">' + esc(r.code) + "</td></tr>";
    }).join("") + "</tbody>";

  // ---------- Comparison ----------
  function cmpTable(rows) {
    var max = byMax(rows, "macro_f1");
    return "<thead><tr><th>Paradigm</th><th>Model</th><th class=\"num\">Macro-F1</th><th class=\"num\">Misalignment recall</th><th>Source</th></tr></thead><tbody>" +
      rows.map(function (r) {
        return "<tr><td>" + esc(r.paradigm) + "</td><td>" + esc(r.model) + '</td><td class="num">' + bar(r.macro_f1, max) + " " + f3(r.macro_f1) +
          '</td><td class="num">' + (r.misalignment_recall == null ? "–" : f3(r.misalignment_recall)) + "</td><td>" + esc(r.source) + "</td></tr>";
      }).join("") + "</tbody>";
  }
  document.getElementById("cmp-none-table").innerHTML = cmpTable(U.comparison_no_labels);
  document.getElementById("cmp-5-table").innerHTML = cmpTable(U.comparison_5_labels);

  var misRows = U.comparison_no_labels.filter(function (r) { return r.misalignment_recall != null; })
    .concat(U.comparison_5_labels.filter(function (r) { return r.misalignment_recall != null; }).map(function (r) {
      return { paradigm: r.paradigm, model: r.model + " (5 labelled)", misalignment_recall: r.misalignment_recall };
    }));
  misRows.sort(function (a, b) { return b.misalignment_recall - a.misalignment_recall; });
  document.getElementById("mis-chart").innerHTML = misRows.map(function (r) {
    return '<div class="row"><span>' + esc(r.model) + '</span><span class="track"><i style="width:' +
      (r.misalignment_recall * 100).toFixed(1) + '%"></i></span><span class="val">' + f3(r.misalignment_recall) + "</span></div>";
  }).join("");

  // ---------- Deployment ----------
  document.getElementById("mlops-table").innerHTML =
    "<thead><tr><th>Paradigm</th><th>Model</th><th>Input</th><th class=\"num\">Accuracy</th><th class=\"num\">Macro-F1</th><th class=\"num\">Misalign. recall</th><th class=\"num\">Train s / fold</th><th class=\"num\">ONNX size (KB)</th><th class=\"num\">Latency (ms / sample)</th></tr></thead><tbody>" +
    U.mlops.map(function (r) {
      return "<tr><td>" + esc(r.paradigm) + "</td><td>" + esc(r.model) + "</td><td>" + esc(r.input) + '</td><td class="num">' + f3(r.accuracy) +
        '</td><td class="num">' + f3(r.macro_f1) + '</td><td class="num">' + f3(r.misalignment_recall) + '</td><td class="num">' +
        (r.train_s_per_fold == null ? "–" : r.train_s_per_fold.toFixed(2)) + '</td><td class="num">' +
        (r.onnx_kb == null ? "–" : Math.round(r.onnx_kb).toLocaleString("en-US")) + '</td><td class="num">' +
        (r.latency_ms_per_sample_b256 == null ? "–" : r.latency_ms_per_sample_b256.toFixed(3)) + "</td></tr>";
    }).join("") + "</tbody>";
  document.getElementById("e2e-table").innerHTML =
    "<thead><tr><th>Model</th><th>Paradigm</th><th class=\"num\">REST p50 (ms)</th><th class=\"num\">REST p95 (ms)</th><th class=\"num\">Throughput (req/s, 32 clients)</th></tr></thead><tbody>" +
    U.e2e.map(function (r) {
      return "<tr><td>" + esc(r.model) + "</td><td>" + esc(r.paradigm) + '</td><td class="num">' + f3(r.rest_p50_ms) + '</td><td class="num">' +
        f3(r.rest_p95_ms) + '</td><td class="num">' + (r.throughput_rps == null ? "–" : Math.round(r.throughput_rps)) + "</td></tr>";
    }).join("") + "</tbody>";
})();
