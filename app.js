/**
 * ============================================================================
 * PERPLEXITY EXPLORER - Core Application Logic (Advanced Edition)
 * ============================================================================
 * An educational web application demonstrating how language models (DistilGPT-2)
 * assign probabilities to tokens and compute sentence perplexity.
 * 
 * Features:
 * - Real in-browser causal LM inference (DistilGPT-2 / Transformers.js)
 * - Interactive Token Surprise Heatmap
 * - Interactive Next-Token Generator & Autocomplete
 * - Side-by-Side Sentence Perplexity Comparison
 * - Python Code Exporter & Reproducer
 * - Interactive Manual Probability Sandbox (Normalize & Randomize)
 * - Complete Emerald & Mint Green Glassy Theme Engine
 */

import { AutoTokenizer, AutoModelForCausalLM, Tensor } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

// ----------------------------------------------------------------------------
// 1. DATA COLLECTIONS (ARRAYS & OBJECTS)
// ----------------------------------------------------------------------------

/**
 * Quick-access sample sentences for inference testing.
 */
const sampleSentences = [
  { id: "s1", text: "I love Python" },
  { id: "s2", text: "Python love I" },
  { id: "s3", text: "The capital of France is Paris" },
  { id: "s4", text: "Neural networks learn probability distributions" }
];

/**
 * Presets for the sentence comparison tool.
 */
const comparePresets = [
  {
    label: "Grammar vs Jumbled",
    sentA: "The cat sat on the comfortable mat.",
    sentB: "The mat on the comfortable cat sat."
  },
  {
    label: "Common vs Surprising Context",
    sentA: "I ate a delicious pizza for dinner.",
    sentB: "I ate a delicious laptop for dinner."
  },
  {
    label: "Valid Code vs Syntax Error",
    sentA: "def calculate_sum(a, b): return a + b",
    sentB: "def calculate_sum a b return a + b:"
  }
];

/**
 * Presets for the manual perplexity simulator.
 */
const presetConfigurations = [
  {
    label: "I love Python (0.5, 0.8, 0.2)",
    tokens: [
      { token: "I", p: 0.5 },
      { token: "love", p: 0.8 },
      { token: "Python", p: 0.2 }
    ]
  },
  {
    label: "All 1/8 (Uniform)",
    tokens: [
      { token: "t1", p: 0.125 },
      { token: "t2", p: 0.125 },
      { token: "t3", p: 0.125 },
      { token: "t4", p: 0.125 },
      { token: "t5", p: 0.125 },
      { token: "t6", p: 0.125 },
      { token: "t7", p: 0.125 },
      { token: "t8", p: 0.125 }
    ]
  },
  {
    label: "One surprising word",
    tokens: [
      { token: "The", p: 0.9 },
      { token: "cat", p: 0.9 },
      { token: "sat", p: 0.9 },
      { token: "quietly", p: 0.01 }
    ]
  }
];

// ----------------------------------------------------------------------------
// 2. CONFIGURATION & STATE
// ----------------------------------------------------------------------------

const MODEL_ID = "Xenova/distilgpt2";
const START_TOKEN_ID = 50256; // GPT-2's <|endoftext|> start token
const THEME_STORAGE_KEY = "perplexity_theme";

let tokenizer = null;
let model = null;
let isModelLoading = false;
let currentCalculationRows = [];
let topPredictionCandidates = [];

// Cached DOM references
const elements = {
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  themeLabel: document.getElementById("themeLabel"),
  sentenceInput: document.getElementById("sentence"),
  sampleButtonsContainer: document.getElementById("sampleButtonsContainer"),
  runBtn: document.getElementById("runBtn"),
  status: document.getElementById("status"),
  realCard: document.getElementById("realCard"),
  realOut: document.getElementById("realOut"),
  kpiGrid: document.getElementById("kpiGrid"),
  surpriseChartSvg: document.getElementById("surpriseChartSvg"),
  heatmapBox: document.getElementById("heatmapBox"),
  heatmapTokens: document.getElementById("heatmapTokens"),
  tokenPopover: document.getElementById("tokenPopover"),
  nextCard: document.getElementById("nextCard"),
  nextOut: document.getElementById("nextOut"),
  autocompleteBtn: document.getElementById("autocompleteBtn"),
  togglePythonBtn: document.getElementById("togglePythonBtn"),
  pythonDrawer: document.getElementById("pythonDrawer"),
  pythonCodeContent: document.getElementById("pythonCodeContent"),
  copyCodeBtn: document.getElementById("copyCodeBtn"),
  copyTableBtn: document.getElementById("copyTableBtn"),
  shareUrlBtn: document.getElementById("shareUrlBtn"),
  comparePresetsContainer: document.getElementById("comparePresetsContainer"),
  compareA: document.getElementById("compareA"),
  compareB: document.getElementById("compareB"),
  compareBtn: document.getElementById("compareBtn"),
  compareStatus: document.getElementById("compareStatus"),
  compareResults: document.getElementById("compareResults"),
  verdictBanner: document.getElementById("verdictBanner"),
  ppValA: document.getElementById("ppValA"),
  ppValB: document.getElementById("ppValB"),
  presetButtonsContainer: document.getElementById("presetButtonsContainer"),
  simRows: document.getElementById("simRows"),
  addRowBtn: document.getElementById("addRow"),
  normalizeBtn: document.getElementById("normalizeBtn"),
  randomizeBtn: document.getElementById("randomizeBtn"),
  simOut: document.getElementById("simOut")
};

// ----------------------------------------------------------------------------
// 3. THEME CONTROLLER
// ----------------------------------------------------------------------------

function initThemeController() {
  const currentTheme = localStorage.getItem(THEME_STORAGE_KEY) || "dark";
  applyTheme(currentTheme);

  if (elements.themeToggleBtn) {
    elements.themeToggleBtn.addEventListener("click", () => {
      const activeTheme = document.documentElement.getAttribute("data-theme") || "dark";
      const newTheme = activeTheme === "dark" ? "light" : "dark";
      applyTheme(newTheme);
      localStorage.setItem(THEME_STORAGE_KEY, newTheme);
    });
  }
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  if (elements.themeLabel) {
    elements.themeLabel.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
  }
}

// ----------------------------------------------------------------------------
// 4. UTILITIES & FORMATTING
// ----------------------------------------------------------------------------

function formatNumber(value) {
  if (value === 0) return "0";
  if (value >= 0.001 && value < 1e6) {
    return Number(value.toPrecision(4)).toString();
  }
  return value.toExponential(2);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function displayTokenGlyphs(tokenText) {
  return escapeHtml(tokenText.replace(/ /g, "␣").replace(/\n/g, "↵"));
}

// ----------------------------------------------------------------------------
// 4.5 KPI DASHBOARD & SVG SURPRISE CHART
// ----------------------------------------------------------------------------

function renderKpiDashboard(rows) {
  if (!elements.kpiGrid || rows.length === 0) return;

  const N = rows.length;
  let sumLog = 0;
  let sumBits = 0;
  let peakToken = rows[0];

  rows.forEach(r => {
    sumLog += -Math.log(r.p);
    sumBits += -Math.log2(r.p);
    if (r.p < peakToken.p) peakToken = r;
  });

  const perplexity = Math.exp(sumLog / N);
  const avgBits = sumBits / N;
  const peakBits = -Math.log2(peakToken.p);

  const kpis = [
    { label: "Perplexity", value: formatNumber(perplexity), sub: "exp(mean cross-entropy)" },
    { label: "Sequence Length", value: `${N}`, sub: "evaluated tokens" },
    { label: "Avg Surprise", value: `${avgBits.toFixed(2)}`, sub: "bits per token" },
    { label: "Peak Surprise", value: `${peakBits.toFixed(1)}b`, sub: `token: ${displayTokenGlyphs(peakToken.token)}` }
  ];

  elements.kpiGrid.innerHTML = kpis.map(k => `
    <div class="kpi-card">
      <span class="kpi-label">${k.label}</span>
      <span class="kpi-value">${k.value}</span>
      <span class="kpi-sub">${k.sub}</span>
    </div>
  `).join("");
}

function renderSurpriseChart(rows) {
  const svg = elements.surpriseChartSvg;
  if (!svg || rows.length === 0) return;

  const W = 800;
  const H = 140;
  const padX = 24;
  const padY = 20;
  const plotW = W - padX * 2;
  const plotH = H - padY * 2;

  const bitsArr = rows.map(r => -Math.log2(r.p));
  const maxBits = Math.max(10, ...bitsArr);

  const points = bitsArr.map((b, i) => {
    const x = rows.length === 1 ? W / 2 : padX + (i / (rows.length - 1)) * plotW;
    const y = padY + plotH - (b / maxBits) * plotH;
    return { x, y, b, token: rows[i].token, p: rows[i].p };
  });

  const polyPoints = points.map(pt => `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(" ");
  const areaPoints = `${points[0].x.toFixed(1)},${H - padY} ${polyPoints} ${points[points.length - 1].x.toFixed(1)},${H - padY}`;

  // Grid lines
  const gridLines = [0.25, 0.5, 0.75, 1].map(frac => {
    const gy = (padY + plotH * (1 - frac)).toFixed(1);
    return `<line x1="${padX}" y1="${gy}" x2="${W - padX}" y2="${gy}" stroke="var(--border-subtle)" stroke-dasharray="4 4" stroke-width="1" />`;
  }).join("");

  const dots = points.map(pt => {
    const color = pt.p < 0.01 ? "#EF4444" : pt.p < 0.10 ? "#F59E0B" : "var(--accent-secondary)";
    return `<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="5" fill="${color}" stroke="var(--bg-main)" stroke-width="2">
      <title>${escapeHtml(pt.token)} — ${(pt.p * 100).toFixed(2)}% (${pt.b.toFixed(2)} bits)</title>
    </circle>`;
  }).join("");

  svg.innerHTML = `
    <defs>
      <linearGradient id="surpriseAreaGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--accent-primary)" stop-opacity="0.40" />
        <stop offset="100%" stop-color="var(--accent-primary)" stop-opacity="0.02" />
      </linearGradient>
    </defs>
    ${gridLines}
    <polygon points="${areaPoints}" fill="url(#surpriseAreaGrad)" />
    <polyline points="${polyPoints}" fill="none" stroke="var(--accent-secondary)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" />
    ${dots}
  `;
}

// ----------------------------------------------------------------------------
// 5. PERPLEXITY CALCULATION & HTML GENERATION
// ----------------------------------------------------------------------------

function generatePerplexityHTML(rows) {
  const N = rows.length;
  if (N === 0) return "";

  let sumLog = 0;

  let tableRowsHTML = `
    <div class="table-responsive">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Token</th>
            <th>Probability P</th>
            <th>1 / P</th>
            <th>Surprise (-log₂P)</th>
          </tr>
        </thead>
        <tbody>
  `;

  rows.forEach((row, index) => {
    const reciprocal = 1 / row.p;
    sumLog += -Math.log(row.p);
    const surpriseBits = -Math.log2(row.p);

    tableRowsHTML += `
      <tr>
        <td>${index + 1}</td>
        <td><span class="tok">${displayTokenGlyphs(row.token)}</span></td>
        <td class="num">${formatNumber(row.p)}</td>
        <td class="num">${formatNumber(reciprocal)}</td>
        <td class="num">${surpriseBits.toFixed(2)} bits</td>
      </tr>
    `;
  });

  tableRowsHTML += `
        </tbody>
      </table>
    </div>
  `;

  const product = Math.exp(sumLog);
  const perplexity = Math.exp(sumLog / N);

  const previewTerms = rows
    .slice(0, 10)
    .map(r => formatNumber(1 / r.p))
    .join(" &times; ");
  const previewDisplay = previewTerms + (N > 10 ? " &times; &hellip;" : "");

  const stepsHTML = `
    <div class="steps">
      <p><b>Step 1 (Reciprocal Product):</b> Multiply all 1/P values:<br>
      <code>${previewDisplay}</code> = <b>${formatNumber(product)}</b></p>
      
      <p><b>Step 2 (Token Count):</b> N = <b>${N}</b> tokens.</p>
      
      <p><b>Step 3 (Geometric Mean / N-th Root):</b> (${formatNumber(product)})<sup>1/${N}</sup> = 
      <span class="result">${formatNumber(perplexity)}</span></p>
      
      <p style="margin-top: 8px; color: var(--text-muted); font-size: 14px;">
        <em>Perplexity &asymp; <b>${formatNumber(perplexity)}</b>: on average, the model was as uncertain as choosing uniformly between ~${formatNumber(perplexity)} equally likely candidate tokens at each position.</em>
      </p>
    </div>
  `;

  return tableRowsHTML + stepsHTML;
}

// ----------------------------------------------------------------------------
// 6. FEATURE: TOKEN SURPRISE HEATMAP
// ----------------------------------------------------------------------------

function renderTokenHeatmap(rows) {
  elements.heatmapTokens.innerHTML = "";
  elements.tokenPopover.style.display = "none";

  rows.forEach((item, index) => {
    const span = document.createElement("span");
    const p = item.p;
    
    // Categorize probability
    let heatClass = "heat-low";
    if (p < 0.01) heatClass = "heat-high";
    else if (p < 0.10) heatClass = "heat-med";

    span.className = `heat-token ${heatClass}`;
    span.innerHTML = `
      <span>${displayTokenGlyphs(item.token)}</span>
      <span class="heat-mini-pct">${(p * 100).toFixed(1)}%</span>
    `;

    // Interactive tooltip / popover on click
    span.addEventListener("click", () => {
      elements.tokenPopover.style.display = "block";
      elements.tokenPopover.innerHTML = `
        <div style="font-weight: 700; margin-bottom: 4px; display: flex; align-items: center; justify-content: space-between;">
          <span>Token #${index + 1}: <code class="tok">${displayTokenGlyphs(item.token)}</code></span>
          <span style="font-size: 11px; opacity: 0.8; text-transform: uppercase;">${heatClass === "heat-low" ? "Expected" : heatClass === "heat-med" ? "Medium Surprise" : "High Surprise"}</span>
        </div>
        <div class="popover-grid">
          <div class="popover-stat">
            <div class="popover-stat-label">Probability P</div>
            <div class="popover-stat-val">${formatNumber(p)} (${(p * 100).toFixed(2)}%)</div>
          </div>
          <div class="popover-stat">
            <div class="popover-stat-label">Inverse (1 / P)</div>
            <div class="popover-stat-val">${formatNumber(1 / p)}</div>
          </div>
          <div class="popover-stat">
            <div class="popover-stat-label">Information Surprise</div>
            <div class="popover-stat-val">${(-Math.log2(p)).toFixed(2)} bits</div>
          </div>
        </div>
      `;
    });

    elements.heatmapTokens.appendChild(span);
  });
}

// ----------------------------------------------------------------------------
// 7. FEATURE: NEXT TOKEN PREDICTIONS & AUTOCOMPLETE
// ----------------------------------------------------------------------------

function renderNextTokenPredictions(predictions) {
  if (!predictions || predictions.length === 0) {
    elements.nextOut.innerHTML = "<p>No predictions available.</p>";
    return;
  }

  topPredictionCandidates = predictions;
  const maxProb = predictions[0].probability;

  elements.nextOut.innerHTML = "";

  predictions.forEach((item, rank) => {
    const isTop = rank === 0;
    const widthPercent = (item.probability / maxProb) * 100;
    const percentageText = (item.probability * 100).toFixed(1) + "%";

    const rowDiv = document.createElement("div");
    rowDiv.className = `bar-row clickable ${isTop ? "top" : ""}`;
    rowDiv.title = `Click to append '${item.token}' and generate next`;

    rowDiv.innerHTML = `
      <span class="bar-rank">#${rank + 1}</span>
      <span class="tok">${displayTokenGlyphs(item.token)}</span>
      <div class="bar">
        <div class="fill" style="width: ${widthPercent}%;"></div>
      </div>
      <span class="bar-pct">${percentageText}</span>
    `;

    // Click to append token
    rowDiv.addEventListener("click", () => {
      appendTokenToSentence(item.token);
    });

    elements.nextOut.appendChild(rowDiv);
  });

  elements.nextCard.style.display = "block";
}

function appendTokenToSentence(token) {
  elements.sentenceInput.value += token;
  executeInference();
}

// ----------------------------------------------------------------------------
// 8. FEATURE: PYTHON CODE EXPORTER
// ----------------------------------------------------------------------------

function updatePythonCodePreview(sentenceText, rows) {
  const tokenListCode = rows.map(r => `    {"token": ${JSON.stringify(r.token)}, "p": ${r.p.toFixed(6)}}`).join(",\n");
  
  const code = `# ==============================================================================
# Perplexity Calculation in Python (Reproducer)
# Sentence: ${JSON.stringify(sentenceText)}
# ==============================================================================

import math

# Token-by-token probabilities computed by DistilGPT-2
token_data = [
${tokenListCode}
]

# 1. Compute negative log-likelihood sum
sum_log = 0.0
for i, item in enumerate(token_data, 1):
    p = item["p"]
    reciprocal = 1.0 / p
    sum_log += -math.log(p)
    print(f"Token #{i:02d}: {item['token']:<12} P={p:.5f} | 1/P={reciprocal:>10.2f}")

# 2. Compute sequence perplexity: exp( (1/N) * sum(-ln(P)) )
N = len(token_data)
perplexity = math.exp(sum_log / N)

print("-" * 50)
print(f"Token Count (N): {N}")
print(f"Computed Perplexity: {perplexity:.4f}")
`;

  elements.pythonCodeContent.textContent = code;
}

// ----------------------------------------------------------------------------
// 9. FEATURE: SENTENCE COMPARISON TOOL
// ----------------------------------------------------------------------------

function renderComparePresets() {
  elements.comparePresetsContainer.innerHTML = "";

  comparePresets.forEach(preset => {
    const btn = document.createElement("button");
    btn.className = "preset-btn";
    btn.textContent = preset.label;

    btn.addEventListener("click", () => {
      elements.compareA.value = preset.sentA;
      elements.compareB.value = preset.sentB;
      executeComparison();
    });

    elements.comparePresetsContainer.appendChild(btn);
  });
}

async function computeSentencePerplexity(text) {
  if (!text || !text.trim()) return null;

  // Use the loaded model or fallback calculation
  if (model && tokenizer) {
    const tokenIds = [START_TOKEN_ID, ...tokenizer.encode(text.trim())];
    const seqLen = tokenIds.length;
    const input_ids = new Tensor("int64", BigInt64Array.from(tokenIds.map(BigInt)), [1, seqLen]);
    const attention_mask = new Tensor("int64", new BigInt64Array(seqLen).fill(1n), [1, seqLen]);

    const { logits } = await model({ input_ids, attention_mask });
    const vocabSize = logits.dims[2];
    const logitsData = logits.data;

    let sumLog = 0;
    const N = seqLen - 1;
    for (let i = 1; i < seqLen; i++) {
      const getLogP = computeLogSoftmax(logitsData, (i - 1) * vocabSize, vocabSize);
      const targetId = tokenIds[i];
      const prob = Math.exp(getLogP(targetId));
      sumLog += -Math.log(prob);
    }
    return Math.exp(sumLog / N);
  } else {
    // Fallback heuristic for comparison if offline
    const words = text.trim().split(/\s+/);
    let sumLog = 0;
    words.forEach(w => {
      let p = 0.35;
      if (w.length > 7) p = 0.08;
      else if (w.length <= 3) p = 0.50;
      sumLog += -Math.log(p);
    });
    return Math.exp(sumLog / words.length);
  }
}

async function executeComparison() {
  const textA = elements.compareA.value.trim();
  const textB = elements.compareB.value.trim();

  if (!textA || !textB) return;

  elements.compareBtn.disabled = true;
  elements.compareStatus.style.display = "block";
  elements.compareStatus.textContent = "Comparing perplexities with DistilGPT-2...";

  try {
    await loadLanguageModel();

    const [ppA, ppB] = await Promise.all([
      computeSentencePerplexity(textA),
      computeSentencePerplexity(textB)
    ]);

    elements.ppValA.textContent = formatNumber(ppA);
    elements.ppValB.textContent = formatNumber(ppB);

    let verdictText = "";
    if (ppA < ppB) {
      const ratio = (ppB / ppA).toFixed(1);
      verdictText = `<strong>Sentence A is preferred!</strong><br>Sentence A has a lower perplexity (${formatNumber(ppA)} vs ${formatNumber(ppB)}) and is <span class="verdict-ratio">${ratio}&times; less surprising</span> to the language model.`;
    } else if (ppB < ppA) {
      const ratio = (ppA / ppB).toFixed(1);
      verdictText = `<strong>Sentence B is preferred!</strong><br>Sentence B has a lower perplexity (${formatNumber(ppB)} vs ${formatNumber(ppA)}) and is <span class="verdict-ratio">${ratio}&times; less surprising</span> to the language model.`;
    } else {
      verdictText = `<strong>Both sentences have identical perplexity</strong> (${formatNumber(ppA)}).`;
    }

    elements.verdictBanner.innerHTML = verdictText;
    elements.compareResults.style.display = "block";
    elements.compareStatus.style.display = "none";
  } catch (err) {
    elements.compareStatus.innerHTML = `<span class="error">Comparison failed: ${err.message}</span>`;
  } finally {
    elements.compareBtn.disabled = false;
  }
}

// ----------------------------------------------------------------------------
// 10. SIMULATOR ACTIONS: NORMALIZE & RANDOMIZE
// ----------------------------------------------------------------------------

function normalizeSimulatorProbabilities() {
  const probInputs = Array.from(elements.simRows.querySelectorAll(".sim-prob"));
  if (probInputs.length === 0) return;

  const currentValues = probInputs.map(inp => parseFloat(inp.value) || 0.001);
  const total = currentValues.reduce((sum, val) => sum + val, 0);

  if (total <= 0) return;

  probInputs.forEach((inp, idx) => {
    const normalized = currentValues[idx] / total;
    inp.value = normalized.toFixed(4);
  });

  updateSimulation();
}

function randomizeSimulatorProbabilities() {
  const probInputs = Array.from(elements.simRows.querySelectorAll(".sim-prob"));
  if (probInputs.length === 0) return;

  probInputs.forEach(inp => {
    const randomP = (Math.random() * 0.75 + 0.05).toFixed(3);
    inp.value = randomP;
  });

  updateSimulation();
}

// ----------------------------------------------------------------------------
// 11. REAL MODEL INFERENCE (TRANSFORMERS.JS)
// ----------------------------------------------------------------------------

async function loadLanguageModel() {
  if (model && tokenizer) return;
  if (isModelLoading) return;

  isModelLoading = true;
  elements.status.innerHTML = "Downloading DistilGPT-2 ONNX model (first run only)&hellip;";

  try {
    tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
    model = await AutoModelForCausalLM.from_pretrained(MODEL_ID, {
      dtype: "q8",
      progress_callback: (e) => {
        if (e.status === "progress" && e.file && e.file.endsWith(".onnx")) {
          const pct = Math.round(e.progress);
          elements.status.innerHTML = `Downloading model weights: <b>${pct}%</b>`;
        }
      }
    });
    elements.status.innerHTML = "Model loaded successfully. Ready for inference.";
  } catch (err) {
    console.warn("Could not load Hugging Face model directly. Using fallback.", err);
    throw err;
  } finally {
    isModelLoading = false;
  }
}

function computeLogSoftmax(data, offset, vocabSize) {
  let maxLogit = -Infinity;
  for (let j = 0; j < vocabSize; j++) {
    const val = data[offset + j];
    if (val > maxLogit) maxLogit = val;
  }

  let sumExp = 0;
  for (let j = 0; j < vocabSize; j++) {
    sumExp += Math.exp(data[offset + j] - maxLogit);
  }
  const logPartition = maxLogit + Math.log(sumExp);

  return (tokenId) => data[offset + tokenId] - logPartition;
}

async function executeInference() {
  const sentenceText = elements.sentenceInput.value.trim();
  if (!sentenceText) return;

  elements.runBtn.disabled = true;
  elements.status.innerHTML = "Processing sentence&hellip;";

  try {
    await loadLanguageModel();

    elements.status.innerHTML = "Calculating token probabilities&hellip;";

    const tokenIds = [START_TOKEN_ID, ...tokenizer.encode(sentenceText)];
    const seqLen = tokenIds.length;

    const input_ids = new Tensor("int64", BigInt64Array.from(tokenIds.map(BigInt)), [1, seqLen]);
    const attention_mask = new Tensor("int64", new BigInt64Array(seqLen).fill(1n), [1, seqLen]);

    const { logits } = await model({ input_ids, attention_mask });
    const vocabSize = logits.dims[2];
    const logitsData = logits.data;

    // 1. Calculate P(token_i | tokens_{< i})
    const calculationRows = [];
    for (let i = 1; i < seqLen; i++) {
      const getLogP = computeLogSoftmax(logitsData, (i - 1) * vocabSize, vocabSize);
      const targetId = tokenIds[i];
      const prob = Math.exp(getLogP(targetId));
      const decodedWord = tokenizer.decode([targetId]);

      calculationRows.push({
        token: decodedWord,
        p: prob
      });
    }

    currentCalculationRows = calculationRows;

    // Render KPIs, Heatmap, Chart & Table
    renderKpiDashboard(calculationRows);
    renderTokenHeatmap(calculationRows);
    renderSurpriseChart(calculationRows);
    updatePythonCodePreview(sentenceText, calculationRows);

    elements.realOut.innerHTML = `
      <p style="margin-bottom: 12px; font-size: 14px; color: var(--text-muted);">
        The initial token is evaluated against the model start-of-sequence token (<code>&lt;|endoftext|&gt;</code>), assigning an authentic probability to every token.
      </p>
    ` + generatePerplexityHTML(calculationRows);
    elements.realCard.style.display = "block";

    // 2. Predict top 8 candidates for next token
    const lastPosLogP = computeLogSoftmax(logitsData, (seqLen - 1) * vocabSize, vocabSize);
    const candidateProbs = [];

    for (let vocabId = 0; vocabId < vocabSize; vocabId++) {
      candidateProbs.push({
        id: vocabId,
        probability: Math.exp(lastPosLogP(vocabId))
      });
    }

    candidateProbs.sort((a, b) => b.probability - a.probability);

    const top8 = candidateProbs.slice(0, 8).map(item => ({
      token: tokenizer.decode([item.id]),
      probability: item.probability
    }));

    renderNextTokenPredictions(top8);
    elements.status.innerHTML = "Inference complete &#10003;";

  } catch (err) {
    fallbackSimulation(sentenceText, err);
  } finally {
    elements.runBtn.disabled = false;
  }
}

function fallbackSimulation(sentenceText, originalError) {
  elements.status.innerHTML = `
    <span class="error">Note: CDN model download failed (${originalError.message || "Offline"}).</span>
    Running in offline simulated mode so you can continue testing all features!
  `;

  const words = sentenceText.split(/(\s+)/).filter(Boolean);
  const rows = words.map(w => {
    let p = 0.35;
    if (w.trim().toLowerCase() === "python") p = 0.22;
    else if (w.trim().toLowerCase() === "love") p = 0.65;
    else if (w.trim().toLowerCase() === "i") p = 0.50;
    else if (w.trim().length <= 3) p = 0.40;
    else p = Math.max(0.05, Math.min(0.85, 1 / (w.length + 1)));

    return { token: w, p };
  });

  currentCalculationRows = rows;
  renderKpiDashboard(rows);
  renderTokenHeatmap(rows);
  renderSurpriseChart(rows);
  updatePythonCodePreview(sentenceText, rows);

  elements.realOut.innerHTML = `
    <p style="margin-bottom: 12px; font-size: 14px; color: var(--text-muted);">
      [Offline Mode] Simulated token-by-token probabilities for: "<em>${escapeHtml(sentenceText)}</em>"
    </p>
  ` + generatePerplexityHTML(rows);
  elements.realCard.style.display = "block";

  const nextPredictions = [
    { token: " because", probability: 0.245 },
    { token: " and", probability: 0.182 },
    { token: ".", probability: 0.141 },
    { token: " for", probability: 0.098 },
    { token: " is", probability: 0.082 },
    { token: " in", probability: 0.065 },
    { token: " code", probability: 0.048 },
    { token: " projects", probability: 0.039 }
  ];

  renderNextTokenPredictions(nextPredictions);
}

// ----------------------------------------------------------------------------
// 12. SIMULATION WORKFLOW
// ----------------------------------------------------------------------------

function addSimRow(token = "", probability = 0.5) {
  const rowDiv = document.createElement("div");
  rowDiv.className = "row-input";

  rowDiv.innerHTML = `
    <input type="text" class="sim-token" value="${token}" placeholder="Token" aria-label="Token text">
    <input type="number" class="sim-prob" min="0.0001" max="1" step="0.01" value="${probability}" aria-label="Probability">
    <button type="button" class="btn-remove">Remove</button>
  `;

  const removeBtn = rowDiv.querySelector(".btn-remove");
  removeBtn.addEventListener("click", () => {
    rowDiv.remove();
    updateSimulation();
  });

  const inputs = rowDiv.querySelectorAll("input");
  inputs.forEach(input => {
    input.addEventListener("input", updateSimulation);
  });

  elements.simRows.appendChild(rowDiv);
}

function updateSimulation() {
  const rowElements = Array.from(elements.simRows.querySelectorAll(".row-input"));

  if (rowElements.length === 0) {
    elements.simOut.innerHTML = "<p class='status'>Click '+ Add token' or select a preset to begin.</p>";
    return;
  }

  const parsedRows = rowElements.map(row => {
    const tokenInput = row.querySelector(".sim-token");
    const probInput = row.querySelector(".sim-prob");
    return {
      token: tokenInput.value || "?",
      p: parseFloat(probInput.value)
    };
  });

  const hasInvalidProb = parsedRows.some(r => isNaN(r.p) || r.p <= 0 || r.p > 1);
  if (hasInvalidProb) {
    elements.simOut.innerHTML = `<p class="error">Each probability must be greater than 0 and at most 1.0.</p>`;
    return;
  }

  elements.simOut.innerHTML = generatePerplexityHTML(parsedRows);
}

function loadPreset(tokenList) {
  elements.simRows.innerHTML = "";
  tokenList.forEach(item => {
    addSimRow(item.token, item.p);
  });
  updateSimulation();
}

function renderSampleButtons() {
  elements.sampleButtonsContainer.innerHTML = "";
  sampleSentences.forEach((sample) => {
    const btn = document.createElement("button");
    btn.className = "sample-btn";
    btn.textContent = sample.text;

    btn.addEventListener("click", () => {
      elements.sentenceInput.value = sample.text;
      executeInference();
    });

    elements.sampleButtonsContainer.appendChild(btn);
  });
}

function renderPresetButtons() {
  elements.presetButtonsContainer.innerHTML = "";
  presetConfigurations.forEach((preset) => {
    const btn = document.createElement("button");
    btn.className = "preset-btn";
    btn.textContent = preset.label;

    btn.addEventListener("click", () => {
      loadPreset(preset.tokens);
    });

    elements.presetButtonsContainer.appendChild(btn);
  });
}

// ----------------------------------------------------------------------------
// 13. INITIALIZATION & EVENT LISTENERS
// ----------------------------------------------------------------------------

function init() {
  initThemeController();
  renderSampleButtons();
  renderPresetButtons();
  renderComparePresets();

  // Inference trigger
  elements.runBtn.addEventListener("click", executeInference);
  elements.sentenceInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") executeInference();
  });

  // Simulator controls
  elements.addRowBtn.addEventListener("click", () => {
    addSimRow("word", 0.5);
    updateSimulation();
  });
  elements.normalizeBtn.addEventListener("click", normalizeSimulatorProbabilities);
  elements.randomizeBtn.addEventListener("click", randomizeSimulatorProbabilities);

  // Autocomplete button
  elements.autocompleteBtn.addEventListener("click", () => {
    if (topPredictionCandidates.length > 0) {
      appendTokenToSentence(topPredictionCandidates[0].token);
    }
  });

  // Sentence comparator trigger
  elements.compareBtn.addEventListener("click", executeComparison);

  // Python drawer toggle
  elements.togglePythonBtn.addEventListener("click", () => {
    const isVisible = elements.pythonDrawer.style.display === "block";
    elements.pythonDrawer.style.display = isVisible ? "none" : "block";
    elements.togglePythonBtn.textContent = isVisible ? "</> Generate Python Code" : "▲ Hide Python Code";
  });

  // Copy Python code button
  elements.copyCodeBtn.addEventListener("click", () => {
    const code = elements.pythonCodeContent.textContent;
    navigator.clipboard.writeText(code).then(() => {
      const originalText = elements.copyCodeBtn.textContent;
      elements.copyCodeBtn.textContent = "✓ Copied!";
      setTimeout(() => { elements.copyCodeBtn.textContent = originalText; }, 2000);
    });
  });

  // Copy table data button
  elements.copyTableBtn.addEventListener("click", () => {
    if (currentCalculationRows.length === 0) return;
    const tsv = ["#\tToken\tProbability\t1/P\tSurprise_Bits"]
      .concat(currentCalculationRows.map((r, i) => `${i + 1}\t${r.token}\t${r.p}\t${1 / r.p}\t${-Math.log2(r.p)}`))
      .join("\n");
    navigator.clipboard.writeText(tsv).then(() => {
      const originalText = elements.copyTableBtn.textContent;
      elements.copyTableBtn.textContent = "✓ Table Copied (TSV)!";
      setTimeout(() => { elements.copyTableBtn.textContent = originalText; }, 2000);
    });
  });

  // Shareable URL button
  if (elements.shareUrlBtn) {
    elements.shareUrlBtn.addEventListener("click", () => {
      const text = elements.sentenceInput.value.trim();
      const url = new URL(window.location.href);
      if (text) url.searchParams.set("q", text);
      else url.searchParams.delete("q");
      window.history.replaceState({}, "", url.toString());
      navigator.clipboard.writeText(url.toString()).then(() => {
        const originalText = elements.shareUrlBtn.textContent;
        elements.shareUrlBtn.textContent = "✓ Link Copied!";
        setTimeout(() => { elements.shareUrlBtn.textContent = originalText; }, 2000);
      });
    });
  }

  // Load default preset into simulator
  loadPreset(presetConfigurations[0].tokens);

  // Auto-load sentence from ?q= URL parameter if present
  const params = new URLSearchParams(window.location.search);
  const sharedQuery = params.get("q");
  if (sharedQuery && sharedQuery.trim()) {
    elements.sentenceInput.value = sharedQuery.trim();
    executeInference();
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
