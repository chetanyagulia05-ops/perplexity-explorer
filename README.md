# Perplexity Explorer

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Netlify-10B981?style=for-the-badge&logo=netlify&logoColor=white)](https://perplexity-explorer-ai.netlify.app)
[![Model](https://img.shields.io/badge/Model-DistilGPT--2%20(ONNX%20q8)-00F5A0?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/Xenova/distilgpt2)
[![Zero Backend](https://img.shields.io/badge/Architecture-100%25%20Client--Side-059669?style=for-the-badge)](https://github.com/chetanyagulia05-ops/perplexity-explorer)
[![License: MIT](https://img.shields.io/badge/License-MIT-34D399?style=for-the-badge)](LICENSE)

An interactive, zero-backend **LLM Token Probability, Entropy & Perplexity Laboratory** running **DistilGPT-2 (8-bit quantized ONNX)** directly inside the browser via WebAssembly & `@huggingface/transformers`.

Designed with a dual **Emerald & Mint Glassmorphism** UI (Dark & Light modes), real-time token surprise heatmaps, SVG information-entropy curves, side-by-side sentence comparison, interactive next-token autocomplete, and automatic Python reproduction code generation.

---

## Live Production Deployment

- **Live App:** [https://perplexity-explorer-ai.netlify.app](https://perplexity-explorer-ai.netlify.app)
- **Shareable Query Support:** Append `?q=Your+sentence+here` to the URL to auto-load and evaluate any prompt.

---

## Key Features

| Feature | Description |
| :--- | :--- |
| **In-Browser DistilGPT-2 Inference** | Computes exact next-token log-probabilities (`log-softmax`) locally in the browser with zero server calls or API keys. |
| **Executive KPI Strip** | Displays **Perplexity**, **Sequence Length ($N$)**, **Average Surprise (bits/token)**, and **Peak Surprise Token** at a glance. |
| **Token Surprise Heatmap** | Color-codes every token (`Expected >10%`, `Medium 1%–10%`, `Surprising <1%`). Click any token for probability, $1/P$, and bits of surprise ($-\log_2 P$). |
| **SVG Information Surprise Curve** | Responsive inline SVG area & point chart plotting token-by-token information surprise across the sequence. |
| **Interactive Autocomplete** | Click any of the top-8 predicted next tokens—or press **Autocomplete Top Token**—to append it to the prompt and continue generating. |
| **Side-by-Side Sentence Comparator** | Evaluates two competing sentences simultaneously and reports which sequence the model prefers and by what factor (e.g., `3.8× less surprising`). |
| **Python Code Exporter** | Generates a clean, copyable Python script reproducing the exact token probabilities and perplexity calculation. |
| **Manual Probability Sandbox** | Add, remove, edit, normalize ($\sum P = 1.0$), or randomize token probabilities in real time to build intuition. |
| **Dual Green Glassy Theme** | Switch seamlessly between **Dark Emerald Glass** and **Light Mint Analytics** with `localStorage` persistence and zero FOUT. |

---

## Mathematical Formulation

For a tokenized sequence $X = (x_1, x_2, \dots, x_N)$ prepended with GPT-2's `<|endoftext|>` start token ($x_0 = 50256$):

1. **Conditional Probability:**
   $$P_i = P(x_i \mid x_0, x_1, \dots, x_{i-1}) = \text{softmax}(\text{logits}_{i-1})[x_i]$$

2. **Information Surprise (Shannon Self-Information):**
   $$I(x_i) = -\log_2(P_i) \quad \text{(bits)}$$

3. **Perplexity (Geometric Mean of Inverse Probabilities):**
   $$\text{PPL}(X) = \left( \prod_{i=1}^N \frac{1}{P_i} \right)^{\frac{1}{N}} = \exp\left( \frac{1}{N} \sum_{i=1}^N -\ln(P_i) \right)$$

Log-sum-exp arithmetic is used throughout to prevent floating-point underflow on long sequences.

---

## Project Structure

```text
perplexity-explorer/
├── index.html       # Semantic HTML5 layout, FOUT-safe theme bootstrap, and sections
├── style.css        # Centralized CSS variables for Dark & Light Green Glassy themes
├── app.js           # Modular ES6+ logic: ONNX inference, SVG chart, heatmap, & sandbox
├── .gitignore       # Excludes .netlify/, .env*, and OS/build artifacts
├── LICENSE          # MIT License
└── README.md        # Documentation, math reference, and Python learning guide
```

---

## Running Locally

Because the application uses ES Modules (`<script type="module">`) and WebAssembly ONNX workers, serve it over HTTP rather than `file://`:

```bash
git clone https://github.com/chetanyagulia05-ops/perplexity-explorer.git
cd perplexity-explorer
python3 -m http.server 8089
```

Then open [http://localhost:8089](http://localhost:8089) in your browser.

---

## Author

**Chetanya Gulia**  
GitHub: [@chetanyagulia05-ops](https://github.com/chetanyagulia05-ops)
