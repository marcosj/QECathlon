# 🏅 QECathlon

**The Quantum Error Correction Decoder Olympics.**  
Benchmarking speed (shots/second) vs. accuracy (logical error rate) across repetition, surface, color, and bivariate bicycle (BB) codes.

---

## 🎯 Overview

Choosing a QEC decoder always comes down to a trade-off between **decoding throughput** and **logical error rate (LER)**. **QECathlon** puts leading open-source decoders head-to-head on identical Stim circuits and noise models to map out the true **Pareto frontier**.

![Decoder Speed vs. Accuracy Pareto Plot](docs/img/pareto_rep.png)

---

## 🏃 Competing Decoders

| Decoder | Algorithm Family | Status |
| :--- | :--- | :---: |
| **`pymatching`** | Minimum-Weight Perfect Matching (MWPM) | ✅ |
| **`fusion_blossom`** | Parallel / Fusion MWPM | ✅ |
| **`tesseract`** | Search-based / A* Decoder | ✅ |
| **`bplsd`** | Belief Propagation + Localized Statistics Decoding | ✅ |
| **`bposd`** | Belief Propagation + Ordered Statistics Decoding | ✅ |
| **`beliefmatching`** | Belief Propagation + MWPM | ✅ |
| **`mwpf`** | Minimum-Weight Parity Factor | ✅ |
| **`belief_find`** | Belief Propagation + Union-Find | ✅ |

---

## 🏟️ Events (Code Families)

- [x] **Repetition Code** *(Sprint event — baseline throughput & accuracy)*
- [ ] **Surface Code** *(Rotated & unrotated)*
- [ ] **Color Code** *(Triangular / 4.8.8 / 6.6.6)*
- [ ] **Bivariate Bicycle (BB) Codes** *(qLDPC distance-6 / distance-12)*

---

## 🚀 Quick Start

```bash
git clone https://github.com/marcosj/QECathlon
cd QECathlon
pip install -e .
```

Run a benchmark and generate the Pareto frontier plot:

```bash
python -m qecathlon --code repetition --distance 7 --p 0.025
```

---

## 📊 Methodology

- **Circuit & Sampling:** Syndrome measurements are generated and sampled using [`stim`](https://github.com/quantumlib/Stim).
- **Throughput Measurement:** Wall-clock batch decoding time measured strictly over syndrome decoding (excluding circuit compilation and shot sampling overhead).
- **Pareto Frontier:** Highlights decoders achieving optimal speed-accuracy trade-offs where no other decoder is both faster and more accurate.

---

## 🤝 Contributing

Want to enter a new decoder into the games or add a code family? Pull requests and issues are welcome!
