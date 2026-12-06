# 🏅 QECathlon

**The Quantum Error Correction Decoder Olympics.**
Benchmarking speed (shots/second) vs. accuracy (logical error rate) across repetition, surface, color, and bivariate bicycle (BB) codes.

---

## 🎯 Overview

Choosing a QEC decoder always comes down to a trade-off between **decoding throughput** and **logical error rate (LER)**. **QECathlon** puts leading open-source decoders head-to-head on identical Detector Error Models (DEMs) and noise models to map out the true **Pareto frontier**—and includes a **Qiskit Aer** bridge for hybrid SI1000 verification.

![Decoder Speed vs. Accuracy Pareto Plot](docs/img/pareto_rep.png)

---

## 🏃 Competing Decoders

| Decoder | Algorithm Family | Package / Backend | Status |
| :--- | :--- | :--- | :---: |
| **`pymatching`** | Minimum-Weight Perfect Matching (MWPM) | `PyMatching` (`sinter`) | ✅ |
| **`pymatching-correlated`** | Correlated MWPM (X/Z edge reweighting) | `PyMatching` (`sinter`) | ✅ |
| **`fusion_blossom`** | Parallel / Fusion MWPM | `fusion_blossom` (`sinter`) | ✅ |
| **`mw_parity_factor`** | Minimum-Weight Parity Factor | `mwpf` (`sinter`) | ✅ |
| **`hypergraph_union_find`** | Hypergraph Union-Find | `mwpf` (`sinter`) | ✅ |
| **`tesseract`** | Search-based / A* Beam Decoder | `tesseract_decoder` | ✅ |
| **`bplsd`** | Belief Propagation + Localized Statistics Decoding | `stimbposd` / `ldpc` | ✅ |
| **`bposd`** | Belief Propagation + Ordered Statistics Decoding | `stimbposd` / `ldpc` | ✅ |
| **`beliefmatching`** | Belief Propagation + MWPM | `beliefmatching` | ✅ |
| **`belief_find`** | Belief Propagation + Union-Find | `ldpc` | ✅ |

*(Note: `chromobius` is also wired into `decoders.py` via `color_code=True` for upcoming color-code events.)*

---

## 🏟️ Events (Code Families)

- [x] **Repetition Code** *(Sprint event — baseline throughput & accuracy)*
- [x] **Surface Code** *(Rotated & unrotated, X/Z memory)*
- [ ] **Color Code** *(Triangular / 4.8.8 / 6.6.6)*
- [ ] **Bivariate Bicycle (BB) Codes** *(qLDPC distance-6 / distance-12)*

---

## 🚀 Quick Start

```bash
git clone https://github.com/marcosj/QECathlon
cd QECathlon
pip install -e ".[decoders]"   # or ".[all]" to include Qiskit Aer & dev tools
```

(If all decoder packages are already installed in your environment, run `pip install -e . --no-deps`.)

### Example Commands

Run a full repetition-code sweep (ler, ratio, and pure-speed pareto plots):

`python -m qecathlon --code repetition --fmt svg`

Run a lightweight single-point surface-code race (d=3, p=0.008):

`python -m qecathlon --code surface -d 3 --p 0.008 --workers 2 --shots 4000 --max-errors 80 --speed-shots 12000`

Run the Qiskit Aer SI1000 hybrid verification (pymatching, fusion_blossom, bplsd-serial-minsum):

`python -m qecathlon --code repetition --aer -d 5 --p 0.01 --shots 20000`

Regenerate plots from an existing CSV without re-sampling:

`python -m qecathlon --plot-only --csv results/bench_repetition.csv --code repetition --fmt pdf`

## 📊 Methodology

  - Circuit & Sampling: Accuracy sweeps (ler, ratio) are generated and sampled using stim and sinter.collect under uniform circuit-level depolarizing noise (`after_clifford_depolarization`, `after_reset_flip_probability`, `before_measure_flip_probability`).
  - Qiskit Aer Bridge: qecathlon.aer simulates SI1000 circuit noise via `AerSimulator(method="stabilizer")` and maps raw mid-circuit/final measurements onto aligned Stim DEMs.
  - Throughput Measurement: Wall-clock batch decoding time is measured strictly over `decode_shots_bit_packed / decode_batch` on pre-sampled shots (excluding DEM compilation and shot sampling overhead).
  - Pareto Frontier: Highlights non-dominated decoders where no other decoder is both faster (higher shots/second) and more accurate (lower LER).

## 🙏 Acknowledgments

Built on the open-source QEC ecosystem: Stim, Sinter, PyMatching, Fusion
Blossom, MWPF, LDPC, StimBPOSD, BeliefMatching, Tesseract, and Qiskit Aer.

Architecture, benchmarking utilities, and plotting workflows were developed with assistance from Google Gemini 4 Hydrogen.

## 🤝 Contributing

Want to enter a new decoder into the games or add a code family?

Pull requests and issues are welcome!
