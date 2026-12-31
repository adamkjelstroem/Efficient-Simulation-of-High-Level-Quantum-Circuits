# Efficient Simulation of High-Level Quantum Circuits

A simulator for quantum circuits that works directly on high-level gates, such as
multi-controlled rotations, oracles for Boolean functions, and comparators, rather than
compiling them to T gates first.

Author: Adam Husted Kjelstrøm

## How it works

The simulator computes single amplitudes $\langle x | C | 0^n \rangle$. It extends the
stabilizer decompositions of [Bravyi et al., 2019](https://arxiv.org/abs/1808.00128):

1. A diagonal gate $D$ is applied by consuming its magic state $D|{+}\cdots{+}\rangle$, using
   only Clifford gates and projections.
2. The magic state is written as a linear combination of stabilizer states. The number of
   terms depends on the structure of the gate rather than on the number of qubits: 2 terms
   for a phase gate with any number of controls, and $m + 1$ terms for a comparison of two
   $m$-bit numbers.
3. The amplitude is a sum over all ways to pick one term per gate. Each summand is a
   Clifford computation, which takes polynomial time. It is done exactly, with integers only.

Up to a polynomial factor, the running time is therefore the *circuit rank*, which is the
product of the number of terms of the gates. It is exponential in the number of non-Clifford gates, but polynomial
in the number of qubits.

## Results

![Running times on the comparator and Grover benchmarks](results/plot.png)

The largest instances that finish within 2 minutes, for our simulator and for the best of
four methods of Qiskit Aer:

| Benchmark | Ours | Qiskit Aer |
|---|---|---|
| Comparing two numbers | 19 bits in 4.1 ms (largest tested) | 10 bits in 1.5 minutes |
| Grover search, 5 iterations | 1,000 qubits in 56 seconds (largest tested) | 25 qubits in 3.1 seconds |
| Grover search on a CNF formula, 3 iterations | 500 variables in 1.5 minutes | 20 variables in 1.2 seconds |
| Chain of oracles | 9 oracles in 1.5 minutes | 5 oracles in 2.8 seconds |
| State preparation, 1 nonzero amplitude | 1,000 bits in 26 ms (largest tested) | 200 bits in 2.5 seconds |
| State preparation, 4 nonzero amplitudes | 500 bits in 1.5 minutes | 50 bits in 685 ms |

The simulator is suited for circuits with many qubits and few high-level gates. On small
circuits, state vector simulation is often faster, and circuits with many non-Clifford
gates are out of reach, as the running time is exponential in their number.

The two sides compute different things, a single amplitude and a single sample, and each
time is from a single run on an Apple M3 Pro. See [what is measured](#what-is-measured) for
the details, and `python -m benchmarks table all` for all results.

## Installation

Python 3.10 or later is required.

```bash
git clone https://github.com/adamkjelstroem/Efficient-Simulation-of-High-Level-Quantum-Circuits.git
cd Efficient-Simulation-of-High-Level-Quantum-Circuits
pip install -e ".[benchmarks,test]"
```

To use only the simulator, `pip install -e .` is enough.

## Usage

Circuits can be imported from Qiskit:

```python
from qiskit import QuantumCircuit
from hlqsim import circuit_rank, from_qiskit, simulate

n = 100
circuit = QuantumCircuit(n)
circuit.h(range(n - 1))
circuit.mcx(list(range(n - 1)), n - 1)  # a NOT gate with 99 controls

gates, qubits = from_qiskit(circuit)
print(circuit_rank(gates))  # 2
print(simulate(gates, "1" * n))  # 2^(-99/2), about 1.26e-15
```

They can also be built from the gates in `hlqsim`, which include gates that Qiskit does not
have:

```python
from hlqsim import C_phi_XGate, HGate, simulate

# flip qubit 2 if the exclusive or of qubits 0 and 1 is 1, given by its truth table
circuit = [HGate(0), HGate(1)] + C_phi_XGate([0, 1, 2], "0110")
print(simulate(circuit, "011"))  # 0.5
print(simulate(circuit, "010"))  # 0
```

Conventions:

- Entry `i` of the bit string is the value of qubit `i`. Qiskit prints qubit 0 last.
- In gates that take a list of qubits, the last one is the target.
- `from_qiskit` preserves circuits up to global phase. Gates that are not supported
  directly are replaced by their Qiskit definition, and an error is raised if there is none.
- `CkRzGate(qubits, theta)` multiplies the all-ones state by $e^{i\theta}$, which is Qiskit's
  `mcp`. Qiskit's controlled `rz` differs by a phase on the controls.

## Tests

```bash
python -m pytest
```

The tests compare the simulator to exact state vectors on small circuits, for each supported
gate and for random circuits, and check stabilizer states after every gate. They also check that the benchmark circuits compute what they
should, and that our circuits agree with the Qiskit circuits they are compared to.

## Reproducing the results

The oracle benchmarks use the
[STG benchmark suite](https://github.com/gmeuli/stg-benchmark), which is downloaded with

```bash
git clone https://github.com/gmeuli/stg-benchmark stg_benchmarks
git -C stg_benchmarks checkout b34e179e9a91e14cf5f4edf645205b2d0777bfba
```

The stored results are in `results/`, with one JSON file per instance. To generate them
again, delete the folder first, as instances with a stored result are skipped:

```bash
rm -r results
python -m benchmarks run all --timeout 120
```

This takes a few hours, and an interrupted run continues where it stopped. For a quick check, run a single
benchmark on small instances:

```bash
python -m benchmarks run comparator --max-size 4 --timeout 10
```

To print the results as tables, in Markdown or LaTeX, and to generate the plot:

```bash
python -m benchmarks table all
python -m benchmarks table comparator --format latex
python -m benchmarks plot
```

| Benchmark | Circuits |
|---|---|
| `comparator` | Compares two numbers in uniform superposition. "Ours (direct)" uses a single comparator gate, the other methods a circuit of Toffoli gates with ancillas. |
| `oracles_chained` | A chain of random oracles with 4 or 5 inputs, where the output of each oracle is an input of the next. |
| `oracles` | A single oracle with 4 or 5 inputs, for each function in the STG benchmark suite. |
| `cvo_qram` | Prepares a state with 1 to 4 random nonzero amplitudes, with the CVO-QRAM algorithm of [de Veras et al., 2022](https://doi.org/10.1007/s11128-022-03549-y). |
| `grover` | 5 iterations of Grover search for a single marked entry. |
| `grover_cnf` | 3 iterations of Grover search for a solution of a CNF formula with 3 clauses. |

### What is measured

- **Ours** is the time to compute the amplitude of the all-zeros state. "Ours (transpiled)"
  first compiles the circuit to CX, H, S, X and $R_z$ gates.
- **MPS**, **State vector**, **Density matrix** and **Ext. stabilizer** are methods of Qiskit
  Aer. We measure the time to sample a single outcome, without the time to transpile. This is a
  different task than computing an amplitude, so the comparison shows how the methods scale
  rather than constant factors.
- **TO** is a timeout. A method that reaches the time limit is not run on larger instances of
  the same benchmark; these are also marked TO, and listed under `not_run` in the JSON file.
  Our simulator also reports TO, without running, if the circuit rank exceeds $10^{10}$.
- **OOM** means that a method uses more than 10 GB of memory, or that Qiskit Aer estimates
  that it would. For MPS, only the memory that is actually used counts, as its estimate is
  a worst case that is often far too high.

## Structure

```
hlqsim/               the simulator
  simulator.py          amplitudes by summing over stabilizer states
  diagonal_gates.py     gates and the decompositions of their magic states
  qiskit_import.py      conversion from Qiskit circuits
  gates.py              Clifford gates
  stabilizer_state.py   stabilizer states as quadratic form expansions
benchmarks/           benchmark circuits, runner and tables
results/              stored results
tests/                comparisons to exact state vectors
```

## Credits

- Simulation by stabilizer decompositions is due to
  [Bravyi et al., 2019](https://arxiv.org/abs/1808.00128).
- Stabilizer states are represented by quadratic form expansions, as studied by
  [de Beaudrap and Herbert, 2022](https://doi.org/10.22331/q-2022-09-15-803).
- The oracle circuits are from the
  [STG benchmark suite](https://github.com/gmeuli/stg-benchmark) by Meuli et al.

## License

This project is available under the [MIT License](LICENSE).
