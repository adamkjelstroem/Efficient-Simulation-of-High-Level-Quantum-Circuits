# Efficient Simulation of High-Level Quantum Circuits
 
Author: Adam Husted Kjelstrøm

This repository contains an implementation of a simulator for quantum circuits, supporting the following gates:

- H
- S
- CX
- T
- $R_z(\theta)$
- $C^kR_z(\theta)$
- 0,1 measurements (with post-sampling)

By straightforwardly combining these, it also supports

- $C^k X$
- $C^k U$ for arbitrary single-qubit unitary $U$.


The simulation technique is an extension of the extended stabilizer simulator of [Bravyi et al, 2019](https://arxiv.org/pdf/1808.00128).
The implementation is an extension of an implementation of this simulator, due to [Reardon-Smith, 2020](https://github.com/or1426/pscs).

## Structure

```simulator.py``` contains an implementation of the main algorithm.

The folder, 'experiment' contains the experiment in the paper.


## Experimental setup number 1

For this experiment, we generate circuits to benchmark.
These circuits are the output of the CVO-QRAM algorithm of [de Veras et al., 2022](http://dx.doi.org/10.1007/s11128-022-03549-y).

TODO describe benchmark parameters

### Benchmark generation

To perform benchmark generation, run ```python3 gen_CVO_QRAM_benchmarks.py```

### Running benchmarks

```python3 run_experiment.py```

### Plotting results

```python3 plot_table.py```

## Experimental setup number 2

For this experiment, we generate comparator circuits.

TODO describe


To perform benchmark generation, run ```python3 gen_comparator_benchmarks.py```


# Experimental setup number 3

Oracle benchmarks.

Given a Boolean function $\varphi: \{0,1\}^5 \xrightarrow{} \{0,1\}$ encoded as a truth-table (a string of 32 bits):

Produce a magic state $\sum_{x} (-1)^{\varphi(x)} \ket{x}, then use it to simulate a $C_\varphi X$ gate.

compare run-time to the alternative of compiling using [RevKit](https://github.com/msoeken/revkit), then running.
ATTN: don't include compile-time in run-time.

Relevant code is contained in ```bench_oracle.py```


TODO rename forced_measurement to measure_post_sample