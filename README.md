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
