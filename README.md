## Environment

- Tool: Vivado 2022.2
- Target device: Xilinx Virtex-7 `XC7VX330TFFG1157-1`

## Design Overview

This directory contains the RTL source files, testbenches, image evaluation flow, and supplementary experiments used in this project.

### 8-bit multipliers

- 8-bit approximate multipliers are organized into two versions: `hp` (high precision) and `lp` (low precision).
- Partial products are implemented with manually instantiated LUT structures such as `LUT6` and `LUT6_2`.
- Compression logic combines structural RTL and behavioral Verilog.

### 16-bit multipliers

- 16-bit approximate multipliers are constructed by combining four 8-bit submodules.
- Different HP/LP combinations produce the `hhhh`, `hhhl`, `hhll`, `hlll`, and `llll` variants.

## Repository Layout

- `rtl/`: RTL implementations of 8-bit and 16-bit approximate multipliers
- `tb/`: top-level SystemVerilog testbenches
- `img_compare/`: image-based application evaluation flow
- `addition/`: supplementary experiments requested during review
- [`addition2/`](addition2/): additional multiplier comparisons, ablation, quantized model evaluation and MX experiments

## RTL Organization

The `rtl/` directory is divided into two main parts:

- `approx8/`: 8-bit approximate multipliers, including `hp/` and `lp/`
- `approx16/`: 16-bit approximate multipliers built from 8-bit submodules

These modules can be imported directly into Vivado, and the desired top module can be selected for synthesis and implementation.

## Testbenches

The `tb/` directory contains the main simulation files:

- `tb_multiplier8.sv`: functional verification for 8-bit multipliers
- `tb_multiplier16.sv`: functional verification for 16-bit multipliers
- `tb_img8.sv`: image-based evaluation for 8-bit multipliers
- `tb_img16.sv`: image-based evaluation for 16-bit multipliers
- `tb_encoded_compressor_err.sv`: error analysis for the encoded compressor
- `tb_multiplier16_convergence.sv`: convergence analysis for 16-bit multiplier error evaluation

## Image Evaluation Flow

The `img_compare/` directory contains two application flows:

- `image8/`: image evaluation based on 8-bit multipliers
- `image16/`: image evaluation based on 16-bit multipliers

The source images are selected from the USC-SIPI public image database: https://sipi.usc.edu/database/. Each flow converts images into text inputs, runs multiplication through `tb_img8.sv` or `tb_img16.sv`, saves the results under `approx_txt/`, and restores the output images in `img_restore/`.

## Supplementary Experiments

The `addition/` directory stores the supplementary experiments requested during review.

### 1. DSP Comparison Analysis

The `addition/dsp/` directory contains designs used to compare the proposed multipliers against DSP-based implementations.

- `dsp_comb.v`: combinational DSP multiplier implementation
- `dsp_pipeline.v`: pipelined DSP multiplier implementation
- `multiplier8_hp_pipeline.v` and `multiplier8_lp_pipeline.v`: pipelined 8-bit approximate multipliers for fair comparison
- `multiplier16_hhhh_pipeline.v` and `multiplier16_llll_pipeline.v`: pipelined 16-bit approximate multipliers for fair comparison

These files are intended to be synthesized and implemented under the same Vivado settings to compare timing, area, and power.

### 2. Encoded Compressor Error Analysis

The `addition/encode_err_analysys/` directory contains the supplementary experiment for encoded compressor error analysis.

- `generate_inputs.py`: generates uniform and Gaussian-distributed input vectors
- `input_dist/`: generated input samples such as `u5.txt`, `u6.txt`, `g5.txt`, and `g6.txt`, where `5` and `6` indicate that the encoded compressor is evaluated for 5-bit and 6-bit input-width cases
- `hp_encoded_compressor.v` and `lp_encoded_compressor.v`: encoded compressor implementations
- `tb_encoded_compressor_err.sv`: simulation testbench for error analysis
- `output_dist/`: output error statistics for different input distributions and bit widths
- `generate_truth_tables.py`: generates truth tables for the encoded compressors
- `truth_table/`: generated truth table files
- `plot_error_distributions.py`: plots the error distributions

This experiment evaluates the error behavior of the encoded compressors under uniform and Gaussian input distributions for different input widths.

![Encoded compressor error analysis figure](addition/encode_err_analysys/2026-06-03_22-43.png)

### 3. 16-bit Multiplier Convergence Analysis

The `addition/multiplier16_err/` directory is used to verify the sufficiency of the 16-bit multiplier error evaluation.

- `tb_multiplier16_convergence.sv`: simulation testbench for convergence analysis
- `convergence_*.txt`: error results collected under different 16-bit multiplier variants
- `plot_convergence.py`: plots convergence behavior
- `mred_convergence.pdf`: generated convergence figure

In this experiment, different 16-bit multiplier variants are evaluated with random input vectors ranging from `1e5` to `1e7` samples to verify that the reported error metrics are stable.

### 4. Scalability: APESM Flexibility Analysis
- `multiplier10.v`: 10-bit approximate multiplier implementation
- `tb_multiplier10.sv`: simulation testbench for error analysis
