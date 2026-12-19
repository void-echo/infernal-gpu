# Infernal-GPU

Infernal-GPU is a GPU implementation of the covariance-model (CM) dynamic programming of
[Infernal](http://eddylab.org/infernal/) 1.1.5. It provides a replacement for `cmcalibrate` that
follows the same protocol and writes the same model file, and a CM search in which the GPU scores
every model against every sequence while Infernal's own `cmsearch` computes the final hits, so
scores, E-values and coordinates are Infernal's.

## Requirements

- Linux with an NVIDIA GPU and the CUDA toolkit (`nvcc`)
- CMake ≥ 3.24 (fetched by pip if missing) and Python ≥ 3.8 (standard library only at runtime)
- Infernal 1.1.5 (`cmsearch`, `cmfetch`) for `search` and `hybrid`

## Install

    pip install infernal-gpu                                   # from PyPI; compiles the GPU programs
    pip install git+https://github.com/void-echo/infernal-gpu  # or from GitHub (or `pip install .` in a clone)

The GPU programs are compiled for the GPU of the build machine. To build for other or several
architectures (A100 = 80, RTX 30xx = 86, RTX 40xx = 89 with CUDA ≥ 11.8, RTX 50xx = 120 with
CUDA ≥ 12.8), name them; if CMake does not find `nvcc`, also set `CUDACXX=/usr/local/cuda/bin/nvcc`:

    CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=80;86" pip install .

## Usage

Calibrate E-values of a model or library from `cmbuild`:

    infernal-gpu calibrate model.cm model.calibrated.cm --gpu 0

Calibrations on more random sequence are more accurate (sampling error falls with the square root of its
length). To calibrate on 16 Mb, ten times the default, compile cmcalibrate's sequence generator once
against an Infernal 1.1.5 source build and pass its output with `--seqs`:

    I=infernal-1.1.5
    cc -O2 -I$I/src -I$I/hmmer/src -I$I/easel tools/gen_calib_seqs.c $I/src/libinfernal.a \
       $I/hmmer/src/libhmmer.a $I/easel/libeasel.a -lm -lpthread -o gen_calib_seqs
    ./gen_calib_seqs 181 1600 10000 > random16Mb.fa          # seed, chunks, chunk length
    infernal-gpu calibrate model.cm model.calibrated.cm --seqs random16Mb.fa --gpu 0

### Adaptive atom-aware calibration (`AA-Fit` / `AA-Fit+`)

In local-Inside mode (`ECMLI`), discrete short-word score atoms can occupy a large fraction of the
fitted tail and distort exponential slope estimates. Pass `--adaptive` to enable `AA-Fit`, which
iteratively detects score atoms holding share ≥ `--adaptive-theta` (default `0.02`, within `1e-4`
bits) and refits strictly above them while leaving atom-free models untouched. Adding a 64-Mb
random sequence with `--seqs-ext64` enables `AA-Fit+`, selectively extending `ECMLI` only for
models whose clean tail above the atoms falls below `--adaptive-kmin` (default `2400`):

    ./gen_calib_seqs 181 6400 10000 > random64Mb.fa
    infernal-gpu calibrate model.cm model.calibrated.cm \
        --seqs random16Mb.fa --adaptive --seqs-ext64 random64Mb.fa --gpu 0

### Search and hybrid filtering

Filter-free search of calibrated models (the hits of `cmsearch --nohmm`). E-values cover the
`--n-models` models of the library, as in `cmscan`; the GPU is chosen with `CUDA_VISIBLE_DEVICES`:

    infernal-gpu search --cm-lib Rfam.cm --n-models 4227 --fasta genome.fa \
        --infernal-bin infernal-1.1.5/src --out-dir run1

Sensitive search behind Infernal's HMM filters, with the CM stages on the GPU. It needs a second
copy of Infernal 1.1.5, patched once so that it writes out the envelopes that pass the filters:

    curl -LO http://eddylab.org/infernal/infernal-1.1.5.tar.gz
    tar xf infernal-1.1.5.tar.gz && mv infernal-1.1.5 infernal-envdump
    infernal-gpu patch-infernal infernal-envdump
    (cd infernal-envdump && ./configure && make)
    infernal-gpu hybrid --cm models.cm --fasta targets.fa --filter relaxed --gpu 0 --out-dir run2 \
        --envdump-cmsearch infernal-envdump/src/cmsearch --infernal-bin infernal-1.1.5/src

`--filter` is `default`, `mid` or `relaxed` (`--mid --Fmid 0.1`). Every command lists its options
with `--help`.

## Outputs

`calibrate` writes the model file with new `ECM` lines and everything else unchanged; it works with
`cmsearch` and `cmscan`. `search` and `hybrid` write `hits.tbl` in `cmsearch --tblout` format on the
original sequences, the same hits as `refined_hits.tsv`, the GPU candidate regions, the native
per-model `cmsearch` outputs and `summary.json`.

## Benchmark manifests

Reproducibility manifests for the manuscript benchmarks are included in `benchmarks/`:

- `benchmarks/aa_fit_118_panel.json`: pre-registered 118-model Rfam 15.0 panel for `AA-Fit` / `AA-Fit+`
  (38 major-atom models with atom ≥ 5%, 20 moderate-atom models with 2–5%, and 60 atom-free controls).
- `benchmarks/real_genome_accessions.tsv`: all 160 NCBI genome assembly accessions used in the
  real-genome tRNA sensitivity benchmark (25 Asgard/DPANN archaea and 135 jumbo phages).

## Test

Unit tests for `AA-Fit` / `AA-Fit+` and the benchmark manifests run locally without a GPU:

    python3 -m unittest discover -s tests

Full GPU + Infernal integration test (about a minute; `pytest tests` also works):

    INFERNAL_BIN=infernal-1.1.5/src python tests/test_infernal_gpu.py

The integration test calibrates two models and compares their E-value thresholds with `cmcalibrate`,
then searches a genome slice and compares every hit with `cmsearch --nohmm`. Its data are files
from the Infernal 1.1.5 tutorial.

## Recalibrated Rfam

`Rfam15.0_recalibrated_16Mb.cm.gz`, attached to the [latest release](https://github.com/void-echo/infernal-gpu/releases/latest),
is Rfam 15.0 with every model calibrated by `infernal-gpu calibrate` on 16 Mb of random sequence (seed 181);
only the `ECM` lines differ from the distributed file. Use it with `cmsearch` or `cmscan` as usual.

## Citation and license

If you use Infernal-GPU in your research, please cite:

> Wang, D., Jin, J., Qiao, J., Wei, L., Wu, S., & Liu, Q. (2026). Infernal-GPU: accurate E-values
> and sensitive covariance-model search for structured RNAs. *bioRxiv*,
> https://doi.org/10.64898/2026.11.15.766754

```bibtex
@article{wang2026infernalgpu,
  author  = {Wang, Ding and Jin, Junru and Qiao, Jianbo and Wei, Leyi and Wu, Shu and Liu, Qiang},
  title   = {Infernal-GPU: accurate E-values and sensitive covariance-model search for structured RNAs},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.11.15.766754}
}
```

Infernal-GPU is distributed under the BSD 3-Clause license (`LICENSE`).
