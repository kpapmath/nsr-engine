# Prompt: run every Section 4 experiment on a GPU and report the results against all libraries

Copy everything below the line into a Claude Code session opened at the root of a fresh clone of
this repository (branch `paper-gpu-run`) on the GPU machine.

---

Run every Section 4 experiment of the NSR paper with nsr-engine 0.13.6 on this machine's GPU, then
produce the paper's tables and figures with the GPU results next to the four other libraries
(PySINDy, PySR, Operon, gplearn), a comparison with the existing CPU run, and a Markdown commentary
of the results. Commit and push the outputs to the branch `paper-gpu-run`, never to `main`.

## What is already in the repository

* `benchmarks/`: the experiment drivers. `benchmarks/rerun_v0136/` holds the orchestration:
  `lanes.sh` (the sweeps, split into lanes), `launch.py` (starts lanes detached), `progress.py`,
  `metrics.py` (every Section 4 number), `make_reports.py` (tables, figures, reports),
  `compare_runs.py` (run vs run).
* The four baseline libraries are **not rerun**. Their results are in
  `benchmarks/library_comparison/results/scale_comparison.csv` and
  `benchmarks/timeseries_comparison/results/ts_comparison.csv`, on the same cells and shared
  test sets the NSR arms use. `make_reports.py` merges them with the new NSR rows.
* The confirmatory experiment's frozen target split: `benchmarks/policy_decisive/results/target_split.csv`.
  Do not regenerate it (`phase1_split.py` must not be run).
* The CPU run of 0.13.6: every metric in `docs/paper_rerun_v0136/all_metrics_paper_vs_0136.csv`.
* The device switch: every NSR driver passes `device=$NSR_BENCH_DEVICE` to `NSREngine`
  (`cpu` | `cuda` | `mps` | `auto`; default `cpu`).

## Step 0: environment

1. Python 3.12, a fresh venv at `.venv`: `python3.12 -m venv .venv`.
2. Install a CUDA build of PyTorch that matches the driver (see pytorch.org), then
   `.venv/bin/pip install -e .` and `.venv/bin/pip install pandas scipy sympy matplotlib scikit-learn`.
   The baseline libraries (PySR, pyoperon, gplearn, PySINDy) are not needed.
3. Check: `.venv/bin/python -c "import torch, nsr_engine; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), nsr_engine.__version__)"`
   must print `True` and `0.13.6`. If it does not, stop and report.
4. Record the environment: `nvidia-smi`, the line above, `nproc`, free RAM and
   `.venv/bin/pip freeze` into `benchmarks/run_gpu/ENVIRONMENT.txt`.

## Step 1: timing pilot and go/no-go (do not skip)

The policy is a small GRU that samples one token at a time in batches of 64, and candidate scoring
runs on the CPU, so a GPU may be slower per fit than the CPU. On an Apple MPS GPU the Nguyen pilot
took 70–80 s per fit against 8–12 s on CPU. Measure it here:

```sh
for d in cpu cuda; do
  NSR_BENCH_DEVICE=$d .venv/bin/python benchmarks/nguyen.py --pilot --workers 1 \
      --out benchmarks/run_gpu/pilot/nguyen_$d.csv
done
```

Report the mean `fit_seconds` of both and the ratio. Then also time one 10M-row library fit on
`cuda` (`run_scale_comparison.py --methods nsr --rows-only 10000000 --equations product --seeds 0
--threads-per-fit 1 --out benchmarks/run_gpu/pilot/lib.csv`) and compare it with the CPU run's
median for that arm (93.5 s at 4 fits in parallel). From those ratios and the CPU run's 115
fit-hours, estimate the total GPU time.
**If the GPU is more than 1.5× slower per fit than the CPU, stop here and ask the user whether to
continue, giving the ratios and the time estimate.** Otherwise continue.

## Step 2: the full run

```sh
export NSR_BENCH_DEVICE=cuda
export NSR_RUN_DIR=$PWD/benchmarks/run_gpu
export NSR_LADDER_SEEDS="0 1 2"      # the paper's budget-ladder design (162 fits)
export NSR_LADDER_FITS=162           # for progress.py
.venv/bin/python benchmarks/rerun_v0136/launch.py 1 2 3 4 5 6
```

* Lanes 1–4 start at once; 5 and 6 wait for lanes 4 and 1 and then take over parts of the
  full-data library arm (the longest sweep). Logs go to `benchmarks/run_gpu/logs/laneN.log`.
* Each lane runs one fit at a time. Four parallel fits share the GPU; if `nvidia-smi` shows
  memory to spare and the machine has more than 8 cores, it is fine to keep all six lanes running.
* **Never edit `lanes.sh` or any driver while a lane is running.** `/bin/sh` reads the script as
  it goes; an edit once made lanes die at the end without printing `LANE n COMPLETE`, which left
  lane 6 waiting for 36 hours. To change something, let the lane finish or kill its process group
  first.
* Every 30 minutes, run `.venv/bin/python benchmarks/rerun_v0136/progress.py` and report the
  table to the user, plus any `Traceback`, `timeout`, `Killed` or `MemoryError` found in the logs.
  Check after each report that every lane is alive or has printed `LANE n COMPLETE`; a lane that is
  neither is stuck and must be investigated.
* Expected: 3,154 fits. `status=error` fits are results, not bugs (e.g. "no finite candidate on
  validation" on damped_product at 10M also happens on CPU); keep them. Do not retry failed fits.
* If a lane hits the same fatal error repeatedly (e.g. CUDA out of memory), stop that lane, fix
  the cause, and resume it: the drivers skip cells already in their CSV.

## Step 3: tables and figures against all libraries

```sh
NSR_RUN_DIR=$PWD/benchmarks/run_gpu NSR_REPORT_DIR=$PWD/docs/paper_gpu \
    .venv/bin/python benchmarks/rerun_v0136/make_reports.py
.venv/bin/python benchmarks/rerun_v0136/metrics.py | tail -1      # must print "0 mismatches"
```

This writes to `docs/paper_gpu/`:
* `REPORT_replacement.md/.docx`: Tables 4.2–4.4 and the Section 4.5/4.6 numbers with the GPU NSR
  results in place and the four libraries alongside; figures in `figures_replacement/`
  (`fig4_1.png` library comparison, `fig4_2.png` time series, `fig4_3.png` confirmatory,
  `fig4_4.png` Nguyen, `fig4_5.png` ablations).
* `REPORT_comparison.md/.docx` and `figures_comparison/`: the paper's printed values and the GPU
  run side by side.
* `NUMBER_UPDATES.md` and `all_metrics_paper_vs_0136.csv`.

Look at every figure before using it. Check in particular that Figure 4.1 and 4.2 show all five
methods and that Figure 4.3's labels (p values, error bar) are computed, not the paper's.

Then compare with the CPU run:

```sh
.venv/bin/python benchmarks/rerun_v0136/compare_runs.py \
    --a docs/paper_rerun_v0136/all_metrics_paper_vs_0136.csv --a-label "0.13.6 CPU" \
    --b docs/paper_gpu/all_metrics_paper_vs_0136.csv       --b-label "0.13.6 GPU" \
    --out docs/paper_gpu/CPU_vs_GPU.md
```

The GPU draws different random numbers from the CPU, so individual fits differ; what matters is
whether the section-level results and their conclusions agree.

## Step 4: commentary, `docs/paper_gpu/RESULTS_GPU.md`

Write the commentary as a Markdown document for the co-authors, with the tables inline and the
figures embedded from `figures_replacement/`:

1. **Setup**: GPU model, CUDA, torch, CPU cores, lanes in parallel, total fits, fit-hours,
   wall-clock time, failures and timeouts by experiment.
2. **Per section (4.2, 4.3, 4.4 small grammar and budget ladder, 4.4 confirmatory, 4.5, 4.6)**:
   * the table (from REPORT_replacement) and the figure;
   * for 4.2 and 4.3, NSR against each of the four libraries: median R2 on the clean target,
     Friedman rank, share at the noise ceiling, seconds per fit, R2 < 0 counts, and for 4.3 support
     and function recovery;
   * what the numbers say, in two to five sentences, and whether each Finding (1–9) and the 4.5/4.6
     claims hold as stated in `docs/paper_rerun_v0136/DOCX_UPDATES.md` section 3;
   * where the GPU run differs from the CPU run (from `CPU_vs_GPU.md`), and whether the
     difference changes a conclusion.
3. **Cost**: GPU seconds per fit against the CPU run and against the libraries. State plainly that
   the baselines' seconds come from CPU runs one fit at a time, so cost comparisons mix hardware.
4. **For the paper**: which version of the results (CPU or GPU) the paper should report and why,
   and a list of every DOCX_UPDATES.md item whose numbers would change if the GPU run is used.
   Follow that file's writing rule for any sentence meant for the paper: it reads as if nsr-engine
   0.13.6 were the only version.
5. **Caveats**: GPU non-determinism, concurrency effects on timing, anything that went wrong.

Report numbers from the generated files only; never estimate or round by hand beyond the
reports' precision.

## Step 5: commit and push

On branch `paper-gpu-run` (not `main`):

```sh
git add -f docs/paper_gpu/*.md docs/paper_gpu/*.csv docs/paper_gpu/figures_replacement \
        docs/paper_gpu/figures_comparison benchmarks/run_gpu/ENVIRONMENT.txt \
        benchmarks/run_gpu/PROGRESS.md
git add -f benchmarks/run_gpu/library/*.csv benchmarks/run_gpu/timeseries/*.csv \
        benchmarks/run_gpu/policy_contribution/*.csv benchmarks/run_gpu/policy_decisive/*.csv \
        benchmarks/run_gpu/referee/*.csv
git commit -m "GPU run of the Section 4 experiments (nsr-engine 0.13.6): results and report"
git push origin paper-gpu-run
```

`*.csv` and `benchmarks/` are gitignored, hence `-f`. Do not commit the `.docx` reports,
`benchmarks/run_gpu/logs/`, `benchmarks/run_gpu/library/fronts/`, `merged/` or `_figtmp/`
(large or derived). Before committing, list the staged files with their sizes and stop if
anything is over 20 MB.

## Final report to the user

What ran, total fits and failures, GPU vs CPU speed, the headline results against the four
libraries, whether any conclusion differs from the CPU run, and the paths of `RESULTS_GPU.md`,
`CPU_vs_GPU.md` and the figures.
