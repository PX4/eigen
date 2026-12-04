# Formatting And CI

Use the checked-out configuration as the source of truth. [`.gitlab-ci.yml`](../.gitlab-ci.yml) defines stages and
includes; [`ci/*.gitlab-ci.yml`](../ci) and [`ci/scripts/`](../ci/scripts) define the actual jobs. This guide covers
what a change needs from CI and how to run the same checks locally. [`ci-internals.md`](ci-internals.md) explains how
the jobs work inside: test selection, the pass cache, and artifact handling. [`docs.md`](docs.md) covers the blocking
documentation job.

Default merge request pipelines run a limited smoke test matrix. Recommend `affected-tests` with the relevant `*-tests`
platform labels, or `affected-tests` with `all-platforms` when the change needs coverage on every platform that runs the
affected tests. `affected-tests` runs every test the diff can reach (the *affected tests*). GPU, SME, and AVX512-FP16
coverage needs additional labels, listed in the platform table below. The `docs-build` label runs the blocking
documentation job, which no default merge request pipeline runs. A green default merge request pipeline is not proof
that every supported configuration was exercised.

A pipeline is evidence only for the commit it ran on. After a push, amend, or rebase, check which SHA the pipeline and
the merge request point at before citing either. A green run on a superseded revision proves nothing about the current
head. Likewise, a reported failure should be reproduced at the current head.

Three things to know when reading a test report:

1. A job that failed and then passed on retry still reports the failed first attempt and exits 42, which shows as a
   soft warning. A green pipeline that shows a failed test is reporting a flaky test, not a regression.
2. The merge request widget can show a *comparison* only if the base branch has a report for the same job name.
   Default-branch pushes run only a small subset of jobs, so most jobs show a summary with no comparison.
3. In merge request pipelines, the Linux test jobs skip a test if an earlier merge request pipeline ran the same binary
   in the same environment and the test passed on its first attempt. A test count that falls between pipelines, or a
   test job that reports "No tests were found", is therefore expected rather than a regression. Scheduled and web
   pipelines never skip tests, and setting `EIGEN_CI_TEST_CACHE: "off"` in a job opts it out.

Build jobs also restore a ccache pool. [`ci-internals.md`](ci-internals.md#the-ccache-pool) explains how it is keyed and
why a merge request pipeline cannot read every pool.

## Test Tiers On Merge Requests

Three tiers, in increasing cost:

| Tier | Trigger | What runs |
|---|---|---|
| smoke | every merge request with neither label below | the fixed list in [`cmake/EigenSmokeTestList.cmake`](../cmake/EigenSmokeTestList.cmake), usually one part per test, at baseline ISA on x86-64, aarch64 and riscv64, under gcc and clang, plus MSVC 14.44 x64 cross-compiled on Linux |
| affected | `affected-tests` label | every test the diff can reach, all parts, on x86-64 (gcc AVX2, clang baseline) and aarch64 (gcc, clang), plus any platform the diff or a `*-tests` label selects |
| full | `all-tests` label (needs the user's explicit permission; rule 8 in [`AGENTS.md`](../AGENTS.md#non-negotiable-rules)) | the whole suite across the entire compiler and ISA matrix, minus the NVHPC pair below |

One configuration sits outside all three tiers: the NVHPC (`nvc++`) build and test jobs. The `nvc++` frontend is so slow
that the two NVHPC builds alone once took roughly a quarter of the project's hosted-runner minutes. They run on
schedules, web pipelines, and merge requests labeled `nvhpc-tests`. That label works without any other label, and the
smoke jobs still run alongside it. When a change plausibly affects `nvc++`, recommend `nvhpc-tests` rather than waiting
for the scheduled run to find it. Like `all-tests`, the label requires explicit user permission. A web pipeline is no
substitute on a merge request: it needs the branch in `libeigen/eigen` and runs the full tier as well. The NVHPC jobs
are `allow_failure: true` while their builds cannot finish within the 3 h job limit. A red NVHPC job is therefore only
a warning. When you report on an `nvhpc-tests` run, read the failing tests in the job logs, not the pipeline status.

The job `test:linux:lapack` also sits outside the tiers. It runs reference LAPACK's test drivers and the Fortran BLAS
tests against Eigen's BLAS and LAPACK libraries, and it is the only job with a Fortran compiler. It runs on schedules,
web pipelines and default-branch pushes. In the `libeigen` project, it also runs on merge requests that change any of
these:

- `lapack/`, `blas/`, or `Eigen/src/Core/products`;
- the decompositions the libraries wrap, and the QR factorizations inside the SVD drivers;
- the triangular solves, and the in-place triangular inverse in `TriangularInPlace.h`;
- the job itself.

Merge request pipelines in a fork do not get the job, because a fork need not offer the 2xlarge runner it uses. When a
merge request changes numerics that reach those libraries from another path, such as a packet kernel, recommend the
`lapack-tests` label. The job fails on any failure beyond `lapack/testing_allowed_failures.txt`;
[`lapack/README.md`](../lapack/README.md) records how to update that file.

The pair `build:linux:cross:x86-64:gcc-10:novec` and `test:linux:x86-64:gcc-10:novec:{official,contrib}` builds and
runs the whole suite with `EIGEN_TEST_NO_EXPLICIT_VECTORIZATION`, which compiles the tests with `EIGEN_DONT_VECTORIZE`.
That sets `EIGEN_MAX_ALIGN_BYTES` to 0, and no other job does: every other configuration has packet types and aligned
buffers. Code that is compiled only when `EIGEN_MAX_ALIGN_BYTES == 0` is therefore tested nowhere else.
`gemv_static_vector_if` once returned a null buffer in that case, and `nomalloc` failed without vectorization only.
The pair runs where the full-suite jobs do: schedules that are not GPU-scoped, web pipelines, and merge requests labeled
`all-tests`, so the full tier includes it. The smoke and affected tiers never build it; when a change touches code that
depends on `EIGEN_MAX_ALIGN_BYTES` or `EIGEN_DONT_VECTORIZE`, recommend `all-tests` or run the configuration locally.

The affected tier exists because the smoke list is only a sample. It is broad but shallow: for a change confined to one
module, it runs only the parts of the related tests that the list names, usually one per test. Use `affected-tests`
for depth, then choose platform labels for the compilers and backends the change can affect. For a shared-header
change needing broad platform coverage, recommend `affected-tests` with `all-platforms`. The affected tier already
expands to the full suite when needed.

The tiers do not stack: `affected-tests` and `all-tests` each turn off the smoke jobs. The MSVC smoke pair is the
exception: it runs in every tier, because the native Windows jobs use an older toolset. The affected tier's four
unconditional jobs use the smoke compilers, gcc-10 and clang-14, on x86-64 and aarch64. Two smoke configurations run in
the affected tier only with a label: riscv64 (`rvv-tests` or `all-platforms`), and x86-64 gcc at baseline ISA
(`sse-tests` or `all-platforms`), because the unconditional gcc job builds for AVX2.

[`scripts/affected_tests.py`](../scripts/affected_tests.py) chooses the affected tests in the `select:tests` job. Run it
locally the same way CI does:

```bash
python3 scripts/affected_tests.py --base-sha $(git merge-base origin/master HEAD)
```

The script follows the textual `#include` graph and ignores preprocessor guards. Its selection is therefore a strict
superset of the real compile dependencies, and it never drops an affected test. Eigen is header-only, and the umbrella
headers (public module headers such as `Eigen/Core`) are hubs of the include graph. A change under `Eigen/src/Core`
therefore typically reaches every test, and the script falls back to the full suite. That is the correct answer, not a
failure. Changes to CMake, `ci/scripts/`, `ci/docker/`, or the BLAS/LAPACK shims also force the full suite. Changes to
the `ci/*.gitlab-ci.yml` files, or to the clang-tidy and lint images under `ci/tidy/` and `ci/lint/`, select no tests.

### Platform-Triggered Configurations

Every job in the default smoke test matrix builds at baseline ISA, so the smoke tier never compiles a change under
`Eigen/src/Core/arch/AVX512` with AVX-512 enabled. The `affected-tests` tier adds platforms beyond its four
unconditional jobs when either of two independent triggers fires:

- **the diff**, when a `rules:changes:` entry matches the backend directory. This is automatic and the common case.
- **a label**, read from `$CI_MERGE_REQUEST_LABELS`. The include graph decides *which tests* run; the labels decide
  *where* they run, independently of the graph. Use a label to run the affected tests on a platform the diff does not
  trigger: a `Core` change on ppc64le, or a `Geometry` change on Windows.

| Backend directory | Label | Added configuration | In `all-platforms` |
|---|---|---|---|
| `arch/SSE` | `sse-tests` | x86-64 gcc-10 baseline, AVX, and AVX-512DQ | yes |
| `arch/AVX` | `avx-tests` | x86-64 gcc-10 AVX and AVX-512DQ | yes |
| `arch/AVX512` | `avx512-tests` | x86-64 gcc-10 AVX-512DQ | yes |
| `arch/AVX512/*FP16*` | `avx512-tests` | the split clang-19 AVX512-FP16 compile builds | no |
| `arch/NEON` | `neon-tests` | 32-bit arm (aarch64 already runs unconditionally) | yes |
| `arch/AltiVec` | `altivec-tests` | ppc64le gcc-14, under qemu | yes |
| `arch/LSX` | `lsx-tests` | loongarch64 gcc-14, under qemu | yes |
| `arch/RVV10` | `rvv-tests` | riscv64 gcc-15, on the native runner | yes |
| `arch/SVE` | `sve-tests` | SVE cross builds and test runs at 128, 256 and 512 bits under qemu | yes |
| `arch/SME` | `sme-tests` | the full SME build, compile-only | no |
| — | `windows-tests` | MSVC 14.29 x64 baseline | yes |
| `arch/GPU`, the `Half.h`/`BFloat16.h` scalar headers, the `GpuHipCuda*.inc` alias files and `GpuRuntime.h`, `cmake/EigenTesting.cmake` and `cmake/EigenGpuTesting.cmake`, the `contrib/Eigen/GPU` module, the Tensor `*Gpu*.h` headers, the GPU tests and their harness headers (`.rules:libeigen:gpu` in [`ci/common.gitlab-ci.yml`](../ci/common.gitlab-ci.yml) has the exact list) | `gpu-tests` | the CUDA build and test jobs | no |

Several labels together select the union of their platforms: `neon-tests` with `altivec-tests` runs 32-bit arm and
ppc64le and nothing else. Apart from `gpu-tests`, none of them does anything without `affected-tests`. `all-platforms`
is shorthand for every row that *runs the affected tests*. The three rows marked "no" ignore which tests are affected
and compile the whole suite. `all-platforms` does not add them; name each row's own label. So `all-platforms` on a
one-line change never starts hours of whole-suite compilation.

Rows worth knowing before relying on them:

- A wider x86 configuration also compiles the narrower backends' headers, so the SSE row adds three builds.
  AVX512-FP16 headers are guarded by `EIGEN_VECTORIZE_AVX512FP16`, so an AVX-512DQ build does not parse them. The
  `*FP16*` row is compile-only because no current runner can execute those instructions.
- SVE is a fixed-length backend, so each vector length is a separate build with different fold counts and transpose
  networks. `test/sve_vector_length` fails the run when a binary runs at a different length than it was built for.
  Without that test, such a mismatch would compute wrong answers while the suite passes.
- Windows has no `changes:` trigger. The problems MSVC catches, such as template instantiation limits,
  `EIGEN_STRONG_INLINE` behavior, and optimizer heap exhaustion, can come from anywhere in the library. A label
  (`windows-tests` or `all-platforms`) is therefore the only way to run the affected tests on Windows, and only MSVC
  x64 at baseline ISA is wired up. Without such a label, Windows coverage is the smoke list, built by the MSVC
  cross-compiled smoke pair. The 32-bit, AVX2 and AVX-512DQ Windows configurations remain in `all-tests`.
- No affected-tier configuration enables CUDA, HIP or SYCL. A diff confined to GPU test sources would therefore select
  targets that no host build defines, and the pipeline would pass without running anything. Changes to those paths add
  the existing CUDA jobs instead. These build `buildtests_gpu` and run every test with the `gpu` CTest label, so they
  cover the whole GPU suite, not just the affected tests.
- `arch/ZVector`, `arch/MSA`, `arch/HVX` and the `arch/SYCL` backend have no matching test configuration. A change
  there runs only the four unconditional jobs, so the pipeline passes without testing the change.
  `gpu-tests` does not help either, because the GPU jobs it adds are all CUDA or ROCm.

The CUDA matrix has two parts. GitLab's SaaS T4 runners (sm_75) run CUDA 11.8 with gcc-10 and clang-14. The project's
L4 runner (sm_89) runs CUDA 12.6 with gcc-13 and clang-19, plus CUDA 13.3 with gcc-13. The ROCm job is build-only. The
`.cu` tests are compiled with CMake's CUDA language support, configured once in
[`cmake/EigenGpuTesting.cmake`](../cmake/EigenGpuTesting.cmake). `nvc++` and clang-as-CUDA-on-Windows cannot use that
language support, so they compile the tests as C++ instead.

The Linux CUDA test jobs are `allow_failure: true`, so a red GPU job shows as a warning, and a green pipeline is not
evidence that the GPU tests passed. When a merge request touches any path in the GPU row, therefore:

- Apply `gpu-tests`, and also `affected-tests` when the merge request changes shared headers.
- Name the GPU jobs that ran, and their status, in the description.
- After rebasing onto another change that touches GPU paths, re-run the L4 jobs.

A scheduled pipeline with `EIGEN_CI_SCHEDULE_SCOPE` set to `gpu` runs only these jobs. A second, cheaper GPU schedule
uses this setting to run alongside the weekly full run.


## Worktree-Safe Formatting

Inspect `git status --short` before formatting and preserve unrelated changes. Eigen requires exactly
`clang-format-17`. The version is pinned in [`ci/lint/Dockerfile`](../ci/lint/Dockerfile), which builds a static
clang-format 17.0.6 from the LLVM release. CI checks only the lines a merge request changes. The tree is not uniformly
clang-format-17 clean: formatting whole files rewrites `> >` closers in a couple of dozen headers. So format the diff:

```bash
git clang-format --binary clang-format-17 --force <base-sha> -- path/to/file.cpp path/to/header.h
git clang-format --binary clang-format-17 --diff <base-sha> -- path/to/file.cpp path/to/header.h
clang-format-17 -i path/to/new-file.h
clang-format-17 --dry-run --Werror path/to/new-file.h
```

Inspect the selected files' diffs first: every change being formatted must belong to the task. `--force` permits
unstaged edits; without it, files that need formatting must be staged or committed first. Format task-created files
with the whole-file commands above, because untracked files are absent from the Git diff. `git clang-format` exits 1
when it makes or reports formatting changes; rerun the `--diff` check after applying them.

`.clang-format` intentionally disables include sorting and registers Eigen-specific macros and attributes. Do not
reorder includes or restyle those macros manually.

[`scripts/format.sh`](../scripts/format.sh) rewrites every matching file in the tree in parallel. Run it only when the
worktree is clean and a whole-tree pass is intentional. Review `git diff` afterward in either case.

## Local Checks

Run checks relevant to the changed files and report unavailable tools:

```bash
codespell --config setup.cfg path/to/changed-file
reuse lint
python3 scripts/check_style.py --diff <base-sha>
python3 scripts/clang_tidy_hook.py --diff <base-sha>   # needs clang-tidy
python3 scripts/check_agent_guides.py                  # after moving a file or editing a guide
```

The first two Python scripts report only on the lines a change adds, and both are advisory. `check_style.py` covers the
conventions clang-tidy cannot express: comment verbosity, and the declaration forms that `.clang-tidy` has
`CustomChecks` queries for but does not enable yet (see its commented-out block). It also flags the documentation
constructs that fail the blocking documentation job; see [`docs.md`](docs.md). `clang_tidy_hook.py` runs
clang-tidy itself, limited to added lines with `--line-filter`. It needs no build directory. Instead it generates a
driver source file that includes the module's umbrella header and then the edited `Eigen/src` header, as
`ci/scripts/run-clang-tidy.sh` does for merge requests. It skips silently when clang-tidy is not installed, and shows
the user a non-blocking notice when a file's translation unit does not compile.

Claude Code and Codex sessions run both scripts automatically, through the hooks registered in
`.claude/settings.json` and `.codex/hooks.json`. Codex runs project hooks only after the user has trusted them with
`/hooks`. [`scripts/agent_hooks.py`](../scripts/agent_hooks.py) translates each harness's payload and reply. The
hooks fire at two points:

- **After a file edit.** Both scripts check the lines the edit added. Under Claude Code, `clang_tidy_hook.py` runs
  in the background, because parsing a module takes 10–30 s. Its findings arrive as a reminder after the edit has
  returned, and they name the file they apply to.
- **After a shell command that committed.** Both scripts check the lines the commit added. A file changed through
  the shell (`sed -i`, a heredoc, `git apply`) fires no edit hook, so the commit is the first point at which a hook
  sees those lines. Findings the edit hook already reported appear again here. Each hook reports a commit once,
  and skips merge commits. `clang_tidy_hook.py` lints the work tree, so it skips a file edited again since the
  commit. It also stops after eight files, to stay inside the hook's time limit. A notice names the files it left
  out.

With another harness, or before committing a file that was changed through the shell, run the two `--diff` commands
above by hand. After changing a hook script, run its unit tests:
[`scripts/test_check_style.py`](../scripts/test_check_style.py),
[`scripts/test_clang_tidy_hook.py`](../scripts/test_clang_tidy_hook.py) and
[`scripts/test_agent_hooks.py`](../scripts/test_agent_hooks.py); `checkformat:lint` runs them too.

[`scripts/check_agent_guides.py`](../scripts/check_agent_guides.py) checks the guidance itself: every relative link
and every repository path that `AGENTS.md`, a guide under `.agents/`, or a pointer under `.claude/` names must exist.
It is blocking in `checkformat:lint`. When a change moves or deletes a file that a guide names, update the guide in
the same merge request.

The whole-tree codespell invocation used by CI can expose pre-existing findings. Do not modify unrelated files merely to
make a local broad scan clean.

`checkformat:lint` runs clang-format, codespell, REUSE, the guidance check, and the Python helper tests through
[`ci/lint/lint.sh`](../ci/lint/lint.sh), with `vermin` checking that the helpers still run on Python 3.12. REUSE, the
guidance check, and the helper tests are blocking. A clang-format or codespell failure alone only marks the job as a
warning, and any failure in `checkformat:clangtidy` is also only a warning. Treat their diagnostics as review findings
anyway.

Source files carry the inline SPDX header that [`conventions.md`](conventions.md) records. Files that cannot carry
one need coverage in [`REUSE.toml`](../REUSE.toml). The repository helper scans tracked files by default, so pass new
files to it explicitly:

```bash
python3 scripts/add_spdx_headers.py --paths path/to/new-file.cpp
```

## Compiler Warnings

Test builds compile with the warning set in the top-level [`CMakeLists.txt`](../CMakeLists.txt) (`-Wall -Wextra`,
`-Wshorten-64-to-32`, `-Wdouble-promotion`, `-Wundef`, `-Wshadow`, among others), and no job fails on a warning. A
new warning therefore turns up only in a build log. Do not add a warning. When a new warning is a compiler false
positive, keep the code and say so in the merge request rather than suppressing it. Read the build-job logs of the
merge request pipeline, and compare them against a scheduled or web pipeline on the target branch. Those pipelines run
every build job, while default-branch pushes run only a few.
[`scripts/ci_warning_diff.sh`](../scripts/ci_warning_diff.sh) does the comparison:

```bash
scripts/ci_warning_diff.sh <mr-iid>                            # needs glab and python3
scripts/ci_warning_diff.sh <base-pipeline-id> <mr-pipeline-id>
```

Given a merge request, the script prefers a pipeline at the merge request's base commit. When none ran there, it
falls back to the newest scheduled pipeline, which can be days older, and says so: the master changes in between then
show up in the diff. It normalizes away what differs between two runs of the same warning (line numbers, timestamps,
the checkout prefix, the `:affected` job suffix), so a line marked `>` is a warning that only the merge request
pipeline has. A warning in a changed file that appears on both sides can still come from a changed line, so check
those as well. The default merge request pipeline builds only the smoke targets. Most warnings below appear only in
configurations that the `affected-tests` labels enable.

Many warnings show up in only one configuration, so an x86-64 build that compiles cleanly proves little:

- 32-bit ARM, where `Index` is `int`: a `StorageIndex` of `long long` that is narrowed to `Index`
  (`-Wshorten-64-to-32`), and a comparison of an unsigned `StorageIndex` with `Index` (`-Wsign-compare`).
- Clang with a `long double` scalar or reference: `-Wdouble-promotion`, including from direct initialization
  `T x(0.5)`. Write `T(0.5)`.
- An `int` index type, as in Tensor contractions, which instantiate the GEMM/GEMV kernels with `Index = int`:
  narrowing inside kernels written against `Eigen::Index`.
- gcc-10 (`-Wdeprecated-copy`, `-Wignored-attributes` on packet template arguments), MSVC (`C4xxx`), and nvcc
  (`#177-D` for unused entities in a test split).

Each build log prints its configure line (`+++ cmake -G Ninja ...`); rerun it locally, without the sccache launcher
and emulator arguments, to reproduce a job's warnings. `-fsyntax-only` with the commands from
`compile_commands.json` reports the same front-end warnings and needs no target libraries. To convert
`StorageIndex` to `Index`, use `internal::convert_index<Index>(x)`, or follow the local file's idiom. A warning from
a third-party build, such as Doxygen's own sources, is outside a change's scope.

## Clang-Tidy

Lint an implementation header with the CI driver below, not by running clang-tidy on it directly. The driver compiles
the header through its public umbrella header.

```bash
cmake -G Ninja -S . -B .tidy-build \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DEIGEN_BUILD_TESTING=ON
ci/scripts/run-clang-tidy.sh <base-sha> .tidy-build
```

`checkformat:clangtidy` runs clang-tidy 18 from [`ci/tidy/Dockerfile`](../ci/tidy/Dockerfile). The driver examines files
committed between `<base-sha>` and `HEAD`; a file whose only edits are uncommitted is not checked. Eigen's `.clang-tidy`
policy is authoritative. Do not apply generic `modernize-*` or `cppcoreguidelines-*` rewrites in bulk.

When a module includes a third-party header that the machine does not have installed, such as `<cuda_runtime.h>` in
`contrib/Eigen/src/GPU` or `<cholmod.h>` in `CholmodSupport`, the module is still checked, but clang parses a
truncated translation unit. The driver therefore marks the file's log heading `— partial: <header> is not installed`
and reports that file's findings without failing the job. Installing the dependency gets the module checked in full.
For CUDA, both the driver and `clang_tidy_hook.py` look under `CUDAToolkit_ROOT`, `CUDA_HOME`, `CUDA_PATH`, then
`/usr/local/cuda`. An unresolved *in-tree* include is a defect in the change and stays a hard error.

The driver does not include an edited header under `arch/<ISA>/` directly, except under `arch/Default/`. Such a header
parses only under the `-march`/`-mcpu` flag that selects its backend, and this job does not pass one. The job lints it
only when the host target already selects the backend, as the x86-64 runner does for SSE2. Otherwise the log heading
names the backend that went unchecked. Validate a change to such a header with a build that enables the ISA rather than
relying on this job.

Some headers are compiled only when the user turns on an optional backend. For example, `Eigen/LU` includes
`PartialPivLU_LAPACKE.h` only if `EIGEN_USE_LAPACKE` is defined, and the header does not compile without it. For such
a header the driver defines the macro before including the module, and the log heading shows it:
`=== Eigen/src/LU/PartialPivLU_LAPACKE.h (via Eigen/LU) [with EIGEN_USE_LAPACKE] ===`. The same applies to the other
`*_LAPACKE.h` headers, the `*_BLAS.h` headers, `Assign_MKL.h`, `ThreadedSparseProduct.h` and the GPU module. Eigen
ships its own `lapacke.h` and `blas.h`, so the LAPACKE and BLAS headers are checked in full. `Assign_MKL.h` needs
`<mkl.h>`, which the CI image does not have, so it is checked partially. To see which macros a header gets, run
`python3 scripts/clang_tidy_hook.py --gate-macros Eigen/LU Eigen/src/LU/PartialPivLU_LAPACKE.h`.

For a split test, the driver checks only the parts that compile the added lines, and lists the parts it left out
beside the file name. When a cap on the number of parts leaves some out, the run names them rather than reporting the
file clean. [`ci-internals.md`](ci-internals.md) explains how the parts are chosen.

## Before Review

1. Inspect `git diff` and `git diff --check`.
2. Format and check the task's changed lines and new files using the Worktree-Safe Formatting recipes above.
3. Run the focused builds and tests documented in [`testing.md`](testing.md).
4. Run applicable spelling, REUSE, and clang-tidy checks.
5. Check the build logs for new compiler warnings, as described under Compiler Warnings above, including the
   configurations where `Index` or `StorageIndex` has a different width.
6. When the change touches Doxygen markup, a documented name, a module `README`, or a snippet, apply the `docs-build`
   label. The recommended test labels do not trigger the documentation job; [`docs.md`](docs.md) records its
   coverage and validation requirements.
7. State what ran, what did not run, and why. Do not claim coverage from jobs or hardware that were unavailable.
