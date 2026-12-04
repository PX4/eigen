// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_GENERAL_MATRIX_MATRIX_H
#define EIGEN_GENERAL_MATRIX_MATRIX_H

// IWYU pragma: private
#include "../InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

template <typename LhsScalar_, typename RhsScalar_>
class level3_blocking;

// Coalesce two heap packing buffers so glibc's dynamic thresholds learn the whole workspace size (#3201).
// Leave stack allocations and caller-provided buffers on their existing paths.
template <typename LhsScalar, typename RhsScalar>
class gemm_packing_space {
  LhsScalar* m_blockA;
  RhsScalar* m_blockB;
  aligned_stack_memory_handler<unsigned char> m_storage;
  aligned_stack_memory_handler<LhsScalar> m_lhs_lifetime;
  aligned_stack_memory_handler<RhsScalar> m_rhs_lifetime;

  static EIGEN_DONT_INLINE unsigned char* allocateCombined(std::size_t sizeA, std::size_t sizeB, LhsScalar*& blockA,
                                                           RhsScalar*& blockB) {
    check_size_for_overflow<LhsScalar>(sizeA);
    check_size_for_overflow<RhsScalar>(sizeB);
    // Not numext::maxi: under SYCL_DEVICE_ONLY its cl_ulong (std::size_t) specialization is not constexpr.
    constexpr std::size_t alignment = (std::max)(std::size_t{EIGEN_STACK_ALIGN_BYTES}, alignof(RhsScalar));
    const std::size_t max_bytes = (std::numeric_limits<std::ptrdiff_t>::max)();
    const std::size_t bytesA = sizeA * sizeof(LhsScalar);
    const std::size_t bytesB = sizeB * sizeof(RhsScalar);
    if (bytesA > max_bytes - (alignment - 1)) throw_std_bad_alloc();
    const std::size_t offsetB = first_multiple(bytesA, alignment);
    if (bytesB > max_bytes - offsetB) throw_std_bad_alloc();
    void* storage = scratch_malloc(offsetB + bytesB);
    void* storageB = static_cast<unsigned char*>(storage) + offsetB;
    blockA = static_cast<LhsScalar*>(storage);
    blockB = static_cast<RhsScalar*>(storageB);
    return static_cast<unsigned char*>(storage);
  }

  static unsigned char* allocate(std::size_t sizeA, std::size_t sizeB, LhsScalar*& blockA, RhsScalar*& blockB) {
    if (blockA != nullptr || blockB != nullptr || sizeA == 0 || sizeB == 0) return nullptr;
#if defined(EIGEN_ALLOCA) && !defined(EIGEN_NO_ALLOCA)
    if (sizeA <= EIGEN_STACK_ALLOCATION_LIMIT / sizeof(LhsScalar) ||
        sizeB <= EIGEN_STACK_ALLOCATION_LIMIT / sizeof(RhsScalar))
      return nullptr;
#endif
    // scratch_malloc guarantees only EIGEN_STACK_ALIGN_BYTES, or malloc's alignment when that is 0.
    constexpr std::size_t base_alignment =
        EIGEN_STACK_ALIGN_BYTES > 0 ? EIGEN_STACK_ALIGN_BYTES : alignof(std::max_align_t);
    if ((std::max)(alignof(LhsScalar), alignof(RhsScalar)) > base_alignment) return nullptr;
    return allocateCombined(sizeA, sizeB, blockA, blockB);
  }

 public:
  gemm_packing_space(std::size_t sizeA, std::size_t sizeB, LhsScalar* blockA, RhsScalar* blockB)
      : m_blockA(blockA),
        m_blockB(blockB),
        m_storage(allocate(sizeA, sizeB, m_blockA, m_blockB), 0, true),
        m_lhs_lifetime(blockA == nullptr ? m_blockA : nullptr, sizeA, false),
        m_rhs_lifetime(blockB == nullptr ? m_blockB : nullptr, sizeB, false) {}

  LhsScalar* blockA() const { return m_blockA; }
  RhsScalar* blockB() const { return m_blockB; }
};

// Runs one gebp call, as C = alpha * A' * B' when `overwrite` holds and the kernel can (gebp_kernel_overwrites), and
// as C += alpha * A' * B' otherwise. It and the loop policies are forced inline into the driver: GCC 13 otherwise
// clones a policy (IPA-SRA) with the kernel call still in it, and emits kernels that only that call's dead branches
// reach (the AVX-512 kernel's non-unit-increment ones).
template <typename Gebp, typename... Args>
EIGEN_ALWAYS_INLINE void gebp_run(std::true_type, Gebp& gebp, bool overwrite, const Args&... args) {
  if (overwrite)
    gebp(gebp_overwrite_t(), args...);
  else
    gebp(args...);
}
template <typename Gebp, typename... Args>
EIGEN_ALWAYS_INLINE void gebp_run(std::false_type, Gebp& gebp, bool, const Args&... args) {
  gebp(args...);
}

// Zeroes the rows x cols column-major result block at `res`.
template <typename Scalar, typename Index>
void gemm_zero_result(Scalar* res, Index rows, Index cols, Index resIncr, Index resStride) {
  using Block = Matrix<Scalar, Dynamic, Dynamic, ColMajor>;
  if (resIncr == 1 && resStride == rows)
    Map<Matrix<Scalar, Dynamic, 1>>(res, rows * cols).setZero();
  else if (resIncr == 1)
    Map<Block, 0, OuterStride<>>(res, rows, cols, OuterStride<>(resStride)).setZero();
  else
    Map<Block, 0, Stride<Dynamic, Dynamic>>(res, rows, cols, Stride<Dynamic, Dynamic>(resStride, resIncr)).setZero();
}

// LHS-first loop order: mc -> kc -> nc. This is Eigen's usual sequential
// schedule, with a fast path that can pack RHS once for tall skinny blocking.
struct gemm_pack_lhs_first_loop_policy {
  template <typename Index, typename LhsScalar, typename RhsScalar, typename ResScalar, typename LhsMapper,
            typename RhsMapper, typename ResMapper, typename PackLhs, typename PackRhs, typename Gebp>
  static EIGEN_ALWAYS_INLINE void run(Index rows, Index cols, Index depth, Index kc, Index mc, Index nc,
                                      const LhsMapper& lhs, const RhsMapper& rhs, ResMapper& res, PackLhs& pack_lhs,
                                      PackRhs& pack_rhs, Gebp& gebp, LhsScalar* blockA, RhsScalar* blockB,
                                      ResScalar alpha, bool overwrite) {
    const bool pack_rhs_once = mc != rows && kc == depth && nc == cols;

    // For each horizontal panel of the rhs, and corresponding panel of the lhs...
    // Advance by the block just processed: i2 + mc, k2 + kc and j2 + nc can overflow a 32-bit Index.
    for (Index i2 = 0, actual_mc; i2 < rows; i2 += actual_mc) {
      actual_mc = (std::min)(mc, rows - i2);

      for (Index k2 = 0, actual_kc; k2 < depth; k2 += actual_kc) {
        actual_kc = (std::min)(kc, depth - k2);

        // OK, here we have selected one horizontal panel of rhs and one vertical panel of lhs.
        // => Pack lhs's panel into a sequential chunk of memory (L2/L3 caching)
        // Note that this panel will be read as many times as the number of blocks in the rhs's
        // horizontal panel which is, in practice, a very low number.
        pack_lhs(blockA, lhs.getSubMapper(i2, k2), actual_kc, actual_mc);

        // For each kc x nc block of the rhs's horizontal panel...
        for (Index j2 = 0, actual_nc; j2 < cols; j2 += actual_nc) {
          actual_nc = (std::min)(nc, cols - j2);

          // We pack the rhs's block into a sequential chunk of memory (L2 caching)
          // Note that this block will be read a very high number of times, which is equal to the number of
          // micro horizontal panel of the large rhs's panel (e.g., rows/12 times).
          if ((!pack_rhs_once) || i2 == 0) pack_rhs(blockB, rhs.getSubMapper(k2, j2), actual_kc, actual_nc);

          // Everything is packed, we can now call the panel * block kernel:
          gebp_run(bool_constant<gebp_kernel_overwrites<Gebp>::value>(), gebp, overwrite && k2 == 0,
                   res.getSubMapper(i2, j2), blockA, blockB, actual_mc, actual_kc, actual_nc, alpha);
        }
      }
    }
  }
};

#ifdef EIGEN_VECTORIZE_SME
// Defined in arch/SME/GeneralBlockPanelKernel.h, included after this header:
// whether the SME kernel can read this ColMajor LHS block straight from its
// source instead of a packed panel.
template <typename Scalar, typename Index>
bool sme_direct_lhs_ok(Index lhsStride, Index rows, Index depth, Index cols);
// True for the unit-stride ColMajor mapper the GEMM driver hands the packers.
template <typename Mapper>
struct sme_direct_lhs_mapper : std::false_type {};
template <typename Scalar, typename Index>
struct sme_direct_lhs_mapper<const_blas_data_mapper<Scalar, Index, ColMajor>>
    : bool_constant<!NumTraits<Scalar>::IsComplex> {};
// Runs the block on the in-place LHS when the kernel can take it; the false
// overload keeps the call out of every other instantiation.
// The in-place call, tagged to overwrite only for a kernel that can (gebp_run).
template <typename Gebp, typename... Args>
EIGEN_ALWAYS_INLINE void sme_direct_lhs_call(std::true_type, Gebp& gebp, bool overwrite, const Args&... args) {
  if (overwrite)
    gebp.run_direct_lhs(gebp_overwrite_t(), args...);
  else
    gebp.run_direct_lhs(args...);
}
template <typename Gebp, typename... Args>
EIGEN_ALWAYS_INLINE void sme_direct_lhs_call(std::false_type, Gebp& gebp, bool, const Args&... args) {
  gebp.run_direct_lhs(args...);
}
template <typename Gebp, typename ResMapper, typename LhsMapper, typename Scalar, typename ResScalar, typename Index>
EIGEN_ALWAYS_INLINE bool sme_run_direct_lhs(std::true_type, Gebp& gebp, const ResMapper& res, const LhsMapper& lhs,
                                            Index i2, Index k2, const Scalar* blockB, Index mc, Index kc, Index nc,
                                            ResScalar alpha, bool overwrite) {
  if (!sme_direct_lhs_ok<Scalar>(lhs.stride(), mc, kc, nc)) return false;
  sme_direct_lhs_call(bool_constant<gebp_kernel_overwrites<Gebp>::value>(), gebp, overwrite, res, &lhs(i2, k2),
                      lhs.stride(), blockB, mc, kc, nc, alpha);
  return true;
}
template <typename Scalar, int LhsOrder, int RhsOrder, typename Index>
bool sme_tiny_gemm(Index rows, Index cols, Index depth, const Scalar* lhs, Index lhsStride, const Scalar* rhs,
                   Index rhsStride, Scalar* res, Index resIncr, Index resStride, Scalar alpha);
// Where the tiny-result kernel beats both the coeff-based product and the packed paths, as tuned on Apple M4: short
// depths keep the coeff-based product, and a full 2 * ps x 8 result over a long depth the SME kernel. The NEON
// small-block switches pin the paths they select, so they turn it off.
template <typename Scalar, typename Index>
EIGEN_ALWAYS_INLINE bool sme_tiny_gemm_wins(Index rows, Index cols, Index depth) {
#if defined(EIGEN_SME_NO_NEON_SMALL_BLOCKS) || defined(EIGEN_SME_FORCE_NEON_SMALL_BLOCKS) || defined(EIGEN_USE_BLAS)
  EIGEN_UNUSED_VARIABLE(rows);
  EIGEN_UNUSED_VARIABLE(cols);
  EIGEN_UNUSED_VARIABLE(depth);
  return false;
#else
  const Index ps = Index(16 / sizeof(Scalar));  // scalars per NEON vector
  if (rows < 2 || cols < 2 || rows > 2 * ps || cols > 8) return false;
  if (depth < 16 && (depth < 6 || rows * cols < 24)) return false;
  return !(cols == 8 && rows > ps && depth >= 2048);
#endif
}
// Real float and double on the SME kernel take the tiny-result kernel; the false overload keeps it out of every
// other pair, including double without FEAT_SME_F64F64.
template <typename LhsScalar, typename RhsScalar>
struct sme_tiny_gemm_pair
    : bool_constant<std::is_same<LhsScalar, RhsScalar>::value &&
                    (std::is_same<LhsScalar, float>::value || std::is_same<LhsScalar, double>::value) &&
                    sme_has_gebp_kernel<LhsScalar, RhsScalar>::value> {};
template <int LhsOrder, int RhsOrder, typename Scalar, typename Index>
EIGEN_ALWAYS_INLINE bool sme_run_tiny_gemm(std::true_type, Index rows, Index cols, Index depth, const Scalar* lhs,
                                           Index lhsStride, const Scalar* rhs, Index rhsStride, Scalar* res,
                                           Index resIncr, Index resStride, Scalar alpha) {
  return sme_tiny_gemm<Scalar, LhsOrder, RhsOrder>(rows, cols, depth, lhs, lhsStride, rhs, rhsStride, res, resIncr,
                                                   resStride, alpha);
}
template <int LhsOrder, int RhsOrder, typename LhsScalar, typename RhsScalar, typename ResScalar, typename Index>
EIGEN_ALWAYS_INLINE bool sme_run_tiny_gemm(std::false_type, Index, Index, Index, const LhsScalar*, Index,
                                           const RhsScalar*, Index, ResScalar*, Index, Index, ResScalar) {
  return false;
}
template <typename Gebp, typename ResMapper, typename LhsMapper, typename Scalar, typename ResScalar, typename Index>
EIGEN_ALWAYS_INLINE bool sme_run_direct_lhs(std::false_type, Gebp&, const ResMapper&, const LhsMapper&, Index, Index,
                                            const Scalar*, Index, Index, Index, ResScalar, bool) {
  return false;
}
template <typename Scalar, typename Index>
EIGEN_ALWAYS_INLINE bool sme_small_gemm_wins(Index rows, Index cols, Index depth, bool packed_rhs);
template <typename Scalar, int LhsOrder, int RhsOrder, bool ConjLhs, bool ConjRhs, int ResInnerStride, typename Index>
EIGEN_DONT_INLINE void sme_small_gemm(Index rows, Index cols, Index depth, const Scalar* lhs, Index lhsStride,
                                      const Scalar* rhs, Index rhsStride, Scalar* res, Index resIncr, Index resStride,
                                      Scalar alpha, Scalar* blockA, Scalar* blockB);
// The test stays inline: a call into the NEON path's frame dirties stack lines the ZA path then packs into.
template <int LhsOrder, int RhsOrder, bool ConjLhs, bool ConjRhs, int ResInnerStride, typename Scalar, typename Index,
          typename Blocking>
EIGEN_ALWAYS_INLINE bool sme_run_small_gemm(std::true_type, bool overwrite, Index rows, Index cols, Index depth,
                                            const Scalar* lhs, Index lhsStride, const Scalar* rhs, Index rhsStride,
                                            Scalar* res, Index resIncr, Index resStride, Scalar alpha,
                                            Blocking& blocking) {
  if (!sme_small_gemm_wins<Scalar>(rows, cols, depth, RhsOrder == ColMajor)) return false;
  if (overwrite) gemm_zero_result(res, rows, cols, resIncr, resStride);
  const bool fits = depth <= blocking.kc() && rows <= blocking.mc() && cols <= blocking.nc();
  sme_small_gemm<Scalar, LhsOrder, RhsOrder, ConjLhs, ConjRhs, ResInnerStride>(
      rows, cols, depth, lhs, lhsStride, rhs, rhsStride, res, resIncr, resStride, alpha,
      fits ? blocking.blockA() : nullptr, fits ? blocking.blockB() : nullptr);
  return true;
}
template <int LhsOrder, int RhsOrder, bool ConjLhs, bool ConjRhs, int ResInnerStride, typename LhsScalar,
          typename RhsScalar, typename ResScalar, typename Index, typename Blocking>
EIGEN_ALWAYS_INLINE bool sme_run_small_gemm(std::false_type, bool, Index, Index, Index, const LhsScalar*, Index,
                                            const RhsScalar*, Index, ResScalar*, Index, Index, ResScalar, Blocking&) {
  return false;
}
#endif

// RHS-first loop order: nc -> kc -> mc. Used by SME to stream ColMajor result
// stores through adjacent row panels; a ColMajor LHS whose MR-row slices are
// already contiguous per depth step is read from its source (no LHS packing).
struct gemm_pack_rhs_first_loop_policy {
  template <typename Index, typename LhsScalar, typename RhsScalar, typename ResScalar, typename LhsMapper,
            typename RhsMapper, typename ResMapper, typename PackLhs, typename PackRhs, typename Gebp>
  static EIGEN_ALWAYS_INLINE void run(Index rows, Index cols, Index depth, Index kc, Index mc, Index nc,
                                      const LhsMapper& lhs, const RhsMapper& rhs, ResMapper& res, PackLhs& pack_lhs,
                                      PackRhs& pack_rhs, Gebp& gebp, LhsScalar* blockA, RhsScalar* blockB,
                                      ResScalar alpha, bool overwrite) {
    // Mirror of pack_rhs_once: reuse one full LHS panel across column blocks. The in-place read is decided per column
    // block, so a block that falls back to packing packs unless an earlier one already did.
    const bool pack_lhs_once = nc != cols && kc == depth && mc == rows;
    bool lhs_packed = false;

    // Advance by the block just processed: j2 + nc, k2 + kc and i2 + mc can overflow a 32-bit Index.
    for (Index j2 = 0, actual_nc; j2 < cols; j2 += actual_nc) {
      actual_nc = (std::min)(nc, cols - j2);

      for (Index k2 = 0, actual_kc; k2 < depth; k2 += actual_kc) {
        actual_kc = (std::min)(kc, depth - k2);

        // Pack one nc-strip of RHS and reuse it across all row panels.
        pack_rhs(blockB, rhs.getSubMapper(k2, j2), actual_kc, actual_nc);

        for (Index i2 = 0, actual_mc; i2 < rows; i2 += actual_mc) {
          actual_mc = (std::min)(mc, rows - i2);
#ifdef EIGEN_VECTORIZE_SME
          if (sme_run_direct_lhs(bool_constant<sme_direct_lhs_mapper<LhsMapper>::value>(), gebp,
                                 res.getSubMapper(i2, j2), lhs, i2, k2, blockB, actual_mc, actual_kc, actual_nc, alpha,
                                 overwrite && k2 == 0))
            continue;
#endif
          if (!pack_lhs_once || !lhs_packed) {
            pack_lhs(blockA, lhs.getSubMapper(i2, k2), actual_kc, actual_mc);
            lhs_packed = true;
          }
          gebp_run(bool_constant<gebp_kernel_overwrites<Gebp>::value>(), gebp, overwrite && k2 == 0,
                   res.getSubMapper(i2, j2), blockA, blockB, actual_mc, actual_kc, actual_nc, alpha);
        }
      }
    }
  }
};

// Whether Gemm::run_overwrite writes the result without zeroing it first (Gemm::CanOverwrite), so that assignment
// should take it instead of zeroing the destination and accumulating.
template <typename Gemm, typename = void>
struct gemm_can_overwrite : std::false_type {};
template <typename Gemm>
struct gemm_can_overwrite<Gemm, std::enable_if_t<Gemm::CanOverwrite>> : std::true_type {};

// Overwrites the result through Gemm::run_overwrite, or, for a general_matrix_matrix_product specialization without
// one, by zeroing it and accumulating with Gemm::run.
template <typename Gemm, typename = void>
struct gemm_has_run_overwrite : std::false_type {};
template <typename Gemm>
struct gemm_has_run_overwrite<Gemm, void_t<decltype(&Gemm::run_overwrite)>> : std::true_type {};
template <typename Gemm, typename Index, typename LhsScalar, typename RhsScalar, typename ResScalar, typename Blocking>
EIGEN_STRONG_INLINE void gemm_run_overwrite_impl(std::true_type, Index rows, Index cols, Index depth,
                                                 const LhsScalar* lhs, Index lhsStride, const RhsScalar* rhs,
                                                 Index rhsStride, ResScalar* res, Index resIncr, Index resStride,
                                                 ResScalar alpha, Blocking& blocking, GemmParallelInfo<Index>* info) {
  Gemm::run_overwrite(rows, cols, depth, lhs, lhsStride, rhs, rhsStride, res, resIncr, resStride, alpha, blocking,
                      info);
}
template <typename Gemm, typename Index, typename LhsScalar, typename RhsScalar, typename ResScalar, typename Blocking>
EIGEN_STRONG_INLINE void gemm_run_overwrite_impl(std::false_type, Index rows, Index cols, Index depth,
                                                 const LhsScalar* lhs, Index lhsStride, const RhsScalar* rhs,
                                                 Index rhsStride, ResScalar* res, Index resIncr, Index resStride,
                                                 ResScalar alpha, Blocking& blocking, GemmParallelInfo<Index>* info) {
  // A cooperative session needs every thread in Gemm::run, so only a sequential call returns on an empty result.
  if (info == nullptr && (rows <= 0 || cols <= 0)) return;
  gemm_zero_result(res, rows, cols, resIncr, resStride);
  if (is_identically_zero(alpha) || depth <= 0) return;
  Gemm::run(rows, cols, depth, lhs, lhsStride, rhs, rhsStride, res, resIncr, resStride, alpha, blocking, info);
}
template <typename Gemm, typename Index, typename LhsScalar, typename RhsScalar, typename ResScalar, typename Blocking>
EIGEN_STRONG_INLINE void gemm_run_overwrite(Index rows, Index cols, Index depth, const LhsScalar* lhs, Index lhsStride,
                                            const RhsScalar* rhs, Index rhsStride, ResScalar* res, Index resIncr,
                                            Index resStride, ResScalar alpha, Blocking& blocking,
                                            GemmParallelInfo<Index>* info) {
  gemm_run_overwrite_impl<Gemm>(gemm_has_run_overwrite<Gemm>(), rows, cols, depth, lhs, lhsStride, rhs, rhsStride, res,
                                resIncr, resStride, alpha, blocking, info);
}

/* Specialization for a row-major destination matrix => simple transposition of the product */
template <typename Index, typename LhsScalar, int LhsStorageOrder, bool ConjugateLhs, typename RhsScalar,
          int RhsStorageOrder, bool ConjugateRhs, int ResInnerStride, typename LhsStorage, typename RhsStorage>
struct general_matrix_matrix_product<Index, LhsScalar, LhsStorageOrder, ConjugateLhs, RhsScalar, RhsStorageOrder,
                                     ConjugateRhs, RowMajor, ResInnerStride, LhsStorage, RhsStorage> {
  using Traits = gebp_traits<RhsScalar, LhsScalar>;
  using Transposed =
      general_matrix_matrix_product<Index, RhsScalar, RhsStorageOrder == RowMajor ? ColMajor : RowMajor, ConjugateRhs,
                                    LhsScalar, LhsStorageOrder == RowMajor ? ColMajor : RowMajor, ConjugateLhs,
                                    ColMajor, ResInnerStride, RhsStorage, LhsStorage>;

  using ResScalar = typename ScalarBinaryOpTraits<LhsScalar, RhsScalar>::ReturnType;
  static constexpr bool CanOverwrite = gemm_can_overwrite<Transposed>::value;
  static EIGEN_STRONG_INLINE void run(Index rows, Index cols, Index depth, const LhsStorage* lhs, Index lhsStride,
                                      const RhsStorage* rhs, Index rhsStride, ResScalar* res, Index resIncr,
                                      Index resStride, ResScalar alpha, level3_blocking<RhsScalar, LhsScalar>& blocking,
                                      GemmParallelInfo<Index>* info = 0) {
    // transpose the product such that the result is column major
    Transposed::run(cols, rows, depth, rhs, rhsStride, lhs, lhsStride, res, resIncr, resStride, alpha, blocking, info);
  }
  // As run, but overwrites the result instead of accumulating into it.
  static EIGEN_STRONG_INLINE void run_overwrite(Index rows, Index cols, Index depth, const LhsStorage* lhs,
                                                Index lhsStride, const RhsStorage* rhs, Index rhsStride, ResScalar* res,
                                                Index resIncr, Index resStride, ResScalar alpha,
                                                level3_blocking<RhsScalar, LhsScalar>& blocking,
                                                GemmParallelInfo<Index>* info = 0) {
    gemm_run_overwrite<Transposed>(cols, rows, depth, rhs, rhsStride, lhs, lhsStride, res, resIncr, resStride, alpha,
                                   blocking, info);
  }
};

/*  Specialization for a col-major destination matrix
 *    => Blocking algorithm following Goto's paper */
template <typename Index, typename LhsScalar, int LhsStorageOrder, bool ConjugateLhs, typename RhsScalar,
          int RhsStorageOrder, bool ConjugateRhs, int ResInnerStride, typename LhsStorage, typename RhsStorage>
struct general_matrix_matrix_product<Index, LhsScalar, LhsStorageOrder, ConjugateLhs, RhsScalar, RhsStorageOrder,
                                     ConjugateRhs, ColMajor, ResInnerStride, LhsStorage, RhsStorage> {
  using Traits = gebp_traits<LhsScalar, RhsScalar>;

 private:
  using Gebp = gebp_kernel<LhsScalar, RhsScalar, Index,
                           blas_data_mapper<typename Traits::ResScalar, Index, ColMajor, Unaligned, ResInnerStride>,
                           Traits::mr, Traits::nr, ConjugateLhs, ConjugateRhs>;

 public:
  using ResScalar = typename ScalarBinaryOpTraits<LhsScalar, RhsScalar>::ReturnType;
  static constexpr bool CanOverwrite = gebp_kernel_overwrites<Gebp>::value;
  static void run(Index rows, Index cols, Index depth, const LhsStorage* lhs_, Index lhsStride, const RhsStorage* rhs_,
                  Index rhsStride, ResScalar* res_, Index resIncr, Index resStride, ResScalar alpha,
                  level3_blocking<LhsScalar, RhsScalar>& blocking, GemmParallelInfo<Index>* info = 0) {
    run_impl(false, rows, cols, depth, lhs_, lhsStride, rhs_, rhsStride, res_, resIncr, resStride, alpha, blocking,
             info);
  }
  // As run, but assigns the result instead of accumulating into it, independently of what res held before.
  static void run_overwrite(Index rows, Index cols, Index depth, const LhsStorage* lhs_, Index lhsStride,
                            const RhsStorage* rhs_, Index rhsStride, ResScalar* res_, Index resIncr, Index resStride,
                            ResScalar alpha, level3_blocking<LhsScalar, RhsScalar>& blocking,
                            GemmParallelInfo<Index>* info = 0) {
    run_impl(true, rows, cols, depth, lhs_, lhsStride, rhs_, rhsStride, res_, resIncr, resStride, alpha, blocking,
             info);
  }

 private:
  // One body for both: `overwrite` is a runtime flag, so that assignment and accumulation share one
  // instantiation.
  static EIGEN_DONT_INLINE EIGEN_GEMM_NO_CLONE void run_impl(bool overwrite, Index rows, Index cols, Index depth,
                                                             const LhsStorage* lhs_, Index lhsStride,
                                                             const RhsStorage* rhs_, Index rhsStride, ResScalar* res_,
                                                             Index resIncr, Index resStride, ResScalar alpha,
                                                             level3_blocking<LhsScalar, RhsScalar>& blocking,
                                                             GemmParallelInfo<Index>* info) {
    // A cooperative session needs every thread to pack and publish its part of A', so only a sequential call returns.
    if (info == nullptr && (rows <= 0 || cols <= 0)) return;
    // BLAS contract: if alpha == 0, the result is unchanged (and lhs/rhs need not be read); overwriting, it is zero.
    // A kernel that only accumulates or finds it does not pay, and an empty depth, overwrite by zeroing first.
    if (overwrite && (is_identically_zero(alpha) || depth == 0 || !gebp_kernel_overwrites<Gebp>::value ||
                      !gebp_overwrite_pays<Gebp>(rows, cols, depth))) {
      gemm_zero_result(res_, rows, cols, resIncr, resStride);
      overwrite = false;
    }
    if (is_identically_zero(alpha) || depth == 0) return;
#ifdef EIGEN_VECTORIZE_SME
    // A parallel session needs every thread to take the packed path; scaleAndAddTo runs tiny results on one thread.
    // The tiny-result and NEON kernels accumulate, so overwriting zeroes their result first; the tiny one runs exactly
    // when sme_tiny_gemm_wins holds.
    if (info == nullptr) {
      constexpr bool tiny_pair = sme_tiny_gemm_pair<LhsScalar, RhsScalar>::value;
      if (overwrite && tiny_pair && sme_tiny_gemm_wins<ResScalar>(rows, cols, depth))
        gemm_zero_result(res_, rows, cols, resIncr, resStride);
      if (sme_run_tiny_gemm<LhsStorageOrder, RhsStorageOrder>(bool_constant<tiny_pair>(), rows, cols, depth, lhs_,
                                                              lhsStride, rhs_, rhsStride, res_, resIncr, resStride,
                                                              alpha) ||
          sme_run_small_gemm<LhsStorageOrder, RhsStorageOrder, ConjugateLhs, ConjugateRhs, ResInnerStride>(
              bool_constant<sme_has_gebp_kernel<LhsScalar, RhsScalar>::value>(), overwrite, rows, cols, depth, lhs_,
              lhsStride, rhs_, rhsStride, res_, resIncr, resStride, alpha, blocking))
        return;
    }
#endif

    using LhsMapper = gemm_operand_mapper<LhsScalar, LhsStorage, Index, LhsStorageOrder>;
    using RhsMapper = gemm_operand_mapper<RhsScalar, RhsStorage, Index, RhsStorageOrder>;
    using ResMapper = blas_data_mapper<typename Traits::ResScalar, Index, ColMajor, Unaligned, ResInnerStride>;
    LhsMapper lhs(lhs_, lhsStride);
    RhsMapper rhs(rhs_, rhsStride);
    ResMapper res(res_, resStride, resIncr);

    Index kc = blocking.kc();                    // cache block size along the K direction
    Index mc = (std::min)(rows, blocking.mc());  // cache block size along the M direction
    Index nc = (std::min)(cols, blocking.nc());  // cache block size along the N direction

    gemm_pack_lhs<LhsScalar, Index, LhsMapper, Traits::mr, Traits::LhsProgress, typename Traits::LhsPacket4Packing,
                  LhsStorageOrder>
        pack_lhs;
    gemm_pack_rhs<RhsScalar, Index, RhsMapper, Traits::nr, RhsStorageOrder> pack_rhs;
    Gebp gebp;

#if !defined(EIGEN_USE_BLAS) && (defined(EIGEN_HAS_OPENMP) || defined(EIGEN_GEMM_THREADPOOL))
    constexpr bool kOverwrites = gebp_kernel_overwrites<Gebp>::value;
    if (info) {
      // this is the parallel version!
      int tid = info->logical_thread_id;
      int threads = info->num_threads;

      LhsScalar* blockA = blocking.blockA();
      eigen_internal_assert(blockA != 0);

      std::size_t sizeB = kc * nc;
      ei_declare_aligned_stack_constructed_variable(RhsScalar, blockB, sizeB, 0);

      // For each horizontal panel of the rhs, and corresponding vertical panel of the lhs...
      for (Index k = 0, actual_kc; k < depth; k += actual_kc) {
        actual_kc = (std::min)(kc, depth - k);  // => rows of B', and cols of the A'

        // In order to reduce the chance that a thread has to wait for the other,
        // let's start by packing B'.
        pack_rhs(blockB, rhs.getSubMapper(k, 0), actual_kc, nc);

        // Pack A_k to A' in a parallel fashion:
        // each thread packs the sub block A_k,i to A'_i where i is the thread id.

        // However, before copying to A'_i, we have to make sure that no other thread is still using it,
        // i.e., we test that info->task_info[tid].users equals 0.
        // Then, we set info->task_info[tid].users to the number of threads to mark that all other threads are going to
        // use it.
        while (info->task_info[tid].users != 0) {
          std::this_thread::yield();
        }
        info->task_info[tid].users = threads;

        pack_lhs(blockA + info->task_info[tid].lhs_start * actual_kc,
                 lhs.getSubMapper(info->task_info[tid].lhs_start, k), actual_kc, info->task_info[tid].lhs_length);

        // Notify the other threads that the part A'_i is ready to go.
        info->task_info[tid].sync = k;

        // Computes C_i += A' * B' per A'_i
        for (int shift = 0; shift < threads; ++shift) {
          int i = (tid + shift) % threads;

          // At this point we have to make sure that A'_i has been updated by the thread i,
          // we use testAndSetOrdered to mimic a volatile access.
          // However, no need to wait for the B' part which has been updated by the current thread!
          if (shift > 0) {
            while (info->task_info[i].sync != k) {
              std::this_thread::yield();
            }
          }

          gebp_run(bool_constant<kOverwrites>(), gebp, overwrite && k == 0,
                   res.getSubMapper(info->task_info[i].lhs_start, 0), blockA + info->task_info[i].lhs_start * actual_kc,
                   blockB, info->task_info[i].lhs_length, actual_kc, nc, alpha);
        }

        // Then keep going as usual with the remaining B'
        for (Index j = nc, actual_nc; j < cols; j += actual_nc) {
          actual_nc = (std::min)(nc, cols - j);

          // pack B_k,j to B'
          pack_rhs(blockB, rhs.getSubMapper(k, j), actual_kc, actual_nc);

          // C_j += A' * B'
          gebp_run(bool_constant<kOverwrites>(), gebp, overwrite && k == 0, res.getSubMapper(0, j), blockA, blockB,
                   rows, actual_kc, actual_nc, alpha);
        }

        // Release all the sub blocks A'_i of A' for the current thread,
        // i.e., we simply decrement the number of users by 1
        for (Index i = 0; i < threads; ++i) info->task_info[i].users -= 1;
      }
    } else
#endif  // !defined(EIGEN_USE_BLAS) && (defined(EIGEN_HAS_OPENMP) || defined(EIGEN_GEMM_THREADPOOL))
    {
      EIGEN_UNUSED_VARIABLE(info);

      // this is the sequential version!
      std::size_t sizeA = kc * mc;
      std::size_t sizeB = kc * nc;

      gemm_packing_space<LhsScalar, RhsScalar> packing(sizeA, sizeB, blocking.blockA(), blocking.blockB());
      ei_declare_aligned_stack_constructed_variable(LhsScalar, blockA, sizeA, packing.blockA());
      ei_declare_aligned_stack_constructed_variable(RhsScalar, blockB, sizeB, packing.blockB());

      // The SME kernel uses RHS-first order so consecutive gebp calls stream
      // through adjacent row panels of a ColMajor result. Other kernels --
      // including the scalar pairs SME does not specialize -- keep Eigen's
      // default LHS-first order.
#ifdef EIGEN_VECTORIZE_SME
      using SequentialGemmLoop = std::conditional_t<sme_has_gebp_kernel<LhsScalar, RhsScalar>::value,
                                                    gemm_pack_rhs_first_loop_policy, gemm_pack_lhs_first_loop_policy>;
#else
      using SequentialGemmLoop = gemm_pack_lhs_first_loop_policy;
#endif

      SequentialGemmLoop::run(rows, cols, depth, kc, mc, nc, lhs, rhs, res, pack_lhs, pack_rhs, gebp, blockA, blockB,
                              alpha, overwrite);
    }
  }
};

/*********************************************************************************
 *  Specialization of generic_product_impl for "large" GEMM, i.e.,
 *  implementation of the high level wrapper to general_matrix_matrix_product
 **********************************************************************************/

// overwrite: the product is assigned to dest, independently of its prior contents, instead of added to it.
template <typename Scalar, typename Index, typename Gemm, typename Lhs, typename Rhs, typename Dest,
          typename BlockingType>
struct gemm_functor {
  gemm_functor(const Lhs& lhs, const Rhs& rhs, Dest& dest, const Scalar& actualAlpha, BlockingType& blocking,
               bool overwrite = false)
      : m_lhs(lhs),
        m_rhs(rhs),
        m_dest(dest),
        m_actualAlpha(actualAlpha),
        m_blocking(blocking),
        m_overwrite(overwrite) {}

  void initParallelSession(Index num_threads) const {
    m_blocking.initParallel(m_lhs.rows(), m_rhs.cols(), m_lhs.cols(), num_threads);
    m_blocking.allocateA();
  }

  // Whether the blocking holds no preallocated buffers, so that disjoint parts of the product can run concurrently.
  bool ownsNoBuffers() const { return m_blocking.blockA() == nullptr && m_blocking.blockB() == nullptr; }

  void operator()(Index row, Index rows, Index col = 0, Index cols = -1, GemmParallelInfo<Index>* info = 0) const {
    if (cols == -1) cols = m_rhs.cols();

    if (m_overwrite) {
      gemm_run_overwrite<Gemm>(rows, cols, m_lhs.cols(), &m_lhs.coeffRef(row, 0), m_lhs.outerStride(),
                               &m_rhs.coeffRef(0, col), m_rhs.outerStride(), (Scalar*)&(m_dest.coeffRef(row, col)),
                               m_dest.innerStride(), m_dest.outerStride(), m_actualAlpha, m_blocking, info);
    } else {
      Gemm::run(rows, cols, m_lhs.cols(), &m_lhs.coeffRef(row, 0), m_lhs.outerStride(), &m_rhs.coeffRef(0, col),
                m_rhs.outerStride(), (Scalar*)&(m_dest.coeffRef(row, col)), m_dest.innerStride(), m_dest.outerStride(),
                m_actualAlpha, m_blocking, info);
    }
  }

  using Traits = typename Gemm::Traits;

 protected:
  const Lhs& m_lhs;
  const Rhs& m_rhs;
  Dest& m_dest;
  Scalar m_actualAlpha;
  BlockingType& m_blocking;
  bool m_overwrite;
};

// Whether gemm_blocking_space holds the two packing blocks itself, that is, in the stack frame of the product that
// declares it: every bound is finite, and the MaxRows * MaxDepth and MaxCols * MaxDepth coefficients of the blocks each
// fit in EIGEN_STACK_ALLOCATION_LIMIT. DenseStorage enforces that limit only on objects that own their coefficients, so
// the bounds of a Map, Ref or Block can be arbitrarily large. As there, a limit of 0 disables the check.
template <typename LhsScalar, typename RhsScalar, int MaxRows, int MaxCols, int MaxDepth>
struct gemm_blocking_is_inline
    : bool_constant<MaxRows != Dynamic && MaxCols != Dynamic && MaxDepth != Dynamic &&
                    (EIGEN_STACK_ALLOCATION_LIMIT == 0 || (std::uint64_t(MaxRows) * std::uint64_t(MaxDepth) <=
                                                               EIGEN_STACK_ALLOCATION_LIMIT / sizeof(LhsScalar) &&
                                                           std::uint64_t(MaxCols) * std::uint64_t(MaxDepth) <=
                                                               EIGEN_STACK_ALLOCATION_LIMIT / sizeof(RhsScalar)))> {};

template <int StorageOrder, typename LhsScalar, typename RhsScalar, int MaxRows, int MaxCols, int MaxDepth,
          int KcFactor = 1,
          bool InlineBlocks = gemm_blocking_is_inline<LhsScalar, RhsScalar, MaxRows, MaxCols, MaxDepth>::value>
class gemm_blocking_space;

template <typename LhsScalar_, typename RhsScalar_>
class level3_blocking {
  using LhsScalar = LhsScalar_;
  using RhsScalar = RhsScalar_;

 protected:
  LhsScalar* m_blockA = nullptr;
  RhsScalar* m_blockB = nullptr;

  Index m_mc = 0;
  Index m_nc = 0;
  Index m_kc = 0;

 public:
  level3_blocking() = default;

  inline Index mc() const { return m_mc; }
  inline Index nc() const { return m_nc; }
  inline Index kc() const { return m_kc; }

  inline LhsScalar* blockA() { return m_blockA; }
  inline RhsScalar* blockB() { return m_blockB; }
};

template <int StorageOrder, typename LhsScalar_, typename RhsScalar_, int MaxRows, int MaxCols, int MaxDepth,
          int KcFactor>
class gemm_blocking_space<StorageOrder, LhsScalar_, RhsScalar_, MaxRows, MaxCols, MaxDepth, KcFactor,
                          true /* == InlineBlocks */>
    : public level3_blocking<std::conditional_t<StorageOrder == RowMajor, RhsScalar_, LhsScalar_>,
                             std::conditional_t<StorageOrder == RowMajor, LhsScalar_, RhsScalar_>> {
  enum {
    Transpose = StorageOrder == RowMajor,
    ActualRows = Transpose ? MaxCols : MaxRows,
    ActualCols = Transpose ? MaxRows : MaxCols
  };
  using LhsScalar = std::conditional_t<Transpose, RhsScalar_, LhsScalar_>;
  using RhsScalar = std::conditional_t<Transpose, LhsScalar_, RhsScalar_>;
  // A zero-sized fixed dimension must not declare a zero-length array, which MSVC rejects (C2229); every caller
  // returns before it touches the blocks of an empty product.
  static constexpr int SizeA = plain_enum_max(int(ActualRows) * MaxDepth, 1);
  // Realignment slack: product_triangular_matrix_matrix with a triangular rhs realigns its packed general panel
  // inside blockB up to the packet alignment (at most EIGEN_DEFAULT_ALIGN_BYTES). Sizing from EIGEN_DEFAULT_ALIGN_BYTES
  // keeps gemm_blocking_space layout identical across all translation units with matching host alignment, including
  // 2048-bit SVE, wide RVV, and EIGEN_GPUCC host passes.
  static constexpr int PacketSlack = int(EIGEN_DEFAULT_ALIGN_BYTES / sizeof(RhsScalar));
  static constexpr int SizeB = plain_enum_max(int(ActualCols) * MaxDepth, 1) + PacketSlack;

#if EIGEN_MAX_STATIC_ALIGN_BYTES >= EIGEN_DEFAULT_ALIGN_BYTES
  EIGEN_ALIGN_MAX LhsScalar m_staticA[SizeA > 0 ? SizeA : 1];
  EIGEN_ALIGN_MAX RhsScalar m_staticB[SizeB > 0 ? SizeB : 1];
#else
  EIGEN_ALIGN_MAX char m_staticA[(SizeA > 0 ? SizeA : 1) * sizeof(LhsScalar) + EIGEN_DEFAULT_ALIGN_BYTES - 1];
  EIGEN_ALIGN_MAX char m_staticB[(SizeB > 0 ? SizeB : 1) * sizeof(RhsScalar) + EIGEN_DEFAULT_ALIGN_BYTES - 1];
#endif

 public:
  gemm_blocking_space(Index /*rows*/, Index /*cols*/, Index /*depth*/, Index /*num_threads*/,
                      bool /*full_rows = false*/) {
    this->m_mc = ActualRows;
    this->m_nc = ActualCols;
    this->m_kc = MaxDepth;
#if EIGEN_MAX_STATIC_ALIGN_BYTES >= EIGEN_DEFAULT_ALIGN_BYTES
    this->m_blockA = m_staticA;
    this->m_blockB = m_staticB;
#else
    this->m_blockA = reinterpret_cast<LhsScalar*>((std::uintptr_t(m_staticA) + (EIGEN_DEFAULT_ALIGN_BYTES - 1)) &
                                                  ~std::size_t(EIGEN_DEFAULT_ALIGN_BYTES - 1));
    this->m_blockB = reinterpret_cast<RhsScalar*>((std::uintptr_t(m_staticB) + (EIGEN_DEFAULT_ALIGN_BYTES - 1)) &
                                                  ~std::size_t(EIGEN_DEFAULT_ALIGN_BYTES - 1));
#endif
  }

  void initParallel(Index, Index, Index, Index) {}

  inline void allocateA() {}
  inline void allocateB() {}
  inline void allocateAll() {}
};

template <int StorageOrder, typename LhsScalar_, typename RhsScalar_, int MaxRows, int MaxCols, int MaxDepth,
          int KcFactor>
class gemm_blocking_space<StorageOrder, LhsScalar_, RhsScalar_, MaxRows, MaxCols, MaxDepth, KcFactor, false>
    : public level3_blocking<std::conditional_t<StorageOrder == RowMajor, RhsScalar_, LhsScalar_>,
                             std::conditional_t<StorageOrder == RowMajor, LhsScalar_, RhsScalar_>> {
  enum { Transpose = StorageOrder == RowMajor };
  using LhsScalar = std::conditional_t<Transpose, RhsScalar_, LhsScalar_>;
  using RhsScalar = std::conditional_t<Transpose, LhsScalar_, RhsScalar_>;

  Index m_sizeA;
  Index m_sizeB;

 public:
  gemm_blocking_space(Index rows, Index cols, Index depth, Index num_threads, bool l3_blocking) {
    this->m_mc = Transpose ? cols : rows;
    this->m_nc = Transpose ? rows : cols;
    this->m_kc = depth;

    if (l3_blocking) {
      computeProductBlockingSizes<LhsScalar, RhsScalar, KcFactor>(this->m_kc, this->m_mc, this->m_nc, num_threads);
    } else  // no l3 blocking
    {
      Index n = this->m_nc;
      computeProductBlockingSizes<LhsScalar, RhsScalar, KcFactor>(this->m_kc, this->m_mc, n, num_threads);
      // The columns are not blocked here, so bound kc such that kc * nc fits Index.
      if (this->m_nc > 0) this->m_kc = numext::mini<Index>(this->m_kc, NumTraits<Index>::highest() / this->m_nc);
    }

    m_sizeA = this->m_mc * this->m_kc;
    m_sizeB = this->m_kc * this->m_nc;
  }

  void initParallel(Index rows, Index cols, Index depth, Index num_threads) {
    this->m_mc = Transpose ? cols : rows;
    this->m_nc = Transpose ? rows : cols;
    this->m_kc = depth;

    eigen_internal_assert(this->m_blockA == 0 && this->m_blockB == 0);
    Index m = this->m_mc;
    computeProductBlockingSizes<LhsScalar, RhsScalar, KcFactor>(this->m_kc, m, this->m_nc, num_threads);
    // The threads share one packed lhs block of rows x kc, whose rows cannot be blocked: bound kc so that
    // rows * kc fits Index.
    if (this->m_mc > 0) this->m_kc = numext::mini<Index>(this->m_kc, NumTraits<Index>::highest() / this->m_mc);
    m_sizeA = this->m_mc * this->m_kc;
    m_sizeB = this->m_kc * this->m_nc;
  }

  // The blocking buffers get the temporaries' alignment (64 bytes in SME builds, EIGEN_STACK_ALIGN_BYTES).
  void allocateA() {
    if (this->m_blockA == 0) this->m_blockA = scratch_new<LhsScalar>(m_sizeA);
  }

  void allocateB() {
    if (this->m_blockB == 0) this->m_blockB = scratch_new<RhsScalar>(m_sizeB);
  }

  void allocateAll() {
    allocateA();
    allocateB();
  }

  ~gemm_blocking_space() {
    scratch_delete(this->m_blockA, m_sizeA);
    scratch_delete(this->m_blockB, m_sizeB);
  }
};

}  // end namespace internal

namespace internal {

// Whether a GEMM of LhsScalar by RhsScalar runs in float on the converted operands and rounds each result coefficient
// once. Summed in the operand type, half by half and bfloat16 by bfloat16 round every multiply-add, or every kc block,
// to 11 or 8 significand bits (#3158).
template <typename LhsScalar, typename RhsScalar>
struct gemm_accumulates_in_float : std::false_type {};
template <>
struct gemm_accumulates_in_float<half, half> : std::true_type {};
// OpenBLAS's sbgemm already accumulates bfloat16 in float; Eigen/Core reaches it only under EIGEN_USE_BLAS.
#if !(defined(EIGEN_USE_BLAS) && defined(EIGEN_USE_OPENBLAS_BFLOAT16) && EIGEN_USE_OPENBLAS_BFLOAT16)
template <>
struct gemm_accumulates_in_float<bfloat16, bfloat16> : std::true_type {};
#endif

// blas_traits of a GEMM operand, which also sees through a cast of a real operand with direct access: the packers then
// read the operand's StorageScalar coefficients and convert them (gemm_operand_mapper), instead of the product
// materializing the cast. A scalar factor below the cast stays below it, so such an operand is materialized as before.
// So is a cast to a type whose GEMM sums in float, which would otherwise skip the rounding to that type.
// With EIGEN_USE_BLAS the cast is materialized, so that the product still reaches the external ?gemm, and so it is on
// SME, whose tiny, small and direct-packing paths read the operand in the kernel's scalar type.
template <typename Xpr, typename = void>
struct gemm_operand_traits : blas_traits<Xpr> {
  using StorageScalar = typename traits<Xpr>::Scalar;
};
#if !defined(EIGEN_USE_BLAS) && !defined(EIGEN_VECTORIZE_SME)
template <typename SrcScalar, typename DstScalar, typename NestedXpr>
struct gemm_operand_traits<
    CwiseUnaryOp<core_cast_op<SrcScalar, DstScalar>, NestedXpr>,
    std::enable_if_t<bool(blas_traits<remove_all_t<NestedXpr>>::HasUsableDirectAccess) &&
                     !bool(blas_traits<remove_all_t<NestedXpr>>::HasScalarFactor) && !NumTraits<SrcScalar>::IsComplex &&
                     !NumTraits<DstScalar>::IsComplex && !gemm_accumulates_in_float<DstScalar, DstScalar>::value>>
    : blas_traits<remove_all_t<NestedXpr>> {
  using Base = blas_traits<remove_all_t<NestedXpr>>;
  using XprType = CwiseUnaryOp<core_cast_op<SrcScalar, DstScalar>, NestedXpr>;
  using StorageScalar = SrcScalar;
  using Scalar = DstScalar;
  static constexpr bool IsComplex = false;
  static constexpr bool NeedToConjugate = false;
  static EIGEN_DEVICE_FUNC inline typename Base::ExtractType extract(const XprType& x) {
    return Base::extract(x.nestedExpression());
  }
  static EIGEN_DEVICE_FUNC inline Scalar extractScalarFactor(const XprType&) { return Scalar(1); }
};
#endif
template <typename Xpr>
struct gemm_operand_traits<const Xpr> : gemm_operand_traits<Xpr> {};

template <typename Xpr, int Order = Xpr::Flags & RowMajorBit>
struct gemm_product_workspace {
  static constexpr bool Fits =
      Xpr::MaxSizeAtCompileTime != Dynamic &&
      (EIGEN_STACK_ALLOCATION_LIMIT == 0 ||
       std::size_t(Xpr::MaxSizeAtCompileTime) <= EIGEN_STACK_ALLOCATION_LIMIT / sizeof(typename Xpr::Scalar));
  using type =
      Matrix<typename Xpr::Scalar, Fits ? Xpr::RowsAtCompileTime : Dynamic, Fits ? Xpr::ColsAtCompileTime : Dynamic,
             Fits && Xpr::RowsAtCompileTime == 1 && Xpr::ColsAtCompileTime != 1 ? RowMajor : Order,
             Fits ? Xpr::MaxRowsAtCompileTime : Dynamic, Fits ? Xpr::MaxColsAtCompileTime : Dynamic>;
};

template <typename Lhs, typename Rhs,
          bool Commutative = blas_product_is_commutative<typename Lhs::Scalar, typename Rhs::Scalar>::value>
struct gemm_product_impl;

// The column-major kernel preserves coefficient order when factors stay in the operands and alpha is one.
template <typename Lhs, typename Rhs>
struct gemm_product_impl<Lhs, Rhs, false>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, GemmProduct>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;

  template <typename Dest>
  static void evalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    run<true>(dst, lhs, rhs, Scalar(1));
  }

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    run<false>(dst, lhs, rhs, alpha);
  }

  template <typename Dest>
  static void scaleAndEvalTo(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    run<true>(dst, lhs, rhs, alpha);
  }

  template <typename Dest>
  static void subTo(Dest& dst, const Lhs& lhs, const Rhs& rhs) {
    run<false, true>(dst, lhs, rhs, Scalar(1));
  }

 private:
  template <bool Assign, bool Subtract = false, typename Dest>
  static void run(Dest& dst, const Lhs& lhs, const Rhs& rhs, const Scalar& alpha) {
    // Test factors before materializing operands: zero times a nonfinite coefficient need not be evaluated.
    if (lhs.cols() == 0 || is_identically_zero(alpha) || blas_traits<Lhs>::hasZeroScalarFactor(lhs) ||
        blas_traits<Rhs>::hasZeroScalarFactor(rhs)) {
      EIGEN_IF_CONSTEXPR (Assign) dst.setZero();
      return;
    }
    // Preserve bounded storage when it fits; oversized fixed maps still need dynamic workspaces.
    using LhsPlain = typename gemm_product_workspace<Lhs>::type;
    using RhsPlain = typename gemm_product_workspace<Rhs>::type;
    using ActualLhs = std::conditional_t<blas_traits<Lhs>::HasScalarFactor, LhsPlain, Lhs>;
    using ActualRhs = std::conditional_t<blas_traits<Rhs>::HasScalarFactor, RhsPlain, Rhs>;
    const ActualLhs& actualLhs = lhs;
    const ActualRhs& actualRhs = rhs;
    using Packed = gemm_product_impl<ActualLhs, ActualRhs, true>;
    EIGEN_IF_CONSTEXPR ((Dest::Flags & RowMajorBit) == 0) {
      EIGEN_IF_CONSTEXPR (Assign) {
        Packed::evalTo(dst, actualLhs, actualRhs);
        if (!numext::is_exactly_one(alpha)) dst = alpha * dst;
        return;
      } else if (numext::is_exactly_one(alpha)) {
        EIGEN_IF_CONSTEXPR (Subtract) {
          Packed::subTo(dst, actualLhs, actualRhs);
        } else {
          Packed::addTo(dst, actualLhs, actualRhs);
        }
        return;
      }
    }
    typename gemm_product_workspace<Product<Lhs, Rhs>, ColMajor>::type product(dst.rows(), dst.cols());
    Packed::evalTo(product, actualLhs, actualRhs);
    using AssignOp = std::conditional_t<Assign, assign_op<typename Dest::Scalar, Scalar>,
                                        std::conditional_t<Subtract, sub_assign_op<typename Dest::Scalar, Scalar>,
                                                           add_assign_op<typename Dest::Scalar, Scalar>>>;
    if (numext::is_exactly_one(alpha)) {
      call_assignment_no_alias(dst, product, AssignOp());
    } else {
      call_assignment_no_alias(dst, alpha * product, AssignOp());
    }
  }
};

template <typename Lhs, typename Rhs>
struct gemm_product_impl<Lhs, Rhs, true>
    : generic_product_impl_base<Lhs, Rhs, generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, GemmProduct>> {
  using Scalar = typename Product<Lhs, Rhs>::Scalar;
  using LhsScalar = typename Lhs::Scalar;
  using RhsScalar = typename Rhs::Scalar;

  using LhsBlasTraits = internal::gemm_operand_traits<Lhs>;
  using ActualLhsType = typename LhsBlasTraits::DirectLinearAccessType;
  using ActualLhsTypeCleaned = internal::remove_all_t<ActualLhsType>;

  using RhsBlasTraits = internal::gemm_operand_traits<Rhs>;
  using ActualRhsType = typename RhsBlasTraits::DirectLinearAccessType;
  using ActualRhsTypeCleaned = internal::remove_all_t<ActualRhsType>;

  enum { MaxDepthAtCompileTime = min_size_prefer_fixed(Lhs::MaxColsAtCompileTime, Rhs::MaxRowsAtCompileTime) };

  using lazyproduct = generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, CoeffBasedProductMode>;

  // The runtime-size heuristic comes from bug 404 and was tuned with a
  // helper program on Haswell. The threshold belongs to the kernel the GEMM
  // path would select, not to the path itself, and for the SME kernel to the
  // scalar type as well: it needs a larger product before it beats the
  // coeff-based one, by an amount that falls as the scalar widens (see
  // GeneralProduct.h). The rhs.rows() > 0 guard preserves the historical
  // empty-product path through scaleAndAddTo().
  static constexpr int kCoeffBasedThreshold =
#ifdef EIGEN_VECTORIZE_SME
      sme_has_gebp_kernel<LhsScalar, RhsScalar>::value ? sme_gemm_to_coeffbased_threshold<Scalar>::value :
#endif
                                                       EIGEN_GEMM_TO_COEFFBASED_THRESHOLD;

#ifdef EIGEN_VECTORIZE_SME
  // Second bound for the SME kernel only: a small output over a long depth.
  // The sum above grows with the depth and so never catches it, while the ZA
  // grid this kernel fills is sized by the output (see GeneralProduct.h).
  // Vector shapes are excluded -- scaleAndAddTo() routes those to GEMV, which
  // is not the path being compared here.
  static constexpr Index kCoeffBasedOutputArea = sme_has_gebp_kernel<LhsScalar, RhsScalar>::value
                                                     ? Index(EIGEN_SME_GEMM_TO_COEFFBASED_OUTPUT_AREA_THRESHOLD(Scalar))
                                                     : Index(0);

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool outputAreaBelowThreshold(const Dst& dst) {
    // rows * cols is dst.size(), which fits Index by construction.
    return dst.rows() > 1 && dst.cols() > 1 && dst.size() <= kCoeffBasedOutputArea;
  }
#endif

#ifdef EIGEN_VECTORIZE_SME
  // Whether the tiny-result kernel takes a product the coeff-based one would; the GEMM driver sees a RowMajor
  // result transposed.
  template <typename Dst>
  static EIGEN_STRONG_INLINE bool tinyKernelWins(const Dst& dst, const Rhs& rhs) {
    constexpr bool row_major = (Dst::Flags & RowMajorBit) != 0;
    return sme_tiny_gemm_pair<LhsScalar, RhsScalar>::value &&
           sme_tiny_gemm_wins<Scalar>(row_major ? dst.cols() : dst.rows(), row_major ? dst.rows() : dst.cols(),
                                      rhs.rows());
  }
#endif

  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool useRuntimeCoeffBasedProduct(const Dst& dst, const Rhs& rhs) {
    if (rhs.rows() <= 0) return false;
#ifdef EIGEN_VECTORIZE_SME
    if ((rhs.rows() + dst.rows() + dst.cols()) < kCoeffBasedThreshold || outputAreaBelowThreshold(dst))
      return !tinyKernelWins(dst, rhs);
#else
    if ((rhs.rows() + dst.rows() + dst.cols()) < kCoeffBasedThreshold) return true;
#endif
    return false;
  }

  // BLAS contract: a zero scalar factor leaves the destination unchanged and
  // neither operand need be read, so that a non-finite coefficient cannot taint
  // the result through 0 * Inf. general_matrix_matrix_product::run enforces it
  // for the GEMM path, but the coeff-based path below has no such exit and
  // would evaluate the product, so the factor is tested before the dispatch
  // rather than inside either kernel.
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool scalarFactorIsZero(const Lhs& lhs, const Rhs& rhs) {
    return scalarFactorIsZero(gemm_accumulates_in_float<LhsScalar, RhsScalar>(), lhs, rhs);
  }
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool scalarFactorIsZero(std::false_type, const Lhs& lhs,
                                                                       const Rhs& rhs) {
    return is_identically_zero(combine_scalar_factors<Scalar>(lhs, rhs));
  }
  // The float GEMM combines the factors in float, where their product may not underflow. The coefficient-based path
  // recombines them in Scalar and would then evaluate 0 * lazyProduct, so such a product takes the GEMM.
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool scalarFactorIsZero(std::true_type, const Lhs& lhs, const Rhs& rhs) {
    return numext::is_exactly_zero(float(LhsBlasTraits::extractScalarFactor(lhs)) *
                                   float(RhsBlasTraits::extractScalarFactor(rhs)));
  }

  // A factor that underflows in Scalar but not in float takes the float GEMM (see scalarFactorIsZero).
  template <typename Dst>
  static EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE bool useCoeffBasedPath(const Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    return useRuntimeCoeffBasedProduct(dst, rhs) && !is_identically_zero(combine_scalar_factors<Scalar>(lhs, rhs));
  }

  template <typename Dst>
  static void evalTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    if (scalarFactorIsZero(lhs, rhs)) {
      dst.setZero();
      return;
    }
    if (useCoeffBasedPath(dst, lhs, rhs))
      lazyproduct::eval_dynamic(dst, lhs, rhs, internal::assign_op<typename Dst::Scalar, Scalar>());
    else
      scaleAndEvalTo(dst, lhs, rhs, Scalar(1));
  }

  template <typename Dst>
  static void addTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    if (scalarFactorIsZero(lhs, rhs)) return;
    if (useCoeffBasedPath(dst, lhs, rhs))
      lazyproduct::eval_dynamic(dst, lhs, rhs, internal::add_assign_op<typename Dst::Scalar, Scalar>());
    else
      scaleAndAddTo(dst, lhs, rhs, Scalar(1));
  }

  template <typename Dst>
  static void subTo(Dst& dst, const Lhs& lhs, const Rhs& rhs) {
    if (scalarFactorIsZero(lhs, rhs)) return;
    if (useCoeffBasedPath(dst, lhs, rhs))
      lazyproduct::eval_dynamic(dst, lhs, rhs, internal::sub_assign_op<typename Dst::Scalar, Scalar>());
    else
      scaleAndAddTo(dst, lhs, rhs, Scalar(-1));
  }

  template <typename Dest>
  static void scaleAndAddTo(Dest& dst, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha) {
    scaleAndAddOrEvalTo(dst, a_lhs, a_rhs, alpha, false);
  }

  // dst = alpha * a_lhs * a_rhs, independently of dst's prior contents and, where the GEMM kernel can overwrite,
  // without zeroing it first.
  template <typename Dest>
  static void scaleAndEvalTo(Dest& dst, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha) {
    scaleAndAddOrEvalTo(dst, a_lhs, a_rhs, alpha, true);
  }

 private:
  // One body for both: `overwrite` is a runtime flag, so that assignment and accumulation share one
  // instantiation.
  template <typename Dest>
  static void scaleAndAddOrEvalTo(Dest& dst, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha, bool overwrite) {
    scaleAndAddOrEvalTo(gemm_accumulates_in_float<LhsScalar, RhsScalar>(), dst, a_lhs, a_rhs, alpha, overwrite);
  }

  // The products the GEMM kernel does not take: empty operands, zero depth and a runtime vector result, which goes to
  // GEMV. They run on the operand type also where the GEMM sums in float, so that they leave an empty product's dst
  // untouched and do not allocate. Returns whether dst is done.
  template <typename Dest>
  static bool evalWithoutGemm(Dest& dst, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha, bool overwrite) {
    if (a_lhs.rows() == 0 || a_rhs.cols() == 0) return true;
    if (a_lhs.cols() != 0 && dst.cols() != 1 && dst.rows() != 1) return false;
    // Zero depth and GEMV accumulate, so overwriting zeroes first.
    if (overwrite) dst.setZero();
    if (a_lhs.cols() == 0) return true;
    if (dst.cols() == 1) {
      typename Dest::ColXpr dst_vec(dst.col(0));
      internal::generic_product_impl<Lhs, typename Rhs::ConstColXpr, DenseShape, DenseShape,
                                     GemvProduct>::scaleAndAddTo(dst_vec, a_lhs, a_rhs.col(0), alpha);
    } else {
      typename Dest::RowXpr dst_vec(dst.row(0));
      internal::generic_product_impl<typename Lhs::ConstRowXpr, Rhs, DenseShape, DenseShape,
                                     GemvProduct>::scaleAndAddTo(dst_vec, a_lhs.row(0), a_rhs, alpha);
    }
    return true;
  }

  // dst (+)= alpha * a_lhs * a_rhs as the float product of the converted operands, rounded once into dst. The packers
  // convert the operands; only the result needs a float workspace, which goes where the packed blocks do: on the stack
  // up to EIGEN_STACK_ALLOCATION_LIMIT, and on the heap above it, also for a fixed-size result.
  template <typename Dest>
  static void scaleAndAddOrEvalTo(std::true_type, Dest& dst, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha,
                                  bool overwrite) {
    EIGEN_INTERNAL_ASSERT_SAME_ROWS(dst, a_lhs);
    EIGEN_INTERNAL_ASSERT_SAME_COLS(dst, a_rhs);
    if (evalWithoutGemm(dst, a_lhs, a_rhs, alpha, overwrite)) return;
    using Real = float;
    add_const_on_value_type_t<ActualLhsType> lhs = LhsBlasTraits::extract(a_lhs);
    add_const_on_value_type_t<ActualRhsType> rhs = RhsBlasTraits::extract(a_rhs);
    // A cast the float GEMM does not pack in place (under EIGEN_USE_BLAS or on SME) is materialized at run-time size,
    // so that a fixed-size operand does not land on the stack.
    using CastLhsXpr = std::remove_const_t<decltype(lhs.template cast<Real>())>;
    using CastRhsXpr = std::remove_const_t<decltype(rhs.template cast<Real>())>;
    using CastLhs = std::conditional_t<
        std::is_same<typename gemm_operand_traits<CastLhsXpr>::StorageScalar, Real>::value,
        Matrix<Real, Dynamic, Dynamic, (ActualLhsTypeCleaned::Flags & RowMajorBit) ? RowMajor : ColMajor>, CastLhsXpr>;
    using CastRhs = std::conditional_t<
        std::is_same<typename gemm_operand_traits<CastRhsXpr>::StorageScalar, Real>::value,
        Matrix<Real, Dynamic, Dynamic, (ActualRhsTypeCleaned::Flags & RowMajorBit) ? RowMajor : ColMajor>, CastRhsXpr>;
    CastLhs cast_lhs = lhs.template cast<Real>();
    CastRhs cast_rhs = rhs.template cast<Real>();
    // The factors combine in float, so that (s * A) * (t * B) keeps an s * t below half's range.
    Real actualAlpha =
        Real(alpha) * Real(LhsBlasTraits::extractScalarFactor(a_lhs)) * Real(RhsBlasTraits::extractScalarFactor(a_rhs));

    using FloatGemm = generic_product_impl<CastLhs, CastRhs, DenseShape, DenseShape, GemmProduct>;
    ei_declare_aligned_stack_constructed_variable(Real, acc_data, dst.size(), nullptr);
    Map<Matrix<Real, Dynamic, Dynamic, (Dest::Flags & RowMajorBit) ? RowMajor : ColMajor>> acc(acc_data, dst.rows(),
                                                                                               dst.cols());
    if (overwrite) {
      FloatGemm::scaleAndEvalTo(acc, cast_lhs, cast_rhs, actualAlpha);
    } else {
      acc = dst.template cast<Real>();
      FloatGemm::scaleAndAddTo(acc, cast_lhs, cast_rhs, actualAlpha);
    }
    dst = acc.template cast<typename Dest::Scalar>();
  }

  template <typename Dest>
  static void scaleAndAddOrEvalTo(std::false_type, Dest& dst, const Lhs& a_lhs, const Rhs& a_rhs, const Scalar& alpha,
                                  bool overwrite) {
    EIGEN_INTERNAL_ASSERT_SAME_ROWS(dst, a_lhs);
    EIGEN_INTERNAL_ASSERT_SAME_COLS(dst, a_rhs);
    using Gemm = internal::general_matrix_matrix_product<
        Index, LhsScalar, (ActualLhsTypeCleaned::Flags & RowMajorBit) ? RowMajor : ColMajor,
        bool(LhsBlasTraits::NeedToConjugate), RhsScalar,
        (ActualRhsTypeCleaned::Flags & RowMajorBit) ? RowMajor : ColMajor, bool(RhsBlasTraits::NeedToConjugate),
        (Dest::Flags & RowMajorBit) ? RowMajor : ColMajor, Dest::InnerStrideAtCompileTime,
        typename LhsBlasTraits::StorageScalar, typename RhsBlasTraits::StorageScalar>;
    if (evalWithoutGemm(dst, a_lhs, a_rhs, alpha, overwrite)) return;
    // A GEMM that cannot overwrite accumulates, so overwriting zeroes first.
    if (overwrite && !internal::gemm_can_overwrite<Gemm>::value) {
      dst.setZero();
      overwrite = false;
    }

    add_const_on_value_type_t<ActualLhsType> lhs = LhsBlasTraits::extract(a_lhs);
    add_const_on_value_type_t<ActualRhsType> rhs = RhsBlasTraits::extract(a_rhs);

    Scalar actualAlpha = combine_scalar_factors(alpha, a_lhs, a_rhs);

    using BlockingType =
        internal::gemm_blocking_space<(Dest::Flags & RowMajorBit) ? RowMajor : ColMajor, LhsScalar, RhsScalar,
                                      Dest::MaxRowsAtCompileTime, Dest::MaxColsAtCompileTime, MaxDepthAtCompileTime>;

    using GemmFunctor =
        internal::gemm_functor<Scalar, Index, Gemm, ActualLhsTypeCleaned, ActualRhsTypeCleaned, Dest, BlockingType>;

    BlockingType blocking(dst.rows(), dst.cols(), lhs.cols(), 1, true);
#ifdef EIGEN_VECTORIZE_SME
    // A result the tiny-result kernel takes is never worth a parallel session.
    if (tinyKernelWins(dst, a_rhs))
      return internal::parallelize_gemm<false>(GemmFunctor(lhs, rhs, dst, actualAlpha, blocking, overwrite),
                                               a_lhs.rows(), a_rhs.cols(), a_lhs.cols(), Dest::Flags & RowMajorBit);
#endif
    internal::parallelize_gemm<(Dest::MaxRowsAtCompileTime > 32 || Dest::MaxRowsAtCompileTime == Dynamic)>(
        GemmFunctor(lhs, rhs, dst, actualAlpha, blocking, overwrite), a_lhs.rows(), a_rhs.cols(), a_lhs.cols(),
        Dest::Flags & RowMajorBit);
  }
};

template <typename Lhs, typename Rhs>
struct generic_product_impl<Lhs, Rhs, DenseShape, DenseShape, GemmProduct> : gemm_product_impl<Lhs, Rhs> {};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_GENERAL_MATRIX_MATRIX_H
