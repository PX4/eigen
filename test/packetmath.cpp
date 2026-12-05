// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2009 Gael Guennebaud <gael.guennebaud@inria.fr>
// Copyright (C) 2006-2008 Benoit Jacob <jacob.benoit.1@gmail.com>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#include <utility>
#include "packetmath_test_shared.h"
#include "random_without_cast_overflow.h"
#include "fp_control.h"
#include "packetmath_data_movement.h"
#include "trig_reduction_cases.h"

using internal::unpacket_traits;

template <typename Scalar, typename EnableIf = void>
struct madd_impl {
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar madd(const Scalar& a, const Scalar& b, const Scalar& c) {
    return a * b + c;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar msub(const Scalar& a, const Scalar& b, const Scalar& c) {
    return a * b - c;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar nmadd(const Scalar& a, const Scalar& b, const Scalar& c) {
    return c - a * b;
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar nmsub(const Scalar& a, const Scalar& b, const Scalar& c) {
    return Scalar(0) - (a * b + c);
  }
};

template <typename Scalar>
struct madd_impl<Scalar, std::enable_if_t<NumTraits<Scalar>::IsInteger && !std::is_same<Scalar, bool>::value>> {
  // Unsigned type at least as wide as int, so sub-int operands are not promoted
  // back to signed int (whose products/sums can overflow); results wrap modulo
  // 2^bits like the packet madd/msub ops.
  using UnsignedScalar = std::common_type_t<std::make_unsigned_t<Scalar>, unsigned>;

  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar madd(const Scalar& a, const Scalar& b, const Scalar& c) {
    return static_cast<Scalar>(static_cast<UnsignedScalar>(a) * static_cast<UnsignedScalar>(b) +
                               static_cast<UnsignedScalar>(c));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar msub(const Scalar& a, const Scalar& b, const Scalar& c) {
    return static_cast<Scalar>(static_cast<UnsignedScalar>(a) * static_cast<UnsignedScalar>(b) -
                               static_cast<UnsignedScalar>(c));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar nmadd(const Scalar& a, const Scalar& b, const Scalar& c) {
    return static_cast<Scalar>(static_cast<UnsignedScalar>(c) -
                               static_cast<UnsignedScalar>(a) * static_cast<UnsignedScalar>(b));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar nmsub(const Scalar& a, const Scalar& b, const Scalar& c) {
    return static_cast<Scalar>(UnsignedScalar(0) - (static_cast<UnsignedScalar>(a) * static_cast<UnsignedScalar>(b) +
                                                    static_cast<UnsignedScalar>(c)));
  }
};

template <typename Scalar>
struct madd_impl<Scalar, std::enable_if_t<Eigen::internal::is_scalar<Scalar>::value &&
                                          Eigen::NumTraits<Scalar>::IsSigned && !NumTraits<Scalar>::IsInteger>> {
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar madd(const Scalar& a, const Scalar& b, const Scalar& c) {
    return numext::madd(a, b, c);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar msub(const Scalar& a, const Scalar& b, const Scalar& c) {
    return numext::madd(a, b, Scalar(-c));
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar nmadd(const Scalar& a, const Scalar& b, const Scalar& c) {
    return numext::madd(Scalar(-a), b, c);
  }
  static EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Scalar nmsub(const Scalar& a, const Scalar& b, const Scalar& c) {
    return -Scalar(numext::madd(a, b, c));
  }
};

template <typename T>
inline T REF_MADD(const T& a, const T& b, const T& c) {
  return madd_impl<T>::madd(a, b, c);
}
template <typename T>
inline T REF_MSUB(const T& a, const T& b, const T& c) {
  return madd_impl<T>::msub(a, b, c);
}
template <typename T>
inline T REF_NMADD(const T& a, const T& b, const T& c) {
  return madd_impl<T>::nmadd(a, b, c);
}
template <typename T>
inline T REF_NMSUB(const T& a, const T& b, const T& c) {
  return madd_impl<T>::nmsub(a, b, c);
}
template <typename T>
inline T REF_RECIPROCAL(const T& a) {
  return T(1) / a;
}
template <typename T>
inline T REF_ABS_DIFF(const T& a, const T& b) {
  return a > b ? a - b : b - a;
}

template <typename Packet>
struct predux_reference_scalar {
  using Scalar = typename internal::unpacket_traits<Packet>::type;
  static constexpr bool WidensToFloat = std::is_same<Scalar, bfloat16>::value
#if defined(EIGEN_VECTORIZE_AVX) && !defined(EIGEN_VECTORIZE_AVX512FP16)
                                        || std::is_same<Packet, internal::Packet8h>::value
#endif
#if defined(EIGEN_VECTORIZE_AVX512) && !defined(EIGEN_VECTORIZE_AVX512FP16)
                                        || std::is_same<Packet, internal::Packet16h>::value
#endif
      ;
  using type = std::conditional_t<WidensToFloat, float, Scalar>;
};

template <typename Packet>
using predux_reference_scalar_t = typename predux_reference_scalar<Packet>::type;

// MacOS apple-clang has an issue with pcmp_eq for half when inlined,
// resulting in an ICE, but only in this specific test.
template <typename Packet>
EIGEN_DONT_INLINE Packet REF_PCMP_EQ(const Packet& a, const Packet& b) {
  return internal::pcmp_eq(a, b);
}

// Specializations for bool.
template <>
inline bool REF_MADD(const bool& a, const bool& b, const bool& c) {
  return (a && b) || c;
}
template <>
inline bool REF_RECIPROCAL(const bool& a) {
  return a;
}

template <typename T>
inline T REF_FREXP(const T& x, T& exp) {
  int iexp = 0;
  EIGEN_USING_STD(frexp)
  const T out = static_cast<T>(frexp(x, &iexp));
  exp = static_cast<T>(iexp);

  // The exponent value is unspecified if the input is inf or NaN, but MSVC
  // sets it to 1.  We need to set it back to zero for consistency.
  if (!(numext::isfinite)(x)) {
    exp = T(0);
  }
  return out;
}

template <typename T>
inline T REF_LDEXP(const T& x, const T& exp) {
  EIGEN_USING_STD(ldexp)
  return static_cast<T>(ldexp(x, static_cast<int>(exp)));
}

// provides a convenient function to take the absolute value of each component of a complex number to prevent
// catastrophic cancellation in randomly generated complex numbers
template <typename T, bool IsComplex = NumTraits<T>::IsComplex>
struct abs_helper_impl {
  static T run(T x) { return numext::abs(x); }
};
template <typename T>
struct abs_helper_impl<T, true> {
  static T run(T x) {
    T res = x;
    numext::real_ref(res) = numext::abs(numext::real(res));
    numext::imag_ref(res) = numext::abs(numext::imag(res));
    return res;
  }
};
template <typename T>
T abs_helper(T x) {
  return abs_helper_impl<T>::run(x);
}

// Uses pcast to cast from one array to another.
template <typename SrcPacket, typename TgtPacket, int SrcCoeffRatio, int TgtCoeffRatio>
struct pcast_array;

template <typename SrcPacket, typename TgtPacket, int TgtCoeffRatio>
struct pcast_array<SrcPacket, TgtPacket, 1, TgtCoeffRatio> {
  using SrcScalar = typename internal::unpacket_traits<SrcPacket>::type;
  using TgtScalar = typename internal::unpacket_traits<TgtPacket>::type;
  static void cast(const SrcScalar* src, size_t size, TgtScalar* dst) {
    static const int SrcPacketSize = internal::unpacket_traits<SrcPacket>::size;
    static const int TgtPacketSize = internal::unpacket_traits<TgtPacket>::size;
    size_t i;
    for (i = 0; i < size && i + SrcPacketSize <= size; i += TgtPacketSize) {
      internal::pstoreu(dst + i, internal::pcast<SrcPacket, TgtPacket>(internal::ploadu<SrcPacket>(src + i)));
    }
    // Leftovers that cannot be loaded into a packet.
    for (; i < size; ++i) {
      dst[i] = static_cast<TgtScalar>(src[i]);
    }
  }
};

template <typename SrcPacket, typename TgtPacket>
struct pcast_array<SrcPacket, TgtPacket, 2, 1> {
  static void cast(const typename internal::unpacket_traits<SrcPacket>::type* src, size_t size,
                   typename internal::unpacket_traits<TgtPacket>::type* dst) {
    static const int SrcPacketSize = internal::unpacket_traits<SrcPacket>::size;
    static const int TgtPacketSize = internal::unpacket_traits<TgtPacket>::size;
    for (size_t i = 0; i < size; i += TgtPacketSize) {
      SrcPacket a = internal::ploadu<SrcPacket>(src + i);
      SrcPacket b = internal::ploadu<SrcPacket>(src + i + SrcPacketSize);
      internal::pstoreu(dst + i, internal::pcast<SrcPacket, TgtPacket>(a, b));
    }
  }
};

template <typename SrcPacket, typename TgtPacket>
struct pcast_array<SrcPacket, TgtPacket, 4, 1> {
  static void cast(const typename internal::unpacket_traits<SrcPacket>::type* src, size_t size,
                   typename internal::unpacket_traits<TgtPacket>::type* dst) {
    static const int SrcPacketSize = internal::unpacket_traits<SrcPacket>::size;
    static const int TgtPacketSize = internal::unpacket_traits<TgtPacket>::size;
    for (size_t i = 0; i < size; i += TgtPacketSize) {
      SrcPacket a = internal::ploadu<SrcPacket>(src + i);
      SrcPacket b = internal::ploadu<SrcPacket>(src + i + SrcPacketSize);
      SrcPacket c = internal::ploadu<SrcPacket>(src + i + 2 * SrcPacketSize);
      SrcPacket d = internal::ploadu<SrcPacket>(src + i + 3 * SrcPacketSize);
      internal::pstoreu(dst + i, internal::pcast<SrcPacket, TgtPacket>(a, b, c, d));
    }
  }
};

template <typename SrcPacket, typename TgtPacket>
struct pcast_array<SrcPacket, TgtPacket, 8, 1> {
  static void cast(const typename internal::unpacket_traits<SrcPacket>::type* src, size_t size,
                   typename internal::unpacket_traits<TgtPacket>::type* dst) {
    static const int SrcPacketSize = internal::unpacket_traits<SrcPacket>::size;
    static const int TgtPacketSize = internal::unpacket_traits<TgtPacket>::size;
    for (size_t i = 0; i < size; i += TgtPacketSize) {
      SrcPacket a = internal::ploadu<SrcPacket>(src + i);
      SrcPacket b = internal::ploadu<SrcPacket>(src + i + SrcPacketSize);
      SrcPacket c = internal::ploadu<SrcPacket>(src + i + 2 * SrcPacketSize);
      SrcPacket d = internal::ploadu<SrcPacket>(src + i + 3 * SrcPacketSize);
      SrcPacket e = internal::ploadu<SrcPacket>(src + i + 4 * SrcPacketSize);
      SrcPacket f = internal::ploadu<SrcPacket>(src + i + 5 * SrcPacketSize);
      SrcPacket g = internal::ploadu<SrcPacket>(src + i + 6 * SrcPacketSize);
      SrcPacket h = internal::ploadu<SrcPacket>(src + i + 7 * SrcPacketSize);
      internal::pstoreu(dst + i, internal::pcast<SrcPacket, TgtPacket>(a, b, c, d, e, f, g, h));
    }
  }
};

template <typename SrcPacket, typename TgtPacket, int SrcCoeffRatio, int TgtCoeffRatio, bool CanCast = false>
struct test_cast_helper;

template <typename SrcPacket, typename TgtPacket, int SrcCoeffRatio, int TgtCoeffRatio>
struct test_cast_helper<SrcPacket, TgtPacket, SrcCoeffRatio, TgtCoeffRatio, false> {
  static void run() {}
};

template <typename SrcPacket, typename TgtPacket, int SrcCoeffRatio, int TgtCoeffRatio>
struct test_cast_helper<SrcPacket, TgtPacket, SrcCoeffRatio, TgtCoeffRatio, true> {
  static void run() {
    using SrcScalar = typename internal::unpacket_traits<SrcPacket>::type;
    using TgtScalar = typename internal::unpacket_traits<TgtPacket>::type;
    static const int SrcPacketSize = internal::unpacket_traits<SrcPacket>::size;
    static const int TgtPacketSize = internal::unpacket_traits<TgtPacket>::size;
    static const int BlockSize = SrcPacketSize * SrcCoeffRatio;
    eigen_assert(BlockSize == TgtPacketSize * TgtCoeffRatio && "Packet sizes and cast ratios are mismatched.");

    static const int DataSize = 10 * BlockSize;
    EIGEN_ALIGN_MAX SrcScalar data1[DataSize];
    EIGEN_ALIGN_MAX TgtScalar data2[DataSize];
    EIGEN_ALIGN_MAX TgtScalar ref[DataSize];

    // Construct a packet of scalars that will not overflow when casting
    for (int i = 0; i < DataSize; ++i) {
      data1[i] = internal::random_without_cast_overflow<SrcScalar, TgtScalar>::value();
    }

    for (int i = 0; i < DataSize; ++i) {
      ref[i] = static_cast<TgtScalar>(data1[i]);
    }

    pcast_array<SrcPacket, TgtPacket, SrcCoeffRatio, TgtCoeffRatio>::cast(data1, DataSize, data2);

    VERIFY(test::areApprox(ref, data2, DataSize) && "internal::pcast<>");

    // Test that pcast<SrcScalar, TgtScalar> generates the same result.
    for (int i = 0; i < DataSize; ++i) {
      data2[i] = internal::pcast<SrcScalar, TgtScalar>(data1[i]);
    }
    VERIFY(test::areApprox(ref, data2, DataSize) && "internal::pcast<>");
  }
};

template <typename SrcPacket, typename TgtPacket>
struct test_cast {
  static void run() {
    using SrcScalar = typename internal::unpacket_traits<SrcPacket>::type;
    using TgtScalar = typename internal::unpacket_traits<TgtPacket>::type;
    using TypeCastingTraits = typename internal::type_casting_traits<SrcScalar, TgtScalar>;
    static const int SrcCoeffRatio = TypeCastingTraits::SrcCoeffRatio;
    static const int TgtCoeffRatio = TypeCastingTraits::TgtCoeffRatio;
    static const int SrcPacketSize = internal::unpacket_traits<SrcPacket>::size;
    static const int TgtPacketSize = internal::unpacket_traits<TgtPacket>::size;
    static const bool HasCast =
        internal::unpacket_traits<SrcPacket>::vectorizable && internal::unpacket_traits<TgtPacket>::vectorizable &&
        TypeCastingTraits::VectorizedCast && (SrcPacketSize * SrcCoeffRatio == TgtPacketSize * TgtCoeffRatio);
    test_cast_helper<SrcPacket, TgtPacket, SrcCoeffRatio, TgtCoeffRatio, HasCast>::run();
  }
};

template <typename SrcPacket, typename TgtScalar,
          typename TgtPacket = typename internal::packet_traits<TgtScalar>::type,
          bool Vectorized = internal::packet_traits<TgtScalar>::Vectorizable,
          bool HasHalf = !std::is_same<typename internal::unpacket_traits<TgtPacket>::half, TgtPacket>::value>
struct test_cast_runner;

template <typename SrcPacket, typename TgtScalar, typename TgtPacket>
struct test_cast_runner<SrcPacket, TgtScalar, TgtPacket, true, false> {
  static void run() { test_cast<SrcPacket, TgtPacket>::run(); }
};

template <typename SrcPacket, typename TgtScalar, typename TgtPacket>
struct test_cast_runner<SrcPacket, TgtScalar, TgtPacket, true, true> {
  static void run() {
    test_cast<SrcPacket, TgtPacket>::run();
    test_cast_runner<SrcPacket, TgtScalar, typename internal::unpacket_traits<TgtPacket>::half>::run();
  }
};

template <typename SrcPacket, typename TgtScalar, typename TgtPacket>
struct test_cast_runner<SrcPacket, TgtScalar, TgtPacket, false, false> {
  static void run() {}
};

template <typename Scalar, typename Packet, typename EnableIf = void>
struct packetmath_pcast_ops_runner {
  static void run() {
    test_cast_runner<Packet, float>::run();
    test_cast_runner<Packet, double>::run();
    test_cast_runner<Packet, int8_t>::run();
    test_cast_runner<Packet, uint8_t>::run();
    test_cast_runner<Packet, int16_t>::run();
    test_cast_runner<Packet, uint16_t>::run();
    test_cast_runner<Packet, int32_t>::run();
    test_cast_runner<Packet, uint32_t>::run();
    test_cast_runner<Packet, int64_t>::run();
    test_cast_runner<Packet, uint64_t>::run();
    test_cast_runner<Packet, bool>::run();
    test_cast_runner<Packet, std::complex<float>>::run();
    test_cast_runner<Packet, std::complex<double>>::run();
    test_cast_runner<Packet, half>::run();
    test_cast_runner<Packet, bfloat16>::run();
  }
};

// Only some types support cast from std::complex<>.
template <typename Scalar, typename Packet>
struct packetmath_pcast_ops_runner<Scalar, Packet, std::enable_if_t<NumTraits<Scalar>::IsComplex>> {
  static void run() {
    test_cast_runner<Packet, std::complex<float>>::run();
    test_cast_runner<Packet, std::complex<double>>::run();
    test_cast_runner<Packet, half>::run();
    test_cast_runner<Packet, bfloat16>::run();
  }
};

template <typename Scalar, typename Packet>
void packetmath_boolean_mask_ops() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  const int size = 2 * PacketSize;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[size];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[size];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[size];

  for (int i = 0; i < size; ++i) {
    data1[i] = internal::random<Scalar>();
  }
  CHECK_CWISE1_MASK(internal::ptrue, internal::ptrue);
  CHECK_CWISE2_IF(true, internal::pandnot, internal::pandnot);
  for (int i = 0; i < PacketSize; ++i) {
    data1[i] = Scalar(RealScalar(i));
    data1[i + PacketSize] = internal::random<bool>() ? data1[i] : Scalar(0);
  }

  CHECK_CWISE2_MASK(REF_PCMP_EQ, internal::pcmp_eq);

  // Test (-0) == (0) for signed operations
  for (int i = 0; i < PacketSize; ++i) {
    data1[i] = Scalar(-0.0);
    data1[i + PacketSize] = internal::random<bool>() ? data1[i] : Scalar(0);
  }
  CHECK_CWISE2_MASK(REF_PCMP_EQ, internal::pcmp_eq);

  // Test NaN
  for (int i = 0; i < PacketSize; ++i) {
    data1[i] = NumTraits<Scalar>::quiet_NaN();
    data1[i + PacketSize] = internal::random<bool>() ? data1[i] : Scalar(0);
  }
  CHECK_CWISE2_MASK(REF_PCMP_EQ, internal::pcmp_eq);
}

template <typename Scalar, typename Packet>
void packetmath_boolean_mask_ops_real() {
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  const int size = 2 * PacketSize;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[size];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[size];

  for (int i = 0; i < PacketSize; ++i) {
    data1[i] = internal::random<Scalar>();
    data1[i + PacketSize] = internal::random<bool>() ? data1[i] : Scalar(0);
  }

  CHECK_CWISE2_MASK(internal::pcmp_lt_or_nan, internal::pcmp_lt_or_nan);

  // Test (-0) <=/< (0) for signed operations
  for (int i = 0; i < PacketSize; ++i) {
    data1[i] = Scalar(-0.0);
    data1[i + PacketSize] = internal::random<bool>() ? data1[i] : Scalar(0);
  }
  CHECK_CWISE2_MASK(internal::pcmp_lt_or_nan, internal::pcmp_lt_or_nan);

  // Test NaN
  for (int i = 0; i < PacketSize; ++i) {
    data1[i] = NumTraits<Scalar>::quiet_NaN();
    data1[i + PacketSize] = internal::random<bool>() ? data1[i] : Scalar(0);
  }
  CHECK_CWISE2_MASK(internal::pcmp_lt_or_nan, internal::pcmp_lt_or_nan);
}

template <typename Scalar, typename Packet, typename EnableIf = void>
struct packetmath_boolean_mask_ops_notcomplex_test {
  static void run() {}
};

template <typename Scalar, typename Packet>
struct packetmath_boolean_mask_ops_notcomplex_test<
    Scalar, Packet, std::enable_if_t<internal::packet_traits<Scalar>::HasCmp && !std::is_same<Scalar, bool>::value>> {
  static void run() {
    const int PacketSize = internal::unpacket_traits<Packet>::size;
    const int size = 2 * PacketSize;
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[size];
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[size];

    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = internal::random<Scalar>();
      data1[i + PacketSize] = internal::random<bool>() ? data1[i] : Scalar(0);
    }

    CHECK_CWISE2_MASK(internal::pcmp_le, internal::pcmp_le);
    CHECK_CWISE2_MASK(internal::pcmp_lt, internal::pcmp_lt);

    // Test (-0) <=/< (0) for signed operations
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = Scalar(-0.0);
      data1[i + PacketSize] = internal::random<bool>() ? data1[i] : Scalar(0);
    }
    CHECK_CWISE2_MASK(internal::pcmp_le, internal::pcmp_le);
    CHECK_CWISE2_MASK(internal::pcmp_lt, internal::pcmp_lt);

    // Test NaN
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = NumTraits<Scalar>::quiet_NaN();
      data1[i + PacketSize] = internal::random<bool>() ? data1[i] : Scalar(0);
    }
    CHECK_CWISE2_MASK(internal::pcmp_le, internal::pcmp_le);
    CHECK_CWISE2_MASK(internal::pcmp_lt, internal::pcmp_lt);
  }
};

template <typename Scalar, typename Packet, typename EnableIf = void>
struct packetmath_split_half_compare_test {
  static void run() {}
};

// An emulated wide compare that combines per-half compares lexicographically is correct only if the
// low half is ordered as unsigned. Operands sharing a high half are what reach that path, and
// packetmath_boolean_mask_ops_notcomplex_test builds none: it pairs each value with itself or zero.
template <typename Scalar, typename Packet>
struct packetmath_split_half_compare_test<
    Scalar, Packet,
    std::enable_if_t<std::is_integral<Scalar>::value && internal::packet_traits<Scalar>::HasCmp &&
                     !std::is_same<Scalar, bool>::value>> {
  // Class scope keeps these usable as array bounds inside a lambda, which MSVC otherwise treats as
  // captured and therefore non-constant.
  static constexpr int PacketSize = internal::unpacket_traits<Packet>::size;
  static constexpr int size = 2 * PacketSize;

  static void run() {
    using Unsigned = std::make_unsigned_t<Scalar>;
    constexpr int kHalfBits = 4 * int(sizeof(Scalar));
    constexpr Unsigned kHalfSignBit = Unsigned(Unsigned(1) << (kHalfBits - 1));
    constexpr Unsigned kLowMask = Unsigned(Unsigned(kHalfSignBit << 1) - Unsigned(1));

    const Unsigned low_parts[] = {Unsigned(0), Unsigned(1), Unsigned(kHalfSignBit - Unsigned(1)), kHalfSignBit,
                                  kLowMask};
    constexpr int kNumLow = int(sizeof(low_parts) / sizeof(low_parts[0]));
    // The second high half sets the lane's own sign bit, exercising the high compare for signed and
    // unsigned Scalar alike.
    const Unsigned high_parts[] = {Unsigned(0), kLowMask};
    constexpr int kNumHigh = int(sizeof(high_parts) / sizeof(high_parts[0]));

    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[size];
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[size];
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[size];

    const auto compose = [&](int high_index, int low_index) {
      return Scalar(Unsigned(Unsigned(high_parts[high_index] << kHalfBits) | low_parts[low_index]));
    };

    for (int high_index = 0; high_index < kNumHigh; ++high_index) {
      for (int lhs_low_index = 0; lhs_low_index < kNumLow; ++lhs_low_index) {
        for (int rhs_low_index = 0; rhs_low_index < kNumLow; ++rhs_low_index) {
          for (int lane = 0; lane < PacketSize; ++lane) {
            data1[lane] = compose(high_index, lhs_low_index);
            data1[lane + PacketSize] = compose(high_index, rhs_low_index);
          }
          CHECK_CWISE2_MASK(internal::pcmp_le, internal::pcmp_le);
          CHECK_CWISE2_MASK(internal::pcmp_lt, internal::pcmp_lt);
          CHECK_CWISE2_MASK(REF_PCMP_EQ, internal::pcmp_eq);
          CHECK_CWISE2_IF(internal::packet_traits<Scalar>::HasMin, (std::min), internal::pmin);
          CHECK_CWISE2_IF(internal::packet_traits<Scalar>::HasMax, (std::max), internal::pmax);
          CHECK_CWISE2_IF(internal::packet_traits<Scalar>::HasAbsDiff, REF_ABS_DIFF, internal::pabsdiff);
        }
      }
    }
  }
};

template <typename Scalar, typename Packet, typename EnableIf = void>
struct packetmath_minus_zero_add_test {
  static void run() {}
};

template <typename Scalar, typename Packet>
struct packetmath_minus_zero_add_test<Scalar, Packet, std::enable_if_t<!NumTraits<Scalar>::IsInteger>> {
  static void run() {
    const int PacketSize = internal::unpacket_traits<Packet>::size;
    const int size = 2 * PacketSize;
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[size] = {};
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[size] = {};
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[size] = {};

    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = Scalar(-0.0);
      data1[i + PacketSize] = Scalar(-0.0);
    }
    CHECK_CWISE2_IF(internal::packet_traits<Scalar>::HasAdd, test::REF_ADD, internal::padd);
  }
};

template <typename Scalar, typename Packet, typename EnableIf = void>
struct packetmath_integer_predicates_test {
  static void run() {}
};

// Integer scalars have no NaN or infinity: pisnan/pisinf must be all-false and pisfinite
// all-true for every input, including |a| == 2^(digits-1), whose bit pattern matches the
// constant synthesized by pinf<Packet>().
template <typename Scalar, typename Packet>
struct packetmath_integer_predicates_test<
    Scalar, Packet, std::enable_if_t<NumTraits<Scalar>::IsInteger && !std::is_same<Scalar, bool>::value>> {
  static void run() {
    const int PacketSize = internal::unpacket_traits<Packet>::size;
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar res[PacketSize];
    // "True" is Scalar(1) in the scalar mask convention and all-ones bits in the packet one;
    // ptrue of the tested Packet type yields the right one either way (the runner also
    // instantiates Packet = Scalar).
    const Scalar scalar_true = internal::ptrue(Scalar(0));
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar lane_true[PacketSize];
    internal::pstore(lane_true, internal::ptrue(internal::pset1<Packet>(Scalar(0))));
    const Scalar values[] = {Scalar(0),
                             Scalar(1),
                             static_cast<Scalar>(-1),
                             Scalar(Scalar(1) << (std::numeric_limits<Scalar>::digits - 1)),
                             NumTraits<Scalar>::highest(),
                             NumTraits<Scalar>::lowest()};
    const int num_values = sizeof(values) / sizeof(values[0]);
    for (int i = 0; i < num_values; ++i) {
      VERIFY(numext::is_exactly_zero(internal::pisnan(values[i])) && "scalar integer pisnan");
      VERIFY(numext::is_exactly_zero(internal::pisinf(values[i])) && "scalar integer pisinf");
      VERIFY(internal::pisfinite(values[i]) == scalar_true && "scalar integer pisfinite");
    }
    for (int i = 0; i < PacketSize; ++i) data[i] = values[i % num_values];
    internal::pstore(res, internal::pisnan(internal::pload<Packet>(data)));
    for (int i = 0; i < PacketSize; ++i) VERIFY(numext::is_exactly_zero(res[i]) && "integer pisnan");
    internal::pstore(res, internal::pisinf(internal::pload<Packet>(data)));
    for (int i = 0; i < PacketSize; ++i) VERIFY(numext::is_exactly_zero(res[i]) && "integer pisinf");
    internal::pstore(res, internal::pisfinite(internal::pload<Packet>(data)));
    for (int i = 0; i < PacketSize; ++i) VERIFY(res[i] == lane_true[i] && "integer pisfinite");
  }
};

template <typename Scalar, typename Packet, typename EnableIf = void>
struct packetmath_float_predicates_test {
  static void run() {}
};

// Floating-point pisnan/pisinf/pisfinite against the scalar predicates over signed zeros, subnormals, infinities and
// NaNs with a payload. Masks are compared bitwise: true is ptrue of the tested type, false is +0.
template <typename Scalar, typename Packet>
struct packetmath_float_predicates_test<
    Scalar, Packet, std::enable_if_t<!NumTraits<Scalar>::IsInteger && !NumTraits<Scalar>::IsComplex>> {
  static void run() {
    using Bits = typename numext::get_integer_by_size<sizeof(Scalar)>::unsigned_type;
    const int PacketSize = internal::unpacket_traits<Packet>::size;
    Scalar inf = NumTraits<Scalar>::infinity();
    Scalar nan = NumTraits<Scalar>::quiet_NaN();
    Scalar values[] = {Scalar(0),
                       -Scalar(0),
                       Scalar(1),
                       -Scalar(1),
                       std::numeric_limits<Scalar>::denorm_min(),
                       -std::numeric_limits<Scalar>::denorm_min(),
                       (std::numeric_limits<Scalar>::min)(),
                       NumTraits<Scalar>::highest(),
                       NumTraits<Scalar>::lowest(),
                       inf,
                       -inf,
                       nan,
                       -nan,
                       numext::bit_cast<Scalar>(Bits(numext::bit_cast<Bits>(nan) | Bits(1)))};
    const int num_values = sizeof(values) / sizeof(values[0]);
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar res[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar lane_true[PacketSize];
    internal::pstore(lane_true, internal::ptrue(internal::pset1<Packet>(Scalar(0))));
    auto mask = [&](int i, bool expected) { return expected ? numext::bit_cast<Bits>(lane_true[i]) : Bits(0); };
    for (int start = 0; start < num_values; start += PacketSize) {
      for (int i = 0; i < PacketSize; ++i) data[i] = values[(start + i) % num_values];
      internal::pstore(res, internal::pisnan(internal::pload<Packet>(data)));
      for (int i = 0; i < PacketSize; ++i)
        VERIFY(numext::bit_cast<Bits>(res[i]) == mask(i, (numext::isnan)(data[i])) && "pisnan");
      internal::pstore(res, internal::pisinf(internal::pload<Packet>(data)));
      for (int i = 0; i < PacketSize; ++i)
        VERIFY(numext::bit_cast<Bits>(res[i]) == mask(i, (numext::isinf)(data[i])) && "pisinf");
      internal::pstore(res, internal::pisfinite(internal::pload<Packet>(data)));
      for (int i = 0; i < PacketSize; ++i)
        VERIFY(numext::bit_cast<Bits>(res[i]) == mask(i, (numext::isfinite)(data[i])) && "pisfinite");
    }
  }
};

template <typename Scalar, typename Packet, typename = void>
struct packetmath_64bit_boundary_test {
  static void run() {}
};

// Focused coverage for 64-bit lanes: non-ARM64 `pcmp_eq<Packet2{,u}l>` splits each lane into 32-bit
// halves and `AND`s the two half-comparisons together. The generic `packetmath_boolean_mask_ops`
// only feeds 0/1 values, whose high half is always zero, so a broken half-pairing/`AND` there can
// go undetected. Here lanes vary only the high half, only the low half, or neither, and boundary
// values cross the 2^32 seam.
template <typename Scalar, typename Packet>
struct packetmath_64bit_boundary_test<Scalar, Packet,
                                      std::enable_if_t<NumTraits<Scalar>::IsInteger && sizeof(Scalar) == 8>> {
  static constexpr int PacketSize = unpacket_traits<Packet>::size;
  static constexpr int size = 2 * PacketSize;

  static void run() {
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[size];
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[size];
    EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[size];

    const auto ref_abs = [](const Scalar& x) { return x < Scalar(0) ? test::negate(x) : x; };
    const auto check_ops = [&] {
      CHECK_CWISE2_MASK(REF_PCMP_EQ, internal::pcmp_eq);
      CHECK_CWISE2_MASK(internal::pcmp_lt, internal::pcmp_lt);
      CHECK_CWISE2_MASK(internal::pcmp_le, internal::pcmp_le);
      CHECK_CWISE2_IF(internal::packet_traits<Scalar>::HasMin, (std::min), internal::pmin);
      CHECK_CWISE2_IF(internal::packet_traits<Scalar>::HasMax, (std::max), internal::pmax);
      CHECK_CWISE2_IF(internal::packet_traits<Scalar>::HasMul, test::REF_MUL, internal::pmul);
      CHECK_CWISE1_IF(internal::packet_traits<Scalar>::HasNegate, test::negate, internal::pnegate);
      CHECK_CWISE1_IF(internal::packet_traits<Scalar>::HasAbs, ref_abs, internal::pabs);
    };

    constexpr Scalar high = 0x11111111;
    constexpr Scalar low = 0x00000001;
    constexpr Scalar reference = (high << 32) | low;
    constexpr Scalar high_shifted = (high << 33) | low;
    constexpr Scalar low_shifted = (high << 32) | (low << 1);

    static constexpr Scalar half_lanes[] = {high_shifted, low_shifted, reference};
    constexpr int half_lanes_count = sizeof(half_lanes) / sizeof(half_lanes[0]);

    constexpr int half_lanes_chunks = numext::div_ceil(half_lanes_count, PacketSize);
    for (int chunk = 0; chunk < half_lanes_chunks; ++chunk) {
      Map<ArrayX<Scalar>>(data1, PacketSize).setConstant(reference);
      for (int i = 0; i < PacketSize; ++i)
        data1[i + PacketSize] = half_lanes[(chunk * PacketSize + i) % half_lanes_count];
      check_ops();

      for (int i = 0; i < PacketSize; ++i) std::swap(data1[i], data1[i + PacketSize]);
      check_ops();
    }

    const auto from_bits = [](unsigned long long bits) { return numext::bit_cast<Scalar>(bits); };
    const Scalar boundary_values[] = {
        Scalar(0),
        Scalar(1),
        from_bits(0xFFFFFFFFFFFFFFFFull),  // -1 (signed) / UINT64_MAX (unsigned)
        from_bits(0x8000000000000000ull),  // INT64_MIN (signed) / 2^63 (unsigned)
        from_bits(0x7FFFFFFFFFFFFFFFull),  // INT64_MAX
        from_bits(0x00000000FFFFFFFFull),  // 2^32 - 1
        from_bits(0x0000000100000000ull),  // 2^32
        from_bits(0x00000001FFFFFFFFull),  // 2^33 - 1
    };
    constexpr int num_boundary = sizeof(boundary_values) / sizeof(boundary_values[0]);

    // Test every distinct pair of `boundary_values` entries against each other.  Broadcast each
    // pair across all lanes; lane-position coverage is already exercised above and in the
    // self-value sweep below.
    for (int i = 0; i < num_boundary; ++i) {
      for (int j = i + 1; j < num_boundary; ++j) {
        for (int k = 0; k < PacketSize; ++k) {
          data1[k] = boundary_values[i];
          data1[k + PacketSize] = boundary_values[j];
        }
        check_ops();

        for (int k = 0; k < PacketSize; ++k) std::swap(data1[k], data1[k + PacketSize]);
        check_ops();
      }
    }

    constexpr int num_self_chunks = numext::div_ceil(num_boundary, PacketSize);
    for (int chunk = 0; chunk < num_self_chunks; ++chunk) {
      for (int i = 0; i < PacketSize; ++i) {
        const int idx = (chunk * PacketSize + i) % num_boundary;
        data1[i] = data1[i + PacketSize] = boundary_values[idx];
      }
      check_ops();
    }
  }
};

// Ensure the macro and packet optimization barriers preserve every lane.
// Only applies to raw types, so will not work for std::complex, Eigen::half
// or Eigen::bfloat16. For those you would need to refer to an underlying
// storage element.
template <typename Packet, typename EnableIf = void>
struct eigen_optimization_barrier_test {
  static void run() {}
};

template <typename Packet>
struct eigen_optimization_barrier_test<
    Packet, std::enable_if_t<!NumTraits<Packet>::IsComplex && !std::is_same<Packet, Eigen::half>::value &&
                             !std::is_same<Packet, Eigen::bfloat16>::value>> {
  static void run() {
    using Scalar = typename internal::unpacket_traits<Packet>::type;
    constexpr int PacketSize = internal::unpacket_traits<Packet>::size;
    Scalar input[PacketSize], output[PacketSize];
    for (int i = 0; i < PacketSize; ++i) input[i] = internal::random<Scalar>();
    Packet barrier = internal::ploadu<Packet>(input);
    EIGEN_OPTIMIZATION_BARRIER(barrier);
    internal::pstoreu(output, barrier);
    for (int i = 0; i < PacketSize; ++i) VERIFY_IS_EQUAL(input[i], output[i]);
    // Deduced, as in the kernels, so wrapped packets take the unwrapping overload.
    internal::pbarrier(barrier);
    internal::pstoreu(output, barrier);
    for (int i = 0; i < PacketSize; ++i) VERIFY_IS_EQUAL(input[i], output[i]);
  }
};

template <typename Scalar, typename Packet, bool HasNegate = internal::packet_traits<Scalar>::HasNegate>
struct negate_test_impl {
  static void run_negate(Scalar* data1, Scalar* data2, Scalar* ref, int PacketSize) {
    CHECK_CWISE1_IF(HasNegate, test::negate, internal::pnegate);
  }
  static void run_nmsub(Scalar* data1, Scalar* data2, Scalar* ref, int PacketSize) {
    CHECK_CWISE3_IF(HasNegate, REF_NMSUB, internal::pnmsub);
  }
};

template <typename Scalar, typename Packet>
struct negate_test_impl<Scalar, Packet, false> {
  static void run_negate(Scalar*, Scalar*, Scalar*, int) {}
  static void run_nmsub(Scalar*, Scalar*, Scalar*, int) {}
};

template <typename Scalar, typename Packet>
void negate_test(Scalar* data1, Scalar* data2, Scalar* ref, int size) {
  negate_test_impl<Scalar, Packet>::run_negate(data1, data2, ref, size);
}

template <typename Scalar, typename Packet>
void nmsub_test(Scalar* data1, Scalar* data2, Scalar* ref, int size) {
  negate_test_impl<Scalar, Packet>::run_nmsub(data1, data2, ref, size);
}

// Compared bitwise, since pnot of a float lane can be a NaN whose payload must survive. A packet ptrue is all-ones
// bits, or true for boolean packets; the runner also instantiates Packet = Scalar, where ptrue is Scalar(1).
template <typename Scalar, typename Packet>
void packetmath_pnot_ptrue() {
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar res[PacketSize];
  for (int i = 0; i < PacketSize; ++i) data[i] = internal::random<Scalar>();
  data[0] = Scalar(0);

  for (int i = 0; i < PacketSize; ++i) ref[i] = internal::pnot(data[i]);
  internal::pstore(res, internal::pnot(internal::pload<Packet>(data)));
  VERIFY(test::areEqualBits(ref, res, PacketSize, false) && "pnot");

  for (int i = 0; i < PacketSize; ++i) {
    if (internal::is_scalar<Packet>::value || std::is_same<Scalar, bool>::value) {
      ref[i] = internal::ptrue(Scalar(0));
    } else {
      memset(static_cast<void*>(ref + i), 0xff, sizeof(Scalar));
    }
  }
  internal::pstore(res, internal::ptrue(internal::pload<Packet>(data)));
  VERIFY(test::areEqualBits(ref, res, PacketSize, false) && "ptrue");
}

// pmsub, pnmadd and pnmsub must round a * b exactly as pmadd does: the random tests compare all four against one
// scalar reference, so a variant that fuses differently fails them whenever a * b and c nearly cancel.
// (1 + d)(1 - d) = 1 - d^2 rounds to 1, so a fused a * b - 1 is -d^2 and an unfused one is 0.
template <typename Scalar, typename Packet,
          std::enable_if_t<!std::is_same<Scalar, float>::value && !std::is_same<Scalar, double>::value, int> = 0>
void packetmath_madd_variants_fusion() {}

template <typename Scalar, typename Packet,
          std::enable_if_t<std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value, int> = 0>
void packetmath_madd_variants_fusion() {
  constexpr int PacketSize = internal::unpacket_traits<Packet>::size;
  const Scalar d = std::ldexp(Scalar(1), -(NumTraits<Scalar>::digits() / 2 + 2));
  const Packet a = internal::pset1<Packet>(Scalar(1) + d);
  const Packet b = internal::pset1<Packet>(Scalar(1) - d);
  const Packet one = internal::pset1<Packet>(Scalar(1));
  const Packet minus_one = internal::pnegate(one);
  Scalar expected[PacketSize], actual[PacketSize];
  internal::pstoreu(expected, internal::pmadd(a, b, minus_one));
  internal::pstoreu(actual, internal::pmsub(a, b, one));
  VERIFY(test::areEqual(expected, actual, PacketSize) && "pmsub");
  internal::pstoreu(expected, internal::pmadd(internal::pnegate(a), b, one));
  internal::pstoreu(actual, internal::pnmadd(a, b, one));
  VERIFY(test::areEqual(expected, actual, PacketSize) && "pnmadd");
  internal::pstoreu(expected, internal::pnegate(internal::pmadd(a, b, minus_one)));
  internal::pstoreu(actual, internal::pnmsub(a, b, minus_one));
  VERIFY(test::areEqual(expected, actual, PacketSize) && "pnmsub");
}

// Each multiply-add variant returns its documented expression bit for bit, including the sign of a zero. Operands
// are +-0 and +-1, so products are exact and fusion does not matter. The reference takes one operation per call, so
// that the compiler cannot contract it into another form.
template <typename Scalar>
EIGEN_DONT_INLINE Scalar madd_ref_mul(const Scalar& x, const Scalar& y) {
  return x * y;
}
template <typename Scalar>
EIGEN_DONT_INLINE Scalar madd_ref_add(const Scalar& x, const Scalar& y) {
  return x + y;
}
template <typename Scalar>
EIGEN_DONT_INLINE Scalar madd_ref_sub(const Scalar& x, const Scalar& y) {
  return x - y;
}
template <typename Scalar>
EIGEN_DONT_INLINE Scalar madd_ref_negate(const Scalar& x) {
  return -x;
}

template <typename Scalar, typename Packet, std::enable_if_t<NumTraits<Scalar>::IsInteger, int> = 0>
void packetmath_madd_variants_zero_sign() {}

// Complex operands with imaginary part +0 return the real definition in their real parts. With a and b = +-1 no
// partial product cancels, so every order of summing them gives the same real part. The sign of a zero imaginary
// part depends on that order and is not checked.
template <typename Scalar, typename Packet, std::enable_if_t<NumTraits<Scalar>::IsComplex, int> = 0>
void packetmath_madd_variants_zero_sign() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  const RealScalar constants[] = {RealScalar(1), -RealScalar(1), RealScalar(0), -RealScalar(0)};
  const RealScalar* volatile opaque = constants;
  const RealScalar* values = opaque;
  const auto real_parts_are = [](const Packet& p, RealScalar expected) {
    // Declared in the lambda: MSVC 14.29 rejects a captureless lambda that names a constexpr local of the enclosing
    // function template.
    constexpr int PacketSize = internal::unpacket_traits<Packet>::size;
    Scalar actual[PacketSize];
    internal::pstoreu(actual, p);
    for (int i = 0; i < PacketSize; ++i) {
      if (!test::biteq(numext::real(actual[i]), expected)) return false;
    }
    return true;
  };
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 4; ++k) {
        const RealScalar ar = values[i], br = values[j], cr = values[k];
        const Scalar a(ar, RealScalar(0)), b(br, RealScalar(0)), c(cr, RealScalar(0));
        const Packet pa = internal::pset1<Packet>(a), pb = internal::pset1<Packet>(b), pc = internal::pset1<Packet>(c);
        const RealScalar ab = madd_ref_mul(ar, br);
        const RealScalar madd = madd_ref_add(ab, cr), msub = madd_ref_sub(ab, cr);
        const RealScalar nmadd = madd_ref_add(madd_ref_negate(ab), cr), nmsub = madd_ref_sub(madd_ref_negate(ab), cr);

        VERIFY(real_parts_are(internal::pmadd(pa, pb, pc), madd) && "complex pmadd");
        VERIFY(test::biteq(numext::real(internal::pmadd(a, b, c)), madd) && "complex scalar pmadd");
        VERIFY(real_parts_are(internal::pmsub(pa, pb, pc), msub) && "complex pmsub");
        VERIFY(test::biteq(numext::real(internal::pmsub(a, b, c)), msub) && "complex scalar pmsub");
        VERIFY(real_parts_are(internal::pnmadd(pa, pb, pc), nmadd) && "complex pnmadd");
        VERIFY(test::biteq(numext::real(internal::pnmadd(a, b, c)), nmadd) && "complex scalar pnmadd");
        VERIFY(real_parts_are(internal::pnmsub(pa, pb, pc), nmsub) && "complex pnmsub");
        VERIFY(test::biteq(numext::real(internal::pnmsub(a, b, c)), nmsub) && "complex scalar pnmsub");
      }
    }
  }
}

template <typename Scalar, typename Packet,
          std::enable_if_t<!NumTraits<Scalar>::IsInteger && !NumTraits<Scalar>::IsComplex, int> = 0>
void packetmath_madd_variants_zero_sign() {
  constexpr int PacketSize = internal::unpacket_traits<Packet>::size;
  const Scalar constants[] = {Scalar(0), -Scalar(0), Scalar(1), -Scalar(1)};
  // Read through a volatile pointer, so that the operations run instead of being folded at compile time.
  const Scalar* volatile opaque = constants;
  const Scalar* values = opaque;
  Scalar expected[PacketSize], actual[PacketSize];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 4; ++k) {
        const Scalar a = values[i], b = values[j], c = values[k];
        const Packet pa = internal::pset1<Packet>(a), pb = internal::pset1<Packet>(b), pc = internal::pset1<Packet>(c);
        const Scalar ab = madd_ref_mul(a, b);
        const Scalar madd = madd_ref_add(ab, c), msub = madd_ref_sub(ab, c);
        const Scalar nmadd = madd_ref_add(madd_ref_negate(ab), c), nmsub = madd_ref_sub(madd_ref_negate(ab), c);

        std::fill_n(expected, PacketSize, madd);
        internal::pstoreu(actual, internal::pmadd(pa, pb, pc));
        VERIFY(test::areEqualBits(expected, actual, PacketSize) && "pmadd");
        VERIFY(test::biteq(internal::pmadd(a, b, c), madd) && "scalar pmadd");

        std::fill_n(expected, PacketSize, msub);
        internal::pstoreu(actual, internal::pmsub(pa, pb, pc));
        VERIFY(test::areEqualBits(expected, actual, PacketSize) && "pmsub");
        VERIFY(test::biteq(internal::pmsub(a, b, c), msub) && "scalar pmsub");

        std::fill_n(expected, PacketSize, nmadd);
        internal::pstoreu(actual, internal::pnmadd(pa, pb, pc));
        VERIFY(test::areEqualBits(expected, actual, PacketSize) && "pnmadd");
        VERIFY(test::biteq(internal::pnmadd(a, b, c), nmadd) && "scalar pnmadd");

        std::fill_n(expected, PacketSize, nmsub);
        internal::pstoreu(actual, internal::pnmsub(pa, pb, pc));
        VERIFY(test::areEqualBits(expected, actual, PacketSize) && "pnmsub");
        VERIFY(test::biteq(internal::pnmsub(a, b, c), nmsub) && "scalar pnmsub");
      }
    }
  }
}

template <typename Scalar, typename Packet, std::enable_if_t<!internal::is_fused_madd<Packet>::value, int> = 0>
void packetmath_fused_madd() {}

template <typename Scalar, typename Packet, std::enable_if_t<internal::is_fused_madd<Packet>::value, int> = 0>
void packetmath_fused_madd() {
  constexpr int Size = internal::unpacket_traits<Packet>::size;
  // (1+delta)*(1-delta) rounds to 1, but its fused residual is -delta^2.
  const Scalar delta = numext::ldexp(Scalar(1), -(NumTraits<Scalar>::digits() / 2 + 1));
  const Packet a = internal::pset1<Packet>(Scalar(1) + delta);
  const Packet b = internal::pset1<Packet>(Scalar(1) - delta);
  const Packet one = internal::pset1<Packet>(Scalar(1));
  Scalar result[Size];
  internal::pstoreu(result, internal::pmadd(a, b, internal::pnegate(one)));
  for (int i = 0; i < Size; ++i) VERIFY_IS_EQUAL(result[i], -delta * delta);
  internal::pstoreu(result, internal::pmsub(a, b, one));
  for (int i = 0; i < Size; ++i) VERIFY_IS_EQUAL(result[i], -delta * delta);
  const Packet zero = internal::pset1<Packet>(Scalar(0));
  internal::pstoreu(result, internal::pmsub(zero, one, zero));
  for (int i = 0; i < Size; ++i) {
    VERIFY_IS_EQUAL(result[i], Scalar(0));
    VERIFY(!std::signbit(static_cast<double>(result[i])));
  }
}

template <typename Scalar, typename Packet>
void packetmath() {
  using PacketTraits = internal::packet_traits<Scalar>;
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  using RealScalar = typename NumTraits<Scalar>::Real;

  if (g_first_pass)
    std::cerr << "=== Testing packet of type '" << typeid(Packet).name() << "' and scalar type '"
              << typeid(Scalar).name() << "' and size '" << PacketSize << "' ===\n";

  constexpr int max_size = PacketSize > 4 ? PacketSize : 4;
  const int size = PacketSize * max_size;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[size];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[size];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data3[size];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[size];
  RealScalar refvalue = RealScalar(0);

  eigen_optimization_barrier_test<Packet>::run();
  eigen_optimization_barrier_test<Scalar>::run();

  for (int i = 0; i < size; ++i) {
    data1[i] = internal::random<Scalar>();
    data2[i] = internal::random<Scalar>();
    refvalue = (std::max)(refvalue, numext::abs(data1[i]));
  }

  internal::pstore(data2, internal::pload<Packet>(data1));
  VERIFY(test::areEqualBits(data1, data2, PacketSize, false) && "aligned load/store");

  const test::Buffer<Scalar> movement_input = Map<const test::Buffer<Scalar>>(data1, size);
  test::packetmath_data_movement<Packet>(movement_input,
                                         [](const auto& kernel, int count, const auto& input, auto& output) {
                                           for (int i = 0; i < count; ++i) kernel(i, input.data(), output.data());
                                         });

  for (int M = 0; M < PacketSize; ++M) {
    for (int N = 0; N <= PacketSize; ++N) {
      for (int j = 0; j < size; ++j) {
        data1[j] = internal::random<Scalar>();
        data2[j] = internal::random<Scalar>();
        refvalue = (std::max)(refvalue, numext::abs(data1[j]));
      }

      if (M == 0) {
        internal::pstore_partial(data2, internal::pload_partial<Packet>(data1, N), N);
        VERIFY(test::areEqualBits(data1, data2, N, false) && "aligned loadN/storeN");

        for (int offset = 0; offset < PacketSize; ++offset) {
          internal::pstore_partial(data2, internal::ploadu_partial<Packet>(data1 + offset, N), N);
          VERIFY(test::areEqualBits(data1 + offset, data2, N, false) && "internal::ploadu_partial");
        }

        for (int offset = 0; offset < PacketSize; ++offset) {
          internal::pstoreu_partial(data2 + offset, internal::pload_partial<Packet>(data1, N), N);
          VERIFY(test::areEqualBits(data1, data2 + offset, N, false) && "internal::pstoreu_partial");
        }
      }

      if (N + M > PacketSize) continue;  // Don't read or write past end of Packet

      internal::pstore_partial(data2, internal::pload_partial<Packet>(data1, N, M), N, M);
      VERIFY(test::areEqualBits(data1, data2, N, false) && "aligned offset loadN/storeN");
    }
  }

  if (internal::unpacket_traits<Packet>::masked_load_available) {
    test::packet_helper<internal::unpacket_traits<Packet>::masked_load_available, Packet> h;
    unsigned long long max_umask = (0x1ull << PacketSize);

    for (int offset = 0; offset < PacketSize; ++offset) {
      for (unsigned long long umask = 0; umask < max_umask; ++umask) {
        h.store(data2, h.load(data1 + offset, umask));
        for (int k = 0; k < PacketSize; ++k) data3[k] = ((umask & (0x1ull << k)) >> k) ? data1[k + offset] : Scalar(0);
        VERIFY(test::areEqualBits(data3, data2, PacketSize, false) && "internal::ploadu masked");
      }
    }
  }

  if (internal::unpacket_traits<Packet>::masked_store_available) {
    test::packet_helper<internal::unpacket_traits<Packet>::masked_store_available, Packet> h;
    unsigned long long max_umask = (0x1ull << PacketSize);

    for (int offset = 0; offset < PacketSize; ++offset) {
      for (unsigned long long umask = 0; umask < max_umask; ++umask) {
        internal::pstore(data2, internal::pset1<Packet>(Scalar(0)));
        h.store(data2, h.loadu(data1 + offset), umask);
        for (int k = 0; k < PacketSize; ++k) data3[k] = ((umask & (0x1ull << k)) >> k) ? data1[k + offset] : Scalar(0);
        VERIFY(test::areEqualBits(data3, data2, PacketSize, false) && "internal::pstoreu masked");
      }
    }
  }

  VERIFY((!PacketTraits::Vectorizable) || PacketTraits::HasAdd);
  VERIFY((!PacketTraits::Vectorizable) || PacketTraits::HasSub);
  VERIFY((!PacketTraits::Vectorizable) || PacketTraits::HasMul);

  CHECK_CWISE2_IF(PacketTraits::HasAdd, test::REF_ADD, internal::padd);
  CHECK_CWISE2_IF(PacketTraits::HasSub, test::REF_SUB, internal::psub);
  CHECK_CWISE2_IF(PacketTraits::HasMul, test::REF_MUL, internal::pmul);
  CHECK_CWISE2_IF(PacketTraits::HasDiv, test::REF_DIV, internal::pdiv);

  negate_test<Scalar, Packet>(data1, data2, ref, PacketSize);
  CHECK_CWISE1_IF(PacketTraits::HasReciprocal, REF_RECIPROCAL, internal::preciprocal);
  CHECK_CWISE1(numext::conj, internal::pconj);

  CHECK_CWISE1_IF(PacketTraits::HasSign, numext::sign, internal::psign);

  {
    for (int i = 0; i < PacketSize * 4; ++i) ref[i] = data1[i / PacketSize];
    Packet A0, A1, A2, A3;
    internal::pbroadcast4<Packet>(data1, A0, A1, A2, A3);
    internal::pstore(data2 + 0 * PacketSize, A0);
    internal::pstore(data2 + 1 * PacketSize, A1);
    internal::pstore(data2 + 2 * PacketSize, A2);
    internal::pstore(data2 + 3 * PacketSize, A3);
    VERIFY(test::areEqualBits(ref, data2, 4 * PacketSize, false) && "internal::pbroadcast4");
  }

  {
    for (int i = 0; i < PacketSize * 2; ++i) ref[i] = data1[i / PacketSize];
    Packet A0, A1;
    internal::pbroadcast2<Packet>(data1, A0, A1);
    internal::pstore(data2 + 0 * PacketSize, A0);
    internal::pstore(data2 + 1 * PacketSize, A1);
    VERIFY(test::areEqualBits(ref, data2, 2 * PacketSize, false) && "internal::pbroadcast2");
  }

  VERIFY(internal::isApprox(data1[0], internal::pfirst(internal::pload<Packet>(data1))) && "internal::pfirst");

  if (PacketSize > 2) {
    // apply different offsets to check that ploadquad is robust to unaligned inputs
    for (int offset = 0; offset < 4; ++offset) {
      for (int i = 0; i < PacketSize / 4; ++i)
        ref[4 * i + 0] = ref[4 * i + 1] = ref[4 * i + 2] = ref[4 * i + 3] = data1[offset + i];
      internal::pstore(data2, internal::ploadquad<Packet>(data1 + offset));
      VERIFY(test::areEqualBits(ref, data2, PacketSize, false) && "ploadquad");
    }
  }

  // Match the packet reduction's accumulation precision. test::REF_ADD also preserves signed wrapping and Boolean OR
  // semantics and avoids MSVC C4804 for raw Boolean addition.
  using ReduxReferenceScalar = predux_reference_scalar_t<Packet>;
  ReduxReferenceScalar redux_ref(0);
  for (int i = 0; i < PacketSize; ++i)
    redux_ref = test::REF_ADD(redux_ref, static_cast<ReduxReferenceScalar>(data1[i]));
  ref[0] = static_cast<Scalar>(redux_ref);
  VERIFY(test::isApproxAbs(ref[0], internal::predux(internal::pload<Packet>(data1)), refvalue) && "internal::predux");

  if (!std::is_same<Packet, typename internal::unpacket_traits<Packet>::half>::value) {
    int HalfPacketSize = PacketSize > 4 ? PacketSize / 2 : PacketSize;
    for (int i = 0; i < HalfPacketSize; ++i) ref[i] = Scalar(0);
    for (int i = 0; i < PacketSize; ++i) ref[i % HalfPacketSize] = test::REF_ADD(ref[i % HalfPacketSize], data1[i]);
    internal::pstore(data2, internal::predux_half(internal::pload<Packet>(data1)));
    VERIFY(test::areApprox(ref, data2, HalfPacketSize) && "internal::predux_half");
  }

  // Avoid overflows.
  if (NumTraits<Scalar>::IsInteger && NumTraits<Scalar>::IsSigned &&
      Eigen::internal::unpacket_traits<Packet>::size > 1) {
    Scalar limit = static_cast<Scalar>(
        static_cast<RealScalar>(std::pow(static_cast<double>(numext::real(NumTraits<Scalar>::highest())),
                                         1.0 / static_cast<double>(Eigen::internal::unpacket_traits<Packet>::size))));
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = internal::random<Scalar>(Scalar(0) - limit, limit);
    }
  } else if (!NumTraits<Scalar>::IsInteger && !NumTraits<Scalar>::IsComplex && !std::is_same<Scalar, bool>::value) {
    // Prevent very small product results by adjusting range.  Otherwise,
    // we may end up with multiplying e.g. 32 Eigen::halfs with values < 1.
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = test::REF_MUL(internal::random<Scalar>(Scalar(0.5), Scalar(1)),
                               (internal::random<bool>() ? Scalar(-1) : Scalar(1)));
    }
  }
  ref[0] = Scalar(1);
  for (int i = 0; i < PacketSize; ++i) ref[0] = test::REF_MUL(ref[0], data1[i]);
  VERIFY(internal::isApprox(ref[0], internal::predux_mul(internal::pload<Packet>(data1))) && "internal::predux_mul");

  // GeneralBlockPanelKernel also checks PacketBlock<Packet,(PacketSize%4)==0?4:PacketSize>;
  if (PacketSize > 4 && PacketSize % 4 == 0) {
    internal::PacketBlock<Packet, PacketSize % 4 == 0 ? 4 : PacketSize> kernel2;
    for (int i = 0; i < 4; ++i) {
      kernel2.packet[i] = internal::pload<Packet>(data1 + i * PacketSize);
    }
    ptranspose(kernel2);
    int data_counter = 0;
    for (int i = 0; i < PacketSize; ++i) {
      for (int j = 0; j < 4; ++j) {
        data2[data_counter++] = data1[j * PacketSize + i];
      }
    }
    for (int i = 0; i < 4; ++i) {
      internal::pstore(data3, kernel2.packet[i]);
      for (int j = 0; j < PacketSize; ++j) {
        VERIFY(test::isApproxAbs(data3[j], data2[i * PacketSize + j], refvalue) && "ptranspose");
      }
    }
  }

  {
    for (int i = 0; i < PacketSize; ++i) {
      // "if" mask
      // Note: it's UB to load 0xFF directly into a `bool`.
      uint8_t v =
          internal::random<bool>() ? (std::is_same<Scalar, bool>::value ? static_cast<uint8_t>(true) : 0xff) : 0;
      // Avoid strict aliasing violation by using memset.
      memset(static_cast<void*>(data1 + i), v, sizeof(Scalar));
      // "then" packet
      data1[i + PacketSize] = internal::random<Scalar>();
      // "else" packet
      data1[i + 2 * PacketSize] = internal::random<Scalar>();
    }
    CHECK_CWISE3_IF(true, internal::pselect, internal::pselect);
  }

  for (int i = 0; i < size; ++i) {
    data1[i] = internal::random<Scalar>();
  }
  CHECK_CWISE1(internal::pzero, internal::pzero);
  CHECK_CWISE2_IF(true, internal::por, internal::por);
  CHECK_CWISE2_IF(true, internal::pxor, internal::pxor);
  CHECK_CWISE2_IF(true, internal::pand, internal::pand);

  packetmath_boolean_mask_ops<Scalar, Packet>();
  packetmath_pnot_ptrue<Scalar, Packet>();
  packetmath_pcast_ops_runner<Scalar, Packet>::run();
  packetmath_minus_zero_add_test<Scalar, Packet>::run();
  packetmath_integer_predicates_test<Scalar, Packet>::run();
  packetmath_float_predicates_test<Scalar, Packet>::run();
  packetmath_64bit_boundary_test<Scalar, Packet>::run();

  packetmath_fused_madd<Scalar, Packet>();
  packetmath_madd_variants_fusion<Scalar, Packet>();
#if !defined(__FAST_MATH__)  // -fno-signed-zeros leaves the sign of a zero unspecified
  packetmath_madd_variants_zero_sign<Scalar, Packet>();
#endif
  CHECK_CWISE3_IF(PacketTraits::HasMul && PacketTraits::HasAdd, REF_MADD, internal::pmadd);
  if (!std::is_same<Scalar, bool>::value && NumTraits<Scalar>::IsSigned) {
    nmsub_test<Scalar, Packet>(data1, data2, ref, PacketSize);
  }

  // For pmsub, pnmadd, the values can cancel each other to become near zero,
  // which can lead to very flaky tests. Here we ensure the signs are such that
  // they do not cancel.
  for (int i = 0; i < PacketSize; ++i) {
    data1[i] = abs_helper(internal::random<Scalar>());
    data1[i + PacketSize] = abs_helper(internal::random<Scalar>());
    data1[i + 2 * PacketSize] = Scalar(0) - abs_helper(internal::random<Scalar>());
  }
  if (!std::is_same<Scalar, bool>::value && NumTraits<Scalar>::IsSigned) {
    CHECK_CWISE3_IF(PacketTraits::HasMul && PacketTraits::HasSub, REF_MSUB, internal::pmsub);
    CHECK_CWISE3_IF(PacketTraits::HasMul && PacketTraits::HasSub, REF_NMADD, internal::pnmadd);
  }

  CHECK_CWISE1_IF(PacketTraits::HasSqrt, numext::sqrt, internal::psqrt);
  CHECK_CWISE1_IF(PacketTraits::HasRsqrt, numext::rsqrt, internal::prsqrt);
  CHECK_CWISE1_IF(PacketTraits::HasCbrt, numext::cbrt, internal::pcbrt);
}

// A part of a complex logarithm: NaN for NaN, the same infinity, a zero of the same sign, or within 8 eps.
template <typename RealScalar>
bool log_part_matches(const RealScalar& actual, const RealScalar& expected) {
  if ((numext::isnan)(expected)) return (numext::isnan)(actual);
  if ((numext::isinf)(expected) || expected == RealScalar(0)) {
    return actual == expected && std::signbit(actual) == std::signbit(expected);
  }
  return numext::abs(actual - expected) <= RealScalar(8) * NumTraits<RealScalar>::epsilon() * numext::abs(expected);
}

// phypot_complex, the modulus of plog, is within 0.5 + O(u) ulp of sqrt(a^2 + b^2): correctly rounded except within
// O(u) ulp of a rounding midpoint. The test allows 0.5 + 2^-8 ulp in the wider type W, whose own error is below 2^-8
// ulp when it has 8 more significand bits. The larger component falls in either lane, so the test covers the order of
// the components and, without FMA, the exact residuals.
template <typename Scalar, typename Packet, typename W, std::enable_if_t<!internal::is_scalar<Packet>::value, int> = 0>
void complex_hypot_test() {
  using RealScalar = typename Scalar::value_type;
  constexpr int digits = std::numeric_limits<RealScalar>::digits;
  if (std::numeric_limits<W>::digits < digits + 8) return;
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[PacketSize];
  // The last case is a = b^2 with b the smallest odd integer whose square has ulp 1: sqrt(a^2 + a) = a + 1/2 - 1/(8a)
  // + ..., which the result rounds up to a + 1. That is 0.5 + 2^-26 ulp off for float, within the bound but not the
  // correctly rounded value.
  RealScalar b = std::ceil(std::sqrt(std::ldexp(RealScalar(1), digits - 1)));
  if (std::fmod(b, RealScalar(2)) == RealScalar(0)) b += RealScalar(1);
  const Scalar cases[] = {Scalar(RealScalar(3), RealScalar(-4)),
                          Scalar(RealScalar(-4), RealScalar(3)),
                          Scalar(RealScalar(0), RealScalar(-2)),
                          Scalar(RealScalar(2), RealScalar(0)),
                          Scalar(RealScalar(5), RealScalar(5)),
                          Scalar(RealScalar(1), RealScalar(-1)),
                          Scalar(b * b, b)};
  constexpr int num_cases = 7;
  for (int trial = 0; trial < 1024; ++trial) {
    for (int i = 0; i < PacketSize; ++i) {
      if (trial < num_cases) {
        data1[i] = cases[trial];
        continue;
      }
      const RealScalar re =
          std::ldexp(internal::random<RealScalar>(RealScalar(-4), RealScalar(4)), internal::random<int>(-20, 20));
      const RealScalar im =
          std::ldexp(internal::random<RealScalar>(RealScalar(-4), RealScalar(4)), internal::random<int>(-20, 20));
      data1[i] = Scalar(re, im);
    }
    internal::pstore(data2, internal::phypot_complex(internal::pload<Packet>(data1)));
    for (int i = 0; i < PacketSize; ++i) {
      const W re = W(data1[i].real()), im = W(data1[i].imag());
      const W ref = std::sqrt(re * re + im * im);
      const W ulp = std::ldexp(W(1), std::ilogb(ref) - digits + 1);
      const W tol = (W(0.5) + std::ldexp(W(1), -8)) * ulp;
      VERIFY(numext::abs(W(data2[i].real()) - ref) <= tol && "internal::phypot_complex");
      VERIFY_IS_EQUAL(data2[i].real(), data2[i].imag());
    }
  }
}
template <typename Scalar, typename Packet, typename W, std::enable_if_t<internal::is_scalar<Packet>::value, int> = 0>
void complex_hypot_test() {}

// Notice that this definition works for complex types as well.
// std::log2 only supports real types, not complex.
template <typename Scalar>
Scalar log2(Scalar x) {
  return Scalar(EIGEN_LOG2E) * std::log(x);
}

// pexp2 is exact at integers, also for subnormal results, and within 2 ulps elsewhere: the budget leaves std::exp2
// one ulp of its own.
template <typename Scalar, typename Packet>
std::enable_if_t<std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value> packetmath_exp2() {
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[PacketSize] = {};
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[PacketSize] = {};
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[PacketSize] = {};
  test::packet_helper<internal::packet_traits<Scalar>::HasExp, Packet> h;
  const int max_exponent = std::numeric_limits<Scalar>::max_exponent;
#if EIGEN_ARCH_ARM  // 32-bit ARM flushes subnormals.
  const int min_exponent = std::numeric_limits<Scalar>::min_exponent - 1;
#else
  const int min_exponent = std::numeric_limits<Scalar>::min_exponent - std::numeric_limits<Scalar>::digits;
#endif
  for (int k = min_exponent; k < max_exponent; k += PacketSize) {
    for (int i = 0; i < PacketSize; ++i) {
      const int n = numext::mini(k + i, max_exponent - 1);
      data1[i] = Scalar(n);
      ref[i] = std::ldexp(Scalar(1), n);
    }
    h.store(data2, internal::pexp2(h.load(data1)));
    VERIFY(test::areWithinUlps(ref, data2, PacketSize, 0));
  }
  // Just below 2^max_exponent the result is finite, though 2^max_exponent is not; just below 2^min_exponent it rounds
  // to the smallest subnormal or to zero.
  const Scalar edges[] = {
    Scalar(max_exponent) - Scalar(0.25),
    Scalar(max_exponent) - Scalar(0.5),
    Scalar(max_exponent) - Scalar(0.75),
#if !EIGEN_ARCH_ARM
    Scalar(min_exponent) - Scalar(0.25),
    Scalar(min_exponent) - Scalar(0.75),
    Scalar(min_exponent) - Scalar(1.25)
#endif
  };
  for (const Scalar edge : edges) {
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = edge;
      ref[i] = std::exp2(edge);
    }
    h.store(data2, internal::pexp2(h.load(data1)));
    VERIFY(test::areWithinUlps(ref, data2, PacketSize, 3));
  }
  for (int j = 0; j < 1000; ++j) {
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = internal::random<Scalar>(Scalar(min_exponent), Scalar(max_exponent - 1));
      ref[i] = std::exp2(data1[i]);
    }
    h.store(data2, internal::pexp2(h.load(data1)));
    VERIFY(test::areWithinUlps(ref, data2, PacketSize, 3));
  }
}

template <typename Scalar, typename Packet>
std::enable_if_t<!(std::is_same<Scalar, float>::value || std::is_same<Scalar, double>::value)> packetmath_exp2() {}

// Out of line, so that the compiler cannot move the arithmetic across the MXCSR writes of ScopedFlushToZero.
template <typename Scalar, typename Packet>
EIGEN_DONT_INLINE void preciprocal_out_of_line(const Scalar* in, Scalar* out) {
  internal::pstoreu(out, internal::preciprocal(internal::ploadu<Packet>(in)));
}

// Positive inputs and their correctly rounded cube roots, for the scalar types whose pcbrt Eigen implements.
template <typename Scalar>
void cbrt_reference_cases(std::vector<Scalar>&, std::vector<Scalar>&) {}

// Every 4099th positive normal float. Rounding the double cube root to float is correct unless the root lies within
// the double result's own error of a tie.
template <>
void cbrt_reference_cases<float>(std::vector<float>& x, std::vector<float>& root) {
  const uint32_t first = numext::bit_cast<uint32_t>((std::numeric_limits<float>::min)());
  const uint32_t last = numext::bit_cast<uint32_t>((std::numeric_limits<float>::max)());
  for (uint32_t bits = first; bits <= last - 4099; bits += 4099) {
    x.push_back(numext::bit_cast<float>(bits));
    root.push_back(static_cast<float>(std::cbrt(static_cast<double>(x.back()))));
  }
}

// MPFR 4.2.2, 256-bit precision, rounded to binary64. Each root is at least 0.1 ulp from a rounding tie, and a last
// Halley step that rounds x^3 before subtracting y returns its other neighbor.
template <>
void cbrt_reference_cases<double>(std::vector<double>& x, std::vector<double>& root) {
  const double cases[][2] = {
      {0.18013416222233058, 0.5647618619185174},          {0.15310688445153733, 0.53497264186131777},
      {0.15327741726952843, 0.53517118843475819},         {0.47482197432657092, 0.78014788688707715},
      {0.31625373373598953, 0.68131071713251545},         {0.47658648258417335, 0.78111307369155669},
      {0.5537246322732402, 0.82116660850981227},          {0.53370972142842854, 0.81115099358485165},
      {0.92197392523616761, 0.97328391543183956},         {9.3498428247815258e+307, 4.5387344090125383e+102},
      {1.6780155976763964e+308, 5.5156749509509581e+102}, {3.4858015377988128e-308, 3.2666370667011993e-103},
      {2.6005499141127416e-308, 2.9627049150169423e-103}, {1.2715447178055326e-308, 2.3340521001251932e-103},
      {5.7180867200970447e-309, 1.7882033844618994e-103}, {8.4742647400368931e-309, 2.0387658128141908e-103},
      {6.1291250874326263e+127, 3.9427523107707106e+42},  {4.9356702477391164e+127, 3.6681637292595391e+42},
      {5.1224989971400593e-173, 3.7138750997329156e-58},  {4.0116356813955878e-173, 3.4232648056458648e-58},
  };
  for (const auto& c : cases) {
    x.push_back(c[0]);
    root.push_back(c[1]);
  }
}

// pcbrt stays within one ulp of the correctly rounded cube root. With a fused pmadd the last Halley step evaluates
// its residual to working precision, and the double cases must then round correctly.
template <typename Scalar, typename Packet>
void packetmath_cbrt_accuracy() {
  constexpr bool kHasCbrt = internal::packet_traits<Scalar>::HasCbrt;
  if (!kHasCbrt) return;
  const test::packet_helper<kHasCbrt, Packet> h;
  std::vector<Scalar> x, root;
  cbrt_reference_cases<Scalar>(x, root);
  const uint64_t budget = (std::is_same<Scalar, double>::value && internal::is_fused_madd<Packet>::value) ? 0 : 1;
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data1[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data2[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar ref[PacketSize];
  const size_t count = x.size();
  for (size_t start = 0; start < count; start += static_cast<size_t>(PacketSize)) {
    for (int i = 0; i < PacketSize; ++i) {
      // Alternate the sign from lane to lane; the last packet wraps around.
      const size_t k = (start + static_cast<size_t>(i)) % count;
      const Scalar sign = (k % 2 == 0) ? Scalar(1) : Scalar(-1);
      data1[i] = sign * x[k];
      ref[i] = sign * root[k];
    }
    h.store(data2, internal::pcbrt(h.load(data1)));
    VERIFY(test::areWithinUlps(ref, data2, PacketSize, budget) && "pcbrt");
  }
}

// pcbrt passes zero, infinite and NaN lanes through and scales subnormal lanes on a branch that the whole packet
// takes. Each lane of a packet that mixes such lanes with regular ones, or with each other, must get its own cube
// root. Every finite input is m^3 * 2^(3k), whose root m * 2^k is exact.
template <typename Scalar, typename Packet, std::enable_if_t<!bool(internal::packet_traits<Scalar>::HasCbrt), int> = 0>
void packetmath_cbrt_mixed_lanes() {}

template <typename Scalar, typename Packet, std::enable_if_t<bool(internal::packet_traits<Scalar>::HasCbrt), int> = 0>
void packetmath_cbrt_mixed_lanes() {
  using Case = std::pair<Scalar, Scalar>;  // an input and its cube root
  const test::packet_helper<true, Packet> h;
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data1[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data2[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar ref[PacketSize];
  const auto cube = [](int m, int k) {
    return Case(std::ldexp(Scalar(m) * Scalar(m) * Scalar(m), 3 * k), std::ldexp(Scalar(m), k));
  };

  std::vector<Case> regular;
  for (int i = 0; i < PacketSize; ++i) {
    const Case c = cube(3 + 2 * (i % 32), i % 5 - 2);
    regular.push_back((i % 2 == 0) ? c : Case(-c.first, -c.second));
  }

  std::vector<Case> special{Case(Scalar(0), Scalar(0))};
#if !EIGEN_ARCH_ARM  // 32-bit ARM flushes subnormals.
  if (std::numeric_limits<Scalar>::has_denorm == std::denorm_present) {
    // The smallest subnormal 2^(3k), and the largest subnormal m^3 * 2^(3k) for that k, which fills the significand.
    constexpr int kDigits = std::numeric_limits<Scalar>::digits;
    constexpr int kMinExponent = std::numeric_limits<Scalar>::min_exponent;
    constexpr int kMinK = -((kDigits - kMinExponent) / 3);
    const Scalar limit = std::ldexp(Scalar(1), kMinExponent - 1 - 3 * kMinK);
    int m = 1;
    while (Scalar(m + 2) * Scalar(m + 2) * Scalar(m + 2) < limit) m += 2;
    special.push_back(cube(1, kMinK));
    special.push_back(cube(m, kMinK));
  }
#endif
  special.emplace_back(std::numeric_limits<Scalar>::infinity(), std::numeric_limits<Scalar>::infinity());
  special.emplace_back(std::numeric_limits<Scalar>::quiet_NaN(), std::numeric_limits<Scalar>::quiet_NaN());
  for (size_t i = 0, count = special.size(); i < count; ++i) {
    special.emplace_back(-special[i].first, -special[i].second);
  }

  const auto check = [&]() {
    h.store(data2, internal::pcbrt(h.load(data1)));
    for (int i = 0; i < PacketSize; ++i) {
      if ((numext::isnan)(ref[i])) {
        VERIFY((numext::isnan)(data2[i]));
      } else if ((numext::isinf)(ref[i]) || ref[i] == Scalar(0)) {
        VERIFY(data2[i] == ref[i]);
        VERIFY(((numext::signbit)(data2[i]) == Scalar(0)) == ((numext::signbit)(ref[i]) == Scalar(0)));
      } else {
        // The budget of packetmath_cbrt_accuracy.
        VERIFY(test::areWithinUlps(&ref[i], &data2[i], 1, 1) && "pcbrt");
      }
    }
  };

  // One special lane among regular ones, in each position.
  for (const Case& c : special) {
    for (int lane = 0; lane < PacketSize; ++lane) {
      for (int i = 0; i < PacketSize; ++i) {
        const Case& lane_case = (i == lane) ? c : regular[i];
        data1[i] = lane_case.first;
        ref[i] = lane_case.second;
      }
      check();
    }
  }
  // Special lanes only, of every kind that fits.
  for (size_t shift = 0; shift < special.size(); ++shift) {
    for (int i = 0; i < PacketSize; ++i) {
      const Case& lane_case = special[(shift + static_cast<size_t>(i)) % special.size()];
      data1[i] = lane_case.first;
      ref[i] = lane_case.second;
    }
    check();
  }
}

// Arguments and their correctly rounded expm1, MPFR 4.2.2 at 256-bit precision, each at least 0.1 ulp from a rounding
// tie: tiny arguments on both sides of the threshold below which x is returned, both sides of the points +-ln(2)/2
// where the multiple of ln(2) in the reduction changes, and the ends of the range, where the result is -1 or near the
// overflow threshold.
template <typename Scalar>
void expm1_reference_cases(std::vector<Scalar>&, std::vector<Scalar>&) {}

template <>
void expm1_reference_cases<float>(std::vector<float>& x, std::vector<float>& ref) {
  const float cases[][2] = {
      {1.00000001e-10f, 1.00000001e-10f},
      {-3.0999999e-08f, -3.0999999e-08f},
      {2.50000003e-08f, 2.50000003e-08f},
      {0.00100000005f, 0.00100050017f},
      {-0.0199999996f, -0.0198013261f},
      {0.346500009f, 0.414109498f},
      {0.346700013f, 0.414392352f},
      {-0.346500009f, -0.292841196f},
      {-0.346700013f, -0.292982608f},
      {0.5f, 0.648721278f},
      {1.0f, 1.71828187f},
      {-1.0f, -0.63212055f},
      {1.5f, 3.48168898f},
      {3.0f, 19.085537f},
      {-5.0f, -0.993262053f},
      {10.3999996f, 32858.6133f},
      {17.3999996f, 36034940.0f},
      {18.0f, 65659968.0f},
      {40.0f, 2.3538527e+17f},
      {88.0f, 1.65163627e+38f},
      {88.6999969f, 3.32597686e+38f},
      {-10.0f, -0.999954581f},
      {-16.5f, -0.99999994f},
      {-17.5f, -1.0f},
      {-18.5f, -1.0f},
      {-30.0f, -1.0f},
      {-104.0f, -1.0f},
  };
  for (const auto& c : cases) {
    x.push_back(c[0]);
    ref.push_back(c[1]);
  }
}

template <>
void expm1_reference_cases<double>(std::vector<double>& x, std::vector<double>& ref) {
  const double cases[][2] = {
      {9.9999999999999995e-21, 9.9999999999999995e-21},
      {-6.0000000000000001e-17, -6.0000000000000001e-17},
      {4.9999999999999999e-17, 4.9999999999999999e-17},
      {0.001, 0.0010005001667083417},
      {-0.02, -0.019801326693244699},
      {0.34599999999999997, 0.41340261581767701},
      {0.3468, 0.41453379031980275},
      {-0.34599999999999997, -0.29248751289349828},
      {-0.34670000000000001, -0.29298259833435258},
      {0.51000000000000001, 0.66529119494588629},
      {1.0, 1.7182818284590453},
      {-1.0, -0.63212055882855767},
      {1.5, 3.481689070338065},
      {3.0, 19.085536923187668},
      {-5.0, -0.99326205300091452},
      {20.0, 485165194.40979028},
      {36.399999999999999, 6431601699236622.0},
      {37.0, 11719142372802610.0},
      {100.0, 2.6881171418161356e+43},
      {700.0, 1.0142320547350045e+304},
      {709.70000000000005, 1.6549840276802644e+308},
      {-20.0, -0.99999999793884642},
      {-36.0, -0.99999999999999978},
      {-37.5, -1.0},
      {-40.0, -1.0},
      {-745.0, -1.0},
  };
  for (const auto& c : cases) {
    x.push_back(c[0]);
    ref.push_back(c[1]);
  }
}

// pexpm1 stays within 2 ulps of the correctly rounded value over the whole range. A different case goes into every
// lane, so that the reductions of neighboring lanes differ.
template <typename Scalar, typename Packet>
void packetmath_expm1_accuracy() {
  constexpr bool kHasExpm1 = internal::packet_traits<Scalar>::HasExpm1;
  if (!kHasExpm1) return;
  const test::packet_helper<kHasExpm1, Packet> h;
  std::vector<Scalar> x, expected;
  expm1_reference_cases<Scalar>(x, expected);
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data1[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data2[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar ref[PacketSize];
  const size_t count = x.size();
  for (size_t start = 0; start < count; start += static_cast<size_t>(PacketSize)) {
    for (int i = 0; i < PacketSize; ++i) {
      // The last packet wraps around.
      const size_t k = (start + static_cast<size_t>(i)) % count;
      data1[i] = x[k];
      ref[i] = expected[k];
    }
    h.store(data2, internal::pexpm1(h.load(data1)));
    VERIFY(test::areWithinUlps(ref, data2, PacketSize, 2) && "pexpm1");
  }
}

// Arguments and their correctly rounded values, MPFR 4.2.2 at 256-bit precision, for the float asin and the double
// atan: tiny arguments, both sides of the point where the reduction changes (|x| = 1/2 for asin, |x| = 1 for atan),
// the ends of the range, and arguments at which earlier versions of these functions were 3 to 5 ulps off.
template <typename Scalar>
void inverse_trig_reference_cases(std::vector<Scalar>&, std::vector<Scalar>&) {}

// asin
template <>
void inverse_trig_reference_cases<float>(std::vector<float>& x, std::vector<float>& ref) {
  const float cases[][2] = {
      {1.00000001e-10f, 1.00000001e-10f},
      {-2.99999992e-05f, -2.99999992e-05f},
      {0.00179415278f, 0.00179415371f},
      {0.0292779095f, 0.029282093f},
      {0.25f, 0.252680242f},
      {-0.499900013f, -0.523483336f},
      {0.5f, 0.52359879f},
      {0.50000006f, 0.52359885f},
      {0.500000656f, 0.523599505f},
      {-0.660105288f, -0.720958889f},
      {0.75f, 0.848062098f},
      {0.899999976f, 1.11976945f},
      {-0.999000013f, -1.52607155f},
      {0.99999994f, 1.57045102f},
      {-0.99999994f, -1.57045102f},
      {1.0f, 1.57079637f},
      {-1.0f, -1.57079637f},
  };
  for (const auto& c : cases) {
    x.push_back(c[0]);
    ref.push_back(c[1]);
  }
}

// atan
template <>
void inverse_trig_reference_cases<double>(std::vector<double>& x, std::vector<double>& ref) {
  const double cases[][2] = {
      {9.9999999999999995e-21, 9.9999999999999995e-21},
      {0.001, 0.00099999966666686679},
      {0.5, 0.46364760900080609},
      {0.91040292374717979, 0.73853293406351039},
      {-0.97845380923446557, -0.77450817500143465},
      {0.99999999999999989, 0.78539816339744828},
      {1.0, 0.78539816339744828},
      {1.0000000000000002, 0.78539816339744839},
      {-1.0231943601476432, -0.79686188855961293},
      {1.0467875081299658, 0.80825317943994035},
      {1.5, 0.98279372324732905},
      {3.0, 1.2490457723982544},
      {-8.0, -1.4464413322481351},
      {1000000.0, 1.5707953267948966},
      {1e+20, 1.5707963267948966},
      {1.0000000000000001e+300, 1.5707963267948966},
  };
  for (const auto& c : cases) {
    x.push_back(c[0]);
    ref.push_back(c[1]);
  }
}

// The float pasin and the double patan stay within 2 ulps of the correctly rounded value. A different case goes into
// every lane, so that neighboring lanes take different branches of the reduction.
template <typename Scalar, typename Packet, bool Cond, typename Op>
void packetmath_inverse_trig_accuracy(const Op& op) {
  if (!Cond) return;
  const test::packet_helper<Cond, Packet> h;
  std::vector<Scalar> x, expected;
  inverse_trig_reference_cases<Scalar>(x, expected);
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data1[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data2[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar ref[PacketSize];
  const size_t count = x.size();
  for (size_t start = 0; start < count; start += static_cast<size_t>(PacketSize)) {
    for (int i = 0; i < PacketSize; ++i) {
      // The last packet wraps around.
      const size_t k = (start + static_cast<size_t>(i)) % count;
      data1[i] = x[k];
      ref[i] = expected[k];
    }
    h.store(data2, op(h.load(data1)));
    VERIFY(test::areWithinUlps(ref, data2, PacketSize, 2) && "pasin (float) or patan (double)");
  }
}

// Functions, arguments and the correctly rounded value of sinh (0), cosh (1), asinh (2), acosh (3) and atanh (4),
// MPFR 4.2.2 at 256-bit precision, each at least 0.1 ulp from a rounding tie: tiny arguments, both sides of the
// points where a function changes branch, sinh and cosh between the overflow thresholds of exp and their own, and
// the ends of each domain.
template <typename Scalar>
struct hyperbolic_reference_case {
  int function;
  Scalar x;
  Scalar expected;
};

template <typename Scalar>
void hyperbolic_reference_cases(std::vector<hyperbolic_reference_case<Scalar>>&) {}

template <>
void hyperbolic_reference_cases<float>(std::vector<hyperbolic_reference_case<float>>& cases) {
  cases = {
      {0, 1.00000001e-10f, 1.00000001e-10f},
      {0, -2.99999992e-05f, -2.99999992e-05f},
      {0, 0.600000024f, 0.636653602f},
      {0, -0.99000001f, -1.1598289f},
      {0, 1.0f, 1.17520118f},
      {0, 1.00999999f, 1.19069099f},
      {0, -3.29999995f, -13.5378771f},
      {0, 10.3999996f, 16429.8066f},
      {0, 19.8999996f, 219497728.0f},
      {0, -45.0f, -1.74671353e+19f},
      {0, 88.0f, 8.25818133e+37f},
      {0, 88.8000031f, 1.83789765e+38f},
      {0, 89.1999969f, 2.74180432e+38f},
      {0, 89.3499985f, 3.18552706e+38f},
      {0, -89.4000015f, -3.34886272e+38f},
      {1, 1.00000001e-10f, 1.0f},
      {1, 0.5f, 1.12762594f},
      {1, -1.20000005f, 1.81065559f},
      {1, 3.29999995f, 13.5747604f},
      {1, 10.3999996f, 16429.8066f},
      {1, 19.8999996f, 219497728.0f},
      {1, -45.0f, 1.74671353e+19f},
      {1, 88.8000031f, 1.83789765e+38f},
      {1, 89.1999969f, 2.74180432e+38f},
      {1, 89.3499985f, 3.18552706e+38f},
      {1, -89.4000015f, 3.34886272e+38f},
      {2, 9.99999968e-21f, 9.99999968e-21f},
      {2, 0.000199999995f, 0.000199999995f},
      {2, -0.000239999994f, -0.000239999994f},
      {2, 0.000250000012f, 0.000250000012f},
      {2, -0.000300000014f, -0.000300000014f},
      {2, 0.0199999996f, 0.0199986659f},
      {2, 0.699999988f, 0.652666569f},
      {2, -1.5f, -1.19476318f},
      {2, 100.0f, 5.29834223f},
      {2, 8.99999949e+09f, 23.6136379f},
      {2, 1.10000005e+10f, 23.8143082f},
      {2, -3.00000006e+20f, -47.8434601f},
      {2, 3.00000001e+38f, 89.2899933f},
      {3, 1.00000012f, 0.00048828125f},
      {3, 1.00100005f, 0.044718679f},
      {3, 2.5f, 1.56679928f},
      {3, 8.99999949e+09f, 23.6136379f},
      {3, 1.10000005e+10f, 23.8143082f},
      {3, 3.00000001e+38f, 89.2899933f},
      {4, 1.00000001e-10f, 1.00000001e-10f},
      {4, 0.100000001f, 0.100335352f},
      {4, -0.49000001f, -0.536060333f},
      {4, 0.5f, 0.549306154f},
      {4, 0.50999999f, 0.562729776f},
      {4, -0.899999976f, -1.47221935f},
      {4, 0.999000013f, 3.80020761f},
      {4, 0.99999994f, 8.66434002f},
      {4, -0.800000012f, -1.09861231f},
      {4, 0.625f, 0.733168542f},
  };
}

template <>
void hyperbolic_reference_cases<double>(std::vector<hyperbolic_reference_case<double>>& cases) {
  cases = {
      {0, 9.9999999999999995e-21, 9.9999999999999995e-21},
      {0, -3e-09, -3e-09},
      {0, 0.5, 0.52109530549374738},
      {0, -0.98999999999999999, -1.1598288906636083},
      {0, 1.0, 1.1752011936438014},
      {0, 1.01, 1.1906910177226966},
      {0, -3.2999999999999998, -13.537877876628322},
      {0, 10.4, 16429.81282200542},
      {0, 19.800000000000001, 198609832.90254205},
      {0, 20.100000000000001, 268095232.21469483},
      {0, -45.0, -1.7467135528742547e+19},
      {0, 700.0, 5.0711602736750225e+303},
      {0, 709.89999999999998, 1.010701028059782e+308},
      {0, 710.39999999999998, 1.6663642832806496e+308},
      {0, -710.47000000000003, -1.7871893267684048e+308},
      {1, 9.9999999999999995e-21, 1.0},
      {1, 0.5, 1.1276259652063807},
      {1, -1.0, 1.5430806348152437},
      {1, 3.2999999999999998, 13.574761044029561},
      {1, 10.4, 16429.812852437903},
      {1, 19.899999999999999, 219497811.36775291},
      {1, 20.100000000000001, 268095232.21469483},
      {1, -45.0, 1.7467135528742547e+19},
      {1, 709.89999999999998, 1.010701028059782e+308},
      {1, 710.39999999999998, 1.6663642832806496e+308},
      {1, -710.47000000000003, 1.7871893267684048e+308},
      {2, 9.9999999999999993e-41, 9.9999999999999993e-41},
      {2, 1e-08, 1e-08},
      {2, -1.4e-08, -1.4e-08},
      {2, 1.6000000000000001e-08, 1.6000000000000001e-08},
      {2, -2.9999999999999997e-08, -2.9999999999999991e-08},
      {2, 0.02, 0.019998666906609539},
      {2, 0.69999999999999996, 0.65266656608235574},
      {2, 100.0, 5.2983423656105888},
      {2, 8.9999999999999996e+149, 345.97555061400897},
      {2, -2.9999999999999999e+200, -462.30877806803721},
      {2, 1.6999999999999999e+308, 710.41998407378821},
      {3, 1.0009999999999999, 0.044717633608306849},
      {3, 2.5, 1.5667992369724111},
      {3, 8.9999999999999996e+149, 345.97555061400897},
      {3, 1.6999999999999999e+308, 710.41998407378821},
      {4, 9.9999999999999995e-21, 9.9999999999999995e-21},
      {4, 0.51000000000000001, 0.56272976935214891},
      {4, -0.90000000000000002, -1.4722194895832204},
      {4, 0.99999999999999989, 18.714973875118524},
      {4, -0.75, -0.97295507452765662},
      {4, 0.625, 0.73316853439671348},
  };
}

template <typename Packet>
Packet hyperbolic_function(int function, const Packet& x) {
  switch (function) {
    case 0:
      return internal::psinh(x);
    case 1:
      return internal::pcosh(x);
    case 2:
      return internal::pasinh(x);
    case 3:
      return internal::pacosh(x);
    default:
      return internal::patanh(x);
  }
}

// psinh, pcosh, pasinh and patanh stay within 2 ulps of the correctly rounded value, and pacosh within 3. The cases
// of a function go into consecutive lanes, so that neighboring lanes take different branches.
template <typename Scalar, typename Packet>
void packetmath_hyperbolic_accuracy() {
  using PacketTraits = internal::packet_traits<Scalar>;
  constexpr bool kHasAll = PacketTraits::HasSinh && PacketTraits::HasCosh && PacketTraits::HasASinh &&
                           PacketTraits::HasACosh && PacketTraits::HasATanh;
  if (!kHasAll) return;
  const test::packet_helper<kHasAll, Packet> h;
  std::vector<hyperbolic_reference_case<Scalar>> cases;
  hyperbolic_reference_cases<Scalar>(cases);
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data1[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar data2[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar ref[PacketSize];
  for (int function = 0; function < 5; ++function) {
    std::vector<Scalar> x, expected;
    for (const hyperbolic_reference_case<Scalar>& c : cases) {
      if (c.function == function) {
        x.push_back(c.x);
        expected.push_back(c.expected);
      }
    }
    const size_t count = x.size();
    for (size_t start = 0; start < count; start += static_cast<size_t>(PacketSize)) {
      for (int i = 0; i < PacketSize; ++i) {
        // The last packet wraps around.
        const size_t k = (start + static_cast<size_t>(i)) % count;
        data1[i] = x[k];
        ref[i] = expected[k];
      }
      h.store(data2, hyperbolic_function(function, h.load(data1)));
      VERIFY(test::areWithinUlps(ref, data2, PacketSize, function == 3 ? 3 : 2) && "hyperbolic functions");
    }
  }
}

template <typename Scalar, typename Packet>
void packetmath_real() {
  using PacketTraits = internal::packet_traits<Scalar>;
  const int PacketSize = internal::unpacket_traits<Packet>::size;

  const int size = PacketSize * 4;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[PacketSize * 4] = {};
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[PacketSize * 4] = {};
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[PacketSize * 4] = {};

  if (g_first_pass) packetmath_cbrt_accuracy<Scalar, Packet>();
  if (g_first_pass) packetmath_cbrt_mixed_lanes<Scalar, Packet>();
  if (g_first_pass) packetmath_expm1_accuracy<Scalar, Packet>();
  if (g_first_pass) packetmath_hyperbolic_accuracy<Scalar, Packet>();
  if (g_first_pass) {
    constexpr bool kIsFloat = std::is_same<Scalar, float>::value;
    constexpr bool kIsDouble = std::is_same<Scalar, double>::value;
    packetmath_inverse_trig_accuracy<Scalar, Packet, PacketTraits::HasASin && kIsFloat>(
        [](const auto& a) { return internal::pasin(a); });
    packetmath_inverse_trig_accuracy<Scalar, Packet, PacketTraits::HasATan && kIsDouble>(
        [](const auto& a) { return internal::patan(a); });
  }

  // Negate with -0.
  if (PacketTraits::HasNegate) {
    test::packet_helper<PacketTraits::HasNegate, Packet> h;
    data1[0] = Scalar{-0};
    h.store(data2, internal::pnegate(h.load(data1)));
    using Bits = std::make_unsigned_t<typename internal::make_integer<Scalar>::type>;
    Bits bits = numext::bit_cast<Bits>(data2[0]);
    VERIFY_IS_EQUAL(bits, static_cast<Bits>(Bits(1) << (sizeof(Scalar) * CHAR_BIT - 1)));
  }

  for (int i = 0; i < size; ++i) {
    data1[i] = Scalar(internal::random<double>(0, 1) * std::pow(10., internal::random<double>(-6, 6)));
    data2[i] = Scalar(internal::random<double>(0, 1) * std::pow(10., internal::random<double>(-6, 6)));
  }

  if (internal::random<float>(0, 1) < 0.1f) data1[internal::random<int>(0, PacketSize)] = Scalar(0);

  CHECK_CWISE1_IF(PacketTraits::HasLog, std::log, internal::plog);
  CHECK_CWISE1_IF(PacketTraits::HasLog, log2, internal::plog2);
  CHECK_CWISE1_IF(PacketTraits::HasLog10, std::log10, internal::plog10);
  CHECK_CWISE1_IF(PacketTraits::HasRsqrt, numext::rsqrt, internal::prsqrt);

  for (int i = 0; i < size; ++i) {
    data1[i] = Scalar(internal::random<double>(-1, 1) * std::pow(10., internal::random<double>(-3, 3)));
    data2[i] = Scalar(internal::random<double>(-1, 1) * std::pow(10., internal::random<double>(-3, 3)));
  }
  CHECK_CWISE1_IF(PacketTraits::HasSin, std::sin, internal::psin);
  CHECK_CWISE1_IF(PacketTraits::HasCos, std::cos, internal::pcos);
  CHECK_CWISE1_IF(PacketTraits::HasTan, std::tan, internal::ptan);

  CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::round, internal::pround);
  CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::ceil, internal::pceil);
  CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::floor, internal::pfloor);
  CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::rint, internal::print);
  CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::trunc, internal::ptrunc);
  CHECK_CWISE1_IF(PacketTraits::HasSign, numext::sign, internal::psign);

  packetmath_boolean_mask_ops_real<Scalar, Packet>();

  // Rounding edge cases.
  if (PacketTraits::HasRound) {
    using IntType = typename internal::make_integer<Scalar>::type;
    // Start with values that cannot fit inside an integer, work down to less than one.
    Scalar val =
        numext::mini(Scalar(2) * static_cast<Scalar>(NumTraits<IntType>::highest()), NumTraits<Scalar>::highest());
    std::vector<Scalar> values;
    while (val > Scalar(0.25)) {
      // Cover both even and odd, positive and negative cases.
      values.push_back(val);
      values.push_back(val + Scalar(0.3));
      values.push_back(val + Scalar(0.5));
      values.push_back(val + Scalar(0.8));
      values.push_back(val + Scalar(1));
      values.push_back(val + Scalar(1.3));
      values.push_back(val + Scalar(1.5));
      values.push_back(val + Scalar(1.8));
      values.push_back(-val);
      values.push_back(-val - Scalar(0.3));
      values.push_back(-val - Scalar(0.5));
      values.push_back(-val - Scalar(0.8));
      values.push_back(-val - Scalar(1));
      values.push_back(-val - Scalar(1.3));
      values.push_back(-val - Scalar(1.5));
      values.push_back(-val - Scalar(1.8));
      values.push_back(Scalar(-1.5) + val);  // Bug 1785.
      val = val / Scalar(2);
    }
    values.push_back(NumTraits<Scalar>::infinity());
    values.push_back(-NumTraits<Scalar>::infinity());
    values.push_back(NumTraits<Scalar>::quiet_NaN());

    for (size_t k = 0; k < values.size(); ++k) {
      data1[0] = values[k];
      CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::round, internal::pround);
      CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::ceil, internal::pceil);
      CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::floor, internal::pfloor);
      CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::rint, internal::print);
      CHECK_CWISE1_EXACT_IF(PacketTraits::HasRound, numext::trunc, internal::ptrunc);
    }
  }

  for (int i = 0; i < size; ++i) {
    data1[i] = Scalar(internal::random<double>(-1, 1));
    data2[i] = Scalar(internal::random<double>(-1, 1));
  }
  CHECK_CWISE1_IF(PacketTraits::HasASin, std::asin, internal::pasin);
  CHECK_CWISE1_IF(PacketTraits::HasACos, std::acos, internal::pacos);
  CHECK_CWISE1_IF(PacketTraits::HasATan, std::atan, internal::patan);
  CHECK_CWISE1_IF(PacketTraits::HasATanh, std::atanh, internal::patanh);

  for (int i = 0; i < size; ++i) {
    data1[i] = Scalar(internal::random<double>(-87, 88));
    data2[i] = Scalar(internal::random<double>(-87, 88));
    data1[0] = -NumTraits<Scalar>::infinity();
  }
  CHECK_CWISE1_IF(PacketTraits::HasExp, std::exp, internal::pexp);
  CHECK_CWISE1_IF(PacketTraits::HasExp, std::exp2, internal::pexp2);
  if (PacketTraits::HasExp) packetmath_exp2<Scalar, Packet>();

  CHECK_CWISE1_BYREF1_IF(PacketTraits::HasExp, REF_FREXP, internal::pfrexp);
  if (PacketTraits::HasExp) {
// Check denormals:
#if !EIGEN_ARCH_ARM
    for (int j = 0; j < 3; ++j) {
      data1[0] = Scalar(std::ldexp(1, NumTraits<Scalar>::min_exponent() - j));
      CHECK_CWISE1_BYREF1_IF(PacketTraits::HasExp, REF_FREXP, internal::pfrexp);
      data1[0] = -data1[0];
      CHECK_CWISE1_BYREF1_IF(PacketTraits::HasExp, REF_FREXP, internal::pfrexp);
    }
#endif

    // zero
    data1[0] = Scalar(0);
    CHECK_CWISE1_BYREF1_IF(PacketTraits::HasExp, REF_FREXP, internal::pfrexp);

    // inf and NaN only compare output fraction, not exponent.
    test::packet_helper<PacketTraits::HasExp, Packet> h;
    Packet pout;
    Scalar sout;
    Scalar special[] = {NumTraits<Scalar>::infinity(), -NumTraits<Scalar>::infinity(), NumTraits<Scalar>::quiet_NaN()};
    for (int i = 0; i < 3; ++i) {
      data1[0] = special[i];
      ref[0] = Scalar(REF_FREXP(data1[0], ref[PacketSize]));
      h.store(data2, internal::pfrexp(h.load(data1), h.forward_reference(pout, sout)));
      VERIFY(test::areApprox(ref, data2, 1) && "internal::pfrexp");
    }
  }

  for (int i = 0; i < PacketSize; ++i) {
    data1[i] = Scalar(internal::random<double>(-1, 1));
    data2[i] = Scalar(internal::random<double>(-1, 1));
  }
  for (int i = 0; i < PacketSize; ++i) {
    data1[i + PacketSize] = Scalar(internal::random<int>(-4, 4));
    data2[i + PacketSize] = Scalar(internal::random<double>(-4, 4));
  }
  CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
  // pldexp takes (int)exponent: +-0.75, +-1.75, +-2.75, +-3.75 truncate to a different power than they round to.
  for (int i = 0; i < PacketSize; ++i) {
    data1[i + PacketSize] = Scalar((i % 2 == 0 ? 1 : -1) * ((i / 2) % 4 + 0.75));
  }
  CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
  if (PacketTraits::HasExp) {
    data1[0] = Scalar(-1);
    // underflow to zero
    data1[PacketSize] = Scalar(NumTraits<Scalar>::min_exponent() - 55);
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    // overflow to inf
    data1[PacketSize] = Scalar(NumTraits<Scalar>::max_exponent() + 10);
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    // NaN stays NaN
    data1[0] = NumTraits<Scalar>::quiet_NaN();
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    VERIFY((numext::isnan)(data2[0]));
    // inf stays inf
    data1[0] = NumTraits<Scalar>::infinity();
    data1[PacketSize] = Scalar(NumTraits<Scalar>::min_exponent() - 10);
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    // zero stays zero
    data1[0] = Scalar(0);
    data1[PacketSize] = Scalar(NumTraits<Scalar>::max_exponent() + 10);
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    // Small number big exponent.
    data1[0] = Scalar(std::ldexp(Scalar(1.0), NumTraits<Scalar>::min_exponent() - 1));
    data1[PacketSize] = Scalar(-NumTraits<Scalar>::min_exponent() + NumTraits<Scalar>::max_exponent());
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    // Big number small exponent.
    data1[0] = Scalar(std::ldexp(Scalar(1.0), NumTraits<Scalar>::max_exponent() - 1));
    data1[PacketSize] = Scalar(+NumTraits<Scalar>::min_exponent() - NumTraits<Scalar>::max_exponent());
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    // Near-max magnitude with small negative exponents: a scale factor above
    // one, as the four-factor split's remainder 2^(e - 3 floor(e/4)) was for
    // e in {-1, -2, -5, -6, ...}, overflows ldexp(max, -1) to inf when applied
    // first.
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = (numext::numeric_limits<Scalar>::max)();
      data1[i + PacketSize] = Scalar(-1 - (i % 8));  // -1, -2, ..., -8
    }
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    // For |e| >= 2 * max_exponent, reassociated scale factors overflow and can
    // turn zero into NaN or finite denormal results into infinity.
#if !EIGEN_ARCH_ARM
    const Scalar tiny = std::numeric_limits<Scalar>::denorm_min();
#else
    // 32-bit ARM flushes denormal inputs to zero.
    const Scalar tiny = (std::numeric_limits<Scalar>::min)();
#endif
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = (i % 2) ? tiny : Scalar(0);
      data1[i + PacketSize] = Scalar(2 * NumTraits<Scalar>::max_exponent() + (i % 4));
    }
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = (i % 2) ? Scalar(1) : Scalar(0);
      data1[i + PacketSize] = Scalar(-2 * NumTraits<Scalar>::max_exponent() - (i % 4));
    }
    CHECK_CWISE2_IF(PacketTraits::HasExp, REF_LDEXP, internal::pldexp);
    // An infinite exponent saturates like any exponent past the clamp. ldexp turns an int exponent beyond the range of
    // half into +-inf, and vscalef alone gives NaN for 0 * 2^inf and inf * 2^-inf, and a number for NaN * 2^(+-inf).
    // The scalar pldexp converts the exponent to int, undefined for inf, so only packets are checked.
    if (!internal::is_scalar<Packet>::value && PacketTraits::HasExp) {
      const Scalar inf = NumTraits<Scalar>::infinity(), big = (numext::numeric_limits<Scalar>::max)();
      const Scalar bases[] = {Scalar(0), -Scalar(0), Scalar(1), -big, inf, -inf, NumTraits<Scalar>::quiet_NaN()};
      test::packet_helper<PacketTraits::HasExp, Packet> h;
      for (const int n : {(std::numeric_limits<int>::max)(), (std::numeric_limits<int>::min)()}) {
        for (int k = 0; k < 7; k += PacketSize) {
          for (int i = 0; i < PacketSize; ++i) {
            data1[i] = bases[(k + i) % 7];
            data1[i + PacketSize] = n > 0 ? inf : -inf;
            ref[i] = static_cast<Scalar>(std::ldexp(static_cast<double>(data1[i]), n));
          }
          h.store(data2, internal::pldexp(h.load(data1), h.load(data1 + PacketSize)));
          for (int i = 0; i < PacketSize; ++i) {
            VERIFY((numext::isnan)(ref[i]) ? (numext::isnan)(data2[i]) : test::biteq(data2[i], ref[i]));
          }
        }
      }
    }
#if !EIGEN_ARCH_ARM
    // Every integer exponent to past both ends of the range, on bases in every sixteenth binade from the smallest
    // subnormal up, bit for bit against std::ldexp. Scaling in steps must not round twice: with the last mantissa
    // bit dropped by a subnormal intermediate, denorm_min * (1 + eps) / 2 became zero and denorm_min * (1.5 - eps)
    // became 2 * denorm_min.
    {
      const int max_exp = NumTraits<Scalar>::max_exponent(), min_exp = NumTraits<Scalar>::min_exponent(),
                digits = NumTraits<Scalar>::digits();
      const Scalar eps = NumTraits<Scalar>::epsilon();
      const Scalar mantissas[] = {Scalar(1), Scalar(1) + eps, Scalar(1.5) - eps, Scalar(2) - eps};
      std::vector<Scalar> bases = {Scalar(0), std::numeric_limits<Scalar>::denorm_min(),
                                   (std::numeric_limits<Scalar>::max)()};
      for (int be = min_exp - digits; be < max_exp; be += 16) {
        for (Scalar m : mantissas) bases.push_back(Scalar(std::ldexp(m, be)));
      }
      test::packet_helper<PacketTraits::HasExp, Packet> h;
      const int range = max_exp - min_exp + digits + 20;
      for (int e = -range; e <= range; ++e) {
        for (size_t k = 0; k < bases.size(); k += PacketSize) {
          for (int i = 0; i < PacketSize; ++i) {
            const Scalar base = bases[(k + i) % bases.size()];
            data1[i] = (i % 2) ? -base : base;
            data1[i + PacketSize] = Scalar(e);  // rounded for bfloat16 beyond 256, so read it back
            ref[i] = Scalar(std::ldexp(data1[i], static_cast<int>(data1[i + PacketSize])));
          }
          h.store(data2, internal::pldexp(h.load(data1), h.load(data1 + PacketSize)));
          for (int i = 0; i < PacketSize; ++i) {
            VERIFY_IS_EQUAL(data2[i], ref[i]);  // prints the values; biteq also tells -0 from +0
            VERIFY(test::biteq(data2[i], ref[i]));
          }
        }
      }
    }
#endif
  }

  for (int i = 0; i < size; ++i) {
    data1[i] = Scalar(internal::random<double>(-1, 1) * std::pow(10., internal::random<double>(-6, 6)));
    data2[i] = Scalar(internal::random<double>(-1, 1) * std::pow(10., internal::random<double>(-6, 6)));
  }
  data1[0] = Scalar(1e-20);
  CHECK_CWISE1_IF(PacketTraits::HasTanh, std::tanh, internal::ptanh);
  if (PacketTraits::HasTanh && PacketSize >= 2) {
    // Keep constant inputs foldable: contraction during constant folding may differ from runtime evaluation.
    test::packet_helper<PacketTraits::HasTanh, Packet> h;
    for (const Scalar x : {NumTraits<Scalar>::infinity(), Scalar(20)}) {
      data1[0] = x;
      data1[1] = -x;
      h.store(data2, internal::ptanh(h.load(data1)));
      VERIFY_IS_EQUAL(data2[0], Scalar(1));
      VERIFY_IS_EQUAL(data2[1], Scalar(-1));
    }
    // Volatile inputs exercise runtime evaluation, with saturated and ordinary values sharing a packet.
    const volatile double values[] = {
        NumTraits<double>::infinity(), -NumTraits<double>::infinity(), 20.0, -20.0, 0.0, -0.0, 0.5,
        NumTraits<double>::quiet_NaN()};
    constexpr int NumValues = int(sizeof(values) / sizeof(values[0]));
    for (int offset = 0; offset < NumValues; ++offset) {
      for (int i = 0; i < PacketSize; ++i) data1[i] = Scalar(values[(offset + i) % NumValues]);
      h.store(data2, internal::ptanh(h.load(data1)));
      for (int i = 0; i < PacketSize; ++i) {
        if ((numext::isnan)(data1[i])) {
          VERIFY((numext::isnan)(data2[i]));
        } else if (data1[i] == Scalar(0)) {
          VERIFY(test::biteq(data2[i], data1[i]));
        } else if (numext::abs(data1[i]) >= Scalar(20)) {
          VERIFY_IS_EQUAL(data2[i], data1[i] > Scalar(0) ? Scalar(1) : Scalar(-1));
        } else {
          VERIFY_IS_APPROX(data2[i], Scalar(std::tanh(double(data1[i]))));
        }
      }
    }
  }
  if (PacketTraits::HasExp && PacketSize >= 2) {
    const Scalar small = NumTraits<Scalar>::epsilon();
    data1[0] = NumTraits<Scalar>::quiet_NaN();
    data1[1] = small;
    test::packet_helper<PacketTraits::HasExp, Packet> h;
    h.store(data2, internal::pexp(h.load(data1)));
    VERIFY((numext::isnan)(data2[0]));
    VERIFY_IS_APPROX(std::exp(small), data2[1]);

    data1[0] = -small;
    data1[1] = Scalar(0);
    h.store(data2, internal::pexp(h.load(data1)));
    VERIFY_IS_APPROX(std::exp(-small), data2[0]);
    VERIFY_IS_EQUAL(std::exp(Scalar(0)), data2[1]);

    data1[0] = (std::numeric_limits<Scalar>::min)();
    data1[1] = -(std::numeric_limits<Scalar>::min)();
    h.store(data2, internal::pexp(h.load(data1)));
    VERIFY_IS_APPROX(std::exp((std::numeric_limits<Scalar>::min)()), data2[0]);
    VERIFY_IS_APPROX(std::exp(-(std::numeric_limits<Scalar>::min)()), data2[1]);

    data1[0] = std::numeric_limits<Scalar>::denorm_min();
    data1[1] = -std::numeric_limits<Scalar>::denorm_min();
    h.store(data2, internal::pexp(h.load(data1)));
    VERIFY_IS_APPROX(std::exp(std::numeric_limits<Scalar>::denorm_min()), data2[0]);
    VERIFY_IS_APPROX(std::exp(-std::numeric_limits<Scalar>::denorm_min()), data2[1]);

    // pexp must produce subnormal outputs for inputs in
    // [log(denorm_min), log(min)).
#if !EIGEN_ARCH_ARM  // 32-bit ARM flushes subnormals.
    if (std::numeric_limits<Scalar>::has_denorm == std::denorm_present) {
      const Scalar log_min = numext::log((std::numeric_limits<Scalar>::min)());
      const Scalar log_denorm_min = numext::log(std::numeric_limits<Scalar>::denorm_min());
      data1[0] = log_min - Scalar(0.5);                     // just inside subnormal cliff
      data1[1] = Scalar(0.5) * (log_min + log_denorm_min);  // mid-subnormal
      h.store(data2, internal::pexp(h.load(data1)));
      VERIFY_IS_APPROX(numext::exp(data1[0]), data2[0]);
      VERIFY_IS_APPROX(numext::exp(data1[1]), data2[1]);
    }
#endif
  }

  if (PacketTraits::HasExp) {
    internal::scalar_logistic_op<Scalar> logistic;
    for (int i = 0; i < size; ++i) {
      data1[i] = Scalar(internal::random<double>(-20, 20));
    }

    test::packet_helper<PacketTraits::HasExp, Packet> h;
    h.store(data2, logistic.packetOp(h.load(data1)));
    for (int i = 0; i < PacketSize; ++i) {
      VERIFY_IS_APPROX(data2[i], logistic(data1[i]));
    }
  }

  data1[0] = NumTraits<Scalar>::infinity();
  data1[1] = Scalar(-1);
  CHECK_CWISE1_IF(PacketTraits::HasLog1p, std::log1p, internal::plog1p);
  data1[0] = NumTraits<Scalar>::infinity();
  data1[1] = -NumTraits<Scalar>::infinity();
  CHECK_CWISE1_IF(PacketTraits::HasExpm1, std::expm1, internal::pexpm1);

  if (PacketSize >= 2) {
    data1[0] = NumTraits<Scalar>::quiet_NaN();
    data1[1] = NumTraits<Scalar>::epsilon();
    if (PacketTraits::HasLog) {
      test::packet_helper<PacketTraits::HasLog, Packet> h;
      h.store(data2, internal::plog(h.load(data1)));
      VERIFY((numext::isnan)(data2[0]));
      // TODO(cantonios): Re-enable for bfloat16.
      if (!std::is_same<Scalar, bfloat16>::value) {
        VERIFY_IS_APPROX(std::log(data1[1]), data2[1]);
      }

      data1[0] = -NumTraits<Scalar>::epsilon();
      data1[1] = Scalar(0);
      h.store(data2, internal::plog(h.load(data1)));
      VERIFY((numext::isnan)(data2[0]));
      VERIFY_IS_EQUAL(std::log(Scalar(0)), data2[1]);

      data1[0] = (std::numeric_limits<Scalar>::min)();
      data1[1] = -(std::numeric_limits<Scalar>::min)();
      h.store(data2, internal::plog(h.load(data1)));
      // TODO(cantonios): Re-enable for bfloat16.
      if (!std::is_same<Scalar, bfloat16>::value) {
        VERIFY_IS_APPROX(std::log((std::numeric_limits<Scalar>::min)()), data2[0]);
      }
      VERIFY((numext::isnan)(data2[1]));

#if !EIGEN_ARCH_ARM  // 32-bit ARM flushes subnormals.
      // Whether to rescale a subnormal input is decided per lane, even beside a positive normal lane.
      // bfloat16 is evaluated in float and misses the tolerance by rounding alone, as in the TODOs above.
      if (std::numeric_limits<Scalar>::has_denorm == std::denorm_present && !std::is_same<Scalar, bfloat16>::value) {
        data1[0] = std::numeric_limits<Scalar>::denorm_min();
        data1[1] = Scalar(2);
        h.store(data2, internal::plog(h.load(data1)));
        VERIFY_IS_APPROX(std::log(data1[0]), data2[0]);
        VERIFY_IS_APPROX(std::log(data1[1]), data2[1]);
      }
#endif
    }
    if (PacketTraits::HasLog10) {
      test::packet_helper<PacketTraits::HasLog10, Packet> h;
      data1[0] = Scalar(0);
      data1[1] = NumTraits<Scalar>::infinity();
      h.store(data2, internal::plog10(h.load(data1)));
      VERIFY_IS_EQUAL(std::log10(Scalar(0)), data2[0]);
      VERIFY_IS_EQUAL(std::log10(NumTraits<Scalar>::infinity()), data2[1]);
    }
    if (PacketTraits::HasLog1p) {
      test::packet_helper<PacketTraits::HasLog1p, Packet> h;
      data1[0] = Scalar(-2);
      data1[1] = -NumTraits<Scalar>::infinity();
      h.store(data2, internal::plog1p(h.load(data1)));
      VERIFY((numext::isnan)(data2[0]));
      VERIFY((numext::isnan)(data2[1]));
    }

    // TODO(rmlarsen): Re-enable for half and bfloat16.
    if (PacketTraits::HasCos && !std::is_same<Scalar, half>::value && !std::is_same<Scalar, bfloat16>::value) {
      test::packet_helper<PacketTraits::HasCos, Packet> h;
      for (Scalar k = Scalar(1); k < Scalar(10000) / NumTraits<Scalar>::epsilon(); k *= Scalar(2)) {
        for (int k1 = 0; k1 <= 1; ++k1) {
          data1[0] = Scalar((2 * double(k) + k1) * double(EIGEN_PI) / 2 * internal::random<double>(0.8, 1.2));
          data1[1] = Scalar((2 * double(k) + 2 + k1) * double(EIGEN_PI) / 2 * internal::random<double>(0.8, 1.2));
          h.store(data2, internal::pcos(h.load(data1)));
          h.store(data2 + PacketSize, internal::psin(h.load(data1)));
          VERIFY(data2[0] <= Scalar(1.) && data2[0] >= Scalar(-1.));
          VERIFY(data2[1] <= Scalar(1.) && data2[1] >= Scalar(-1.));
          VERIFY(data2[PacketSize + 0] <= Scalar(1.) && data2[PacketSize + 0] >= Scalar(-1.));
          VERIFY(data2[PacketSize + 1] <= Scalar(1.) && data2[PacketSize + 1] >= Scalar(-1.));

          VERIFY_IS_APPROX(data2[0], std::cos(data1[0]));
          VERIFY_IS_APPROX(data2[1], std::cos(data1[1]));
          VERIFY_IS_APPROX(data2[PacketSize + 0], std::sin(data1[0]));
          VERIFY_IS_APPROX(data2[PacketSize + 1], std::sin(data1[1]));

          VERIFY_IS_APPROX(numext::abs2(data2[0]) + numext::abs2(data2[PacketSize + 0]), Scalar(1));
          VERIFY_IS_APPROX(numext::abs2(data2[1]) + numext::abs2(data2[PacketSize + 1]), Scalar(1));
        }
      }

      data1[0] = -Scalar(0.);
      h.store(data2, internal::psin(h.load(data1)));
      VERIFY(test::biteq(data2[0], data1[0]));
      h.store(data2, internal::pcos(h.load(data1)));
      VERIFY_IS_EQUAL(data2[0], Scalar(1));

      // Doubles near multiples k pi/2, for |k| up to 6e13 and |x - k pi/2| down to 6e-19: the reduction needs pi/2 to
      // far beyond double precision, with or without FMA. The MPFR reference table is shared with
      // trig_reduction_fastmath.
      EIGEN_IF_CONSTEXPR (std::is_same<Scalar, double>::value) {
        for (int i = 0; i < test::kNumTrigReductionCases; ++i) {
          for (const double sign : {1.0, -1.0}) {
            for (int k = 0; k < PacketSize; ++k) {
              data1[k] = Scalar(sign * test::kTrigReductionCases[i][0]);
              ref[k] = Scalar(sign * test::kTrigReductionCases[i][1]);
              ref[PacketSize + k] = Scalar(test::kTrigReductionCases[i][2]);
            }
            h.store(data2, internal::psin(h.load(data1)));
            h.store(data2 + PacketSize, internal::pcos(h.load(data1)));
            VERIFY(test::areWithinUlps(ref, data2, PacketSize, 4));
            VERIFY(test::areWithinUlps(ref + PacketSize, data2 + PacketSize, PacketSize, 4));
          }
        }
      }
    }
  }
  if (PacketTraits::HasReciprocal && PacketSize >= 2) {
    test::packet_helper<PacketTraits::HasReciprocal, Packet> h;
    const Scalar inf = NumTraits<Scalar>::infinity();
    const Scalar zero = Scalar(0);
    data1[0] = zero;
    data1[1] = -zero;
    h.store(data2, internal::preciprocal(h.load(data1)));
    VERIFY_IS_EQUAL(data2[0], inf);
    VERIFY_IS_EQUAL(data2[1], -inf);

    data1[0] = inf;
    data1[1] = -inf;
    h.store(data2, internal::preciprocal(h.load(data1)));
    VERIFY_IS_EQUAL(data2[0], zero);
    VERIFY_IS_EQUAL(data2[1], -zero);
  }
  // inverse() takes preciprocal wherever division vectorizes, including NEON's estimate-based one. Approximations that
  // flush denormals must not lose a finite or nonzero reciprocal, nor the sign of an infinite one.
#if !EIGEN_ARCH_ARM  // 32-bit ARM flushes subnormals.
  if (PacketTraits::HasDiv && PacketSize >= 2) {
    test::packet_helper<PacketTraits::HasDiv, Packet> h;
    const Scalar inf = NumTraits<Scalar>::infinity();
    const Scalar tiny = (std::numeric_limits<Scalar>::min)() / Scalar(2);
    const Scalar huge = Scalar(1) / tiny;
    data1[0] = tiny;
    data1[1] = -huge;
    h.store(data2, internal::preciprocal(h.load(data1)));
    VERIFY_IS_EQUAL(data2[0], huge);
    VERIFY_IS_EQUAL(data2[1], -tiny);
    data1[0] = (std::numeric_limits<Scalar>::denorm_min)();
    data1[1] = -(std::numeric_limits<Scalar>::denorm_min)();
    h.store(data2, internal::preciprocal(h.load(data1)));
    VERIFY_IS_EQUAL(data2[0], inf);
    VERIFY_IS_EQUAL(data2[1], -inf);
#if EIGEN_ARCH_i386_OR_x86_64
    // The x86 rcp estimates flush the reciprocal of |a| >= 2^126 to 0, which DAZ also makes the redo test's
    // comparisons read; 1 / min is 2^126 for float. Compare bits: DAZ reads subnormal operands of == as 0.
    const Scalar smallest = (std::numeric_limits<Scalar>::min)();
    const Scalar minus_tiny = -tiny;
    data1[0] = Scalar(1) / smallest;
    data1[1] = -huge;
    {
      ScopedFlushToZero daz(FlushToZeroMode::Inputs);
      if (daz.mode() == FlushToZeroMode::Inputs) {
        preciprocal_out_of_line<Scalar, Packet>(data1, data2);
        VERIFY(test::biteq(data2[0], smallest));
        VERIFY(test::biteq(data2[1], minus_tiny));
      }
    }
    {
      ScopedFlushToZero both(FlushToZeroMode::Both);
      if (both.mode() == FlushToZeroMode::Both) {
        preciprocal_out_of_line<Scalar, Packet>(data1, data2);
        VERIFY(test::biteq(data2[0], smallest));
      }
    }
#endif
  }
#endif
}

template <typename Scalar>
Scalar propagate_nan_max(const Scalar& a, const Scalar& b) {
  if ((numext::isnan)(a)) return a;
  if ((numext::isnan)(b)) return b;
  return (numext::maxi)(a, b);
}

template <typename Scalar>
Scalar propagate_nan_min(const Scalar& a, const Scalar& b) {
  if ((numext::isnan)(a)) return a;
  if ((numext::isnan)(b)) return b;
  return (numext::mini)(a, b);
}

template <typename Scalar>
Scalar propagate_number_max(const Scalar& a, const Scalar& b) {
  if ((numext::isnan)(a)) return b;
  if ((numext::isnan)(b)) return a;
  return (numext::maxi)(a, b);
}

template <typename Scalar>
Scalar propagate_number_min(const Scalar& a, const Scalar& b) {
  if ((numext::isnan)(a)) return b;
  if ((numext::isnan)(b)) return a;
  return (numext::mini)(a, b);
}

// pmin/pmax<PropagateNaN> may differ from plain pmin/pmax only where a NaN is involved: on two
// ordered operands both must select the same one, down to the sign of a zero result. Signed
// zeros are the only operands that compare equal while differing in their bits, and isApprox
// cannot tell them apart, so compare the bits. Which operand a tie selects stays unspecified:
// it varies with the backend and with the packet width wherever the hardware min/max resolves
// a tie by sign rather than by position (issue #3116).
template <typename Scalar, typename Packet, typename EnableIf = void>
struct packetmath_minmax_propagation_test {
  static void run() {}
};

template <typename Scalar, typename Packet>
struct packetmath_minmax_propagation_test<Scalar, Packet, std::enable_if_t<!NumTraits<Scalar>::IsInteger>> {
  using PacketTraits = internal::packet_traits<Scalar>;

  // NaN payloads are not pinned down across backends, so a NaN result only has to stay a NaN. AArch32 Advanced SIMD
  // always flushes subnormals to zero, so vminnm/vmaxnm return a subnormal number as a zero of the same sign; only
  // packet results with float lanes (bfloat16 goes through Packet4f) may do so.
  static void verify_semantics(const Scalar& a, const Scalar& b, const Scalar& plain, const Scalar& fast,
                               const Scalar& nan, const Scalar& numbers, bool may_flush = false) {
    const bool a_is_nan = (numext::isnan)(a), b_is_nan = (numext::isnan)(b);
    if (a_is_nan || b_is_nan) {
      VERIFY((numext::isnan)(nan));
      if (a_is_nan && b_is_nan) {
        VERIFY((numext::isnan)(numbers));
      } else {
        const Scalar& number = a_is_nan ? b : a;
        const bool flushed = may_flush && number != Scalar(0) &&
                             numext::abs(number) < (std::numeric_limits<Scalar>::min)() &&
                             test::biteq(numbers, number < Scalar(0) ? Scalar(-0.0) : Scalar(0));
        VERIFY(flushed || test::biteq(numbers, number));
      }
    } else {
      VERIFY(test::biteq(nan, plain));
      VERIFY(test::biteq(fast, plain));
    }
  }

  static void run() {
    constexpr int PacketSize = internal::unpacket_traits<Packet>::size;
    const std::vector<Scalar> values = test::special_values<Scalar>();
    const int kNumValues = int(values.size());

    EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar lhs[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar rhs[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar plain[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar fast[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar nan[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar numbers[PacketSize];

    // Without HasMin/HasMax the helper degrades to the scalar op and writes only one element.
    constexpr int kMinLanes = PacketTraits::HasMin ? PacketSize : 1;
    constexpr int kMaxLanes = PacketTraits::HasMax ? PacketSize : 1;
    constexpr bool kMayFlush = EIGEN_ARCH_ARM && !internal::is_scalar<Packet>::value &&
                               (std::is_same<Scalar, float>::value || std::is_same<Scalar, Eigen::bfloat16>::value);

    test::packet_helper<PacketTraits::HasMin, Packet> hmin;
    test::packet_helper<PacketTraits::HasMax, Packet> hmax;
    for (int i = 0; i < kNumValues; ++i) {
      const Scalar& a = values[i];
      for (int j = 0; j < kNumValues; ++j) {
        const Scalar& b = values[j];
        verify_semantics(a, b, internal::pmin(a, b), internal::pmin<PropagateFast>(a, b),
                         internal::pmin<PropagateNaN>(a, b), internal::pmin<PropagateNumbers>(a, b));
        verify_semantics(a, b, internal::pmax(a, b), internal::pmax<PropagateFast>(a, b),
                         internal::pmax<PropagateNaN>(a, b), internal::pmax<PropagateNumbers>(a, b));

        for (int k = 0; k < PacketSize; ++k) {
          lhs[k] = a;
          rhs[k] = b;
        }
        hmin.store(plain, internal::pmin(hmin.load(lhs), hmin.load(rhs)));
        hmin.store(fast, internal::pmin<PropagateFast>(hmin.load(lhs), hmin.load(rhs)));
        hmin.store(nan, internal::pmin<PropagateNaN>(hmin.load(lhs), hmin.load(rhs)));
        hmin.store(numbers, internal::pmin<PropagateNumbers>(hmin.load(lhs), hmin.load(rhs)));
        for (int k = 0; k < kMinLanes; ++k) verify_semantics(a, b, plain[k], fast[k], nan[k], numbers[k], kMayFlush);

        hmax.store(plain, internal::pmax(hmax.load(lhs), hmax.load(rhs)));
        hmax.store(fast, internal::pmax<PropagateFast>(hmax.load(lhs), hmax.load(rhs)));
        hmax.store(nan, internal::pmax<PropagateNaN>(hmax.load(lhs), hmax.load(rhs)));
        hmax.store(numbers, internal::pmax<PropagateNumbers>(hmax.load(lhs), hmax.load(rhs)));
        for (int k = 0; k < kMaxLanes; ++k) verify_semantics(a, b, plain[k], fast[k], nan[k], numbers[k], kMayFlush);
      }
    }
  }
};

template <bool Cond, typename Scalar, typename Packet, bool SkipDenorms = EIGEN_ARCH_ARM, typename FunctorT>
std::enable_if_t<!Cond, void> run_ieee_cases(const FunctorT&) {}

template <bool Cond, typename Scalar, typename Packet, bool SkipDenorms = EIGEN_ARCH_ARM, typename FunctorT>
std::enable_if_t<Cond, void> run_ieee_cases(const FunctorT& fun) {
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  const Scalar norm_min = (std::numeric_limits<Scalar>::min)();
  const Scalar norm_max = (std::numeric_limits<Scalar>::max)();
  const Scalar inf = (std::numeric_limits<Scalar>::infinity)();
  const Scalar nan = (std::numeric_limits<Scalar>::quiet_NaN)();
  std::vector<Scalar> values{Scalar(0), Scalar(1), norm_max, inf, nan};
  // On ARM, NEON flush-to-zero mode can flush intermediate subnormal results to zero,
  // causing functions like sin(norm_min) to return 0 instead of norm_min. Skip norm_min
  // in that case, along with truly subnormal values.
  if (!SkipDenorms) {
    values.push_back(norm_min);
    if (std::numeric_limits<Scalar>::has_denorm == std::denorm_present) {
      values.push_back(std::numeric_limits<Scalar>::denorm_min());
      values.push_back(norm_min / Scalar(2));
    }
  }

  constexpr int size = PacketSize * 2;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[size];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[size];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[size];
  for (int i = 0; i < size; ++i) {
    data1[i] = data2[i] = ref[i] = Scalar(0);
  }

  for (Scalar abs_value : values) {
    data1[0] = abs_value;
    data1[1] = -data1[0];
    g_test_stack.push_back("IEEE cases: " + fun.name);
    CHECK_CWISE1_IF(Cond, fun.expected, fun.actual);
    g_test_stack.pop_back();
  }
}

// Create a tester struct with the actual and the reference function
// as templated member functions.
#define CREATE_TESTER(NAME, ACTUAL, EXPECTED) \
  struct NAME {                               \
    template <typename T>                     \
    T actual(const T& val) const {            \
      return ACTUAL(val);                     \
    }                                         \
    template <typename T>                     \
    T expected(const T& val) const {          \
      return EXPECTED(val);                   \
    }                                         \
    const std::string name = #NAME;           \
  }

CREATE_TESTER(sqrt_fun, internal::psqrt, numext::sqrt);
CREATE_TESTER(rsqrt_fun, internal::prsqrt, numext::rsqrt);
CREATE_TESTER(cbrt_fun, internal::pcbrt, numext::cbrt);
CREATE_TESTER(exp_fun, internal::pexp, numext::exp);
CREATE_TESTER(exp2_fun, internal::pexp2, numext::exp2);
CREATE_TESTER(log_fun, internal::plog, numext::log);
CREATE_TESTER(log2_fun, internal::plog2, numext::log2);
CREATE_TESTER(expm1_fun, internal::pexpm1, numext::expm1);
CREATE_TESTER(log1p_fun, internal::plog1p, numext::log1p);
CREATE_TESTER(sin_fun, internal::psin, numext::sin);
CREATE_TESTER(cos_fun, internal::pcos, numext::cos);
CREATE_TESTER(tan_fun, internal::ptan, numext::tan);
CREATE_TESTER(asin_fun, internal::pasin, numext::asin);
CREATE_TESTER(acos_fun, internal::pacos, numext::acos);
CREATE_TESTER(atan_fun, internal::patan, numext::atan);
CREATE_TESTER(tanh_fun, internal::ptanh, numext::tanh);
CREATE_TESTER(atanh_fun, internal::patanh, numext::atanh);
CREATE_TESTER(sinh_fun, internal::psinh, numext::sinh);
CREATE_TESTER(cosh_fun, internal::pcosh, numext::cosh);
CREATE_TESTER(asinh_fun, internal::pasinh, numext::asinh);
CREATE_TESTER(acosh_fun, internal::pacosh, numext::acosh);

template <typename Scalar, typename Packet>
std::enable_if_t<NumTraits<Scalar>::IsComplex, void> packetmath_ieee_special_values() {}

template <typename Scalar, typename Packet>
std::enable_if_t<!NumTraits<Scalar>::IsComplex, void> packetmath_ieee_special_values() {
  using PacketTraits = internal::packet_traits<Scalar>;
  run_ieee_cases<PacketTraits::HasSqrt, Scalar, Packet>(sqrt_fun());
  // The x86 float rsqrt recomputes the subnormal inputs its estimate flushes; other estimates may still flush them.
  run_ieee_cases<PacketTraits::HasRsqrt, Scalar, Packet,
                 !(EIGEN_ARCH_i386_OR_x86_64 && std::is_same<Scalar, float>::value)>(rsqrt_fun());
  run_ieee_cases<PacketTraits::HasCbrt, Scalar, Packet>(cbrt_fun());
  run_ieee_cases<PacketTraits::HasExp, Scalar, Packet>(exp_fun());
  run_ieee_cases<PacketTraits::HasExp, Scalar, Packet>(exp2_fun());
  run_ieee_cases<PacketTraits::HasLog, Scalar, Packet>(log_fun());
  run_ieee_cases<PacketTraits::HasLog, Scalar, Packet>(log2_fun());
  run_ieee_cases<PacketTraits::HasExpm1, Scalar, Packet>(expm1_fun());
  run_ieee_cases<PacketTraits::HasLog1p, Scalar, Packet>(log1p_fun());
  run_ieee_cases<PacketTraits::HasSin, Scalar, Packet>(sin_fun());
  run_ieee_cases<PacketTraits::HasCos, Scalar, Packet>(cos_fun());
  run_ieee_cases<PacketTraits::HasTan, Scalar, Packet>(tan_fun());
  run_ieee_cases<PacketTraits::HasASin, Scalar, Packet>(asin_fun());
  run_ieee_cases<PacketTraits::HasACos, Scalar, Packet>(acos_fun());
  run_ieee_cases<PacketTraits::HasATan, Scalar, Packet>(atan_fun());
  run_ieee_cases<PacketTraits::HasTanh, Scalar, Packet>(tanh_fun());
  run_ieee_cases<PacketTraits::HasATanh, Scalar, Packet>(atanh_fun());
  run_ieee_cases<PacketTraits::HasSinh, Scalar, Packet>(sinh_fun());
  run_ieee_cases<PacketTraits::HasCosh, Scalar, Packet>(cosh_fun());
  run_ieee_cases<PacketTraits::HasASinh, Scalar, Packet>(asinh_fun());
  run_ieee_cases<PacketTraits::HasACosh, Scalar, Packet>(acosh_fun());
}

// log, log2, log1p and the x86 float rsqrt handle special inputs only in packets that contain one, so place each
// special input alone among ordinary lanes, in every lane.
template <typename Scalar, typename Packet>
std::enable_if_t<NumTraits<Scalar>::IsComplex || NumTraits<Scalar>::IsInteger, void> packetmath_special_value_lanes() {}

template <typename Scalar, typename Packet>
std::enable_if_t<!NumTraits<Scalar>::IsComplex && !NumTraits<Scalar>::IsInteger, void>
packetmath_special_value_lanes() {
  using PacketTraits = internal::packet_traits<Scalar>;
  // As in packetmath_ieee_special_values: other rsqrt estimates may still flush subnormal inputs.
  constexpr bool kCheckRsqrt =
      PacketTraits::HasRsqrt && EIGEN_ARCH_i386_OR_x86_64 && std::is_same<Scalar, float>::value;
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  const Scalar norm_min = (std::numeric_limits<Scalar>::min)();
  const Scalar inf = NumTraits<Scalar>::infinity();
  const Scalar nan = NumTraits<Scalar>::quiet_NaN();
  std::vector<Scalar> specials{Scalar(0), -Scalar(0), Scalar(-1), Scalar(-2), -norm_min, inf, -inf, nan};
#if !EIGEN_ARCH_ARM  // 32-bit ARM flushes subnormals.
  if (std::numeric_limits<Scalar>::has_denorm == std::denorm_present) {
    specials.push_back(std::numeric_limits<Scalar>::denorm_min());
    specials.push_back(norm_min / Scalar(2));
  }
#endif
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[PacketSize];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[PacketSize];
  for (Scalar special : specials) {
    for (int k = 0; k < PacketSize; ++k) {
      for (int i = 0; i < PacketSize; ++i) data1[i] = Scalar(2);
      data1[k] = special;
      CHECK_CWISE1_IF(PacketTraits::HasLog, std::log, internal::plog);
      CHECK_CWISE1_IF(PacketTraits::HasLog, log2, internal::plog2);
      CHECK_CWISE1_IF(PacketTraits::HasLog1p, std::log1p, internal::plog1p);
      CHECK_CWISE1_IF(kCheckRsqrt, numext::rsqrt, internal::prsqrt);
    }
  }
}

// A float packet op that reads a subnormal input as zero (32-bit ARM NEON always; AArch64 under FPCR.FZ) may give a
// subnormal lane of psqrt the input or a zero, and one of prsqrt a signed infinity, but neither may give a NaN, nor
// disturb the other lanes. clang compiled the zero test of psqrt on the bits of the input, which is false for a
// subnormal, while vrsqrte and vmul flush it: the lane became 0 * inf = NaN. prsqrt on AArch64 OR-ed the bits of a
// flushed subnormal into the infinity, which also gave a NaN. The inputs are built from their bits, since scalar
// arithmetic would flush them too.
template <typename Scalar, typename Packet>
std::enable_if_t<!std::is_same<Scalar, float>::value, void> packetmath_flushed_subnormal_lanes() {}

#if EIGEN_ARCH_ARM_OR_ARM64
template <typename Packet>
void packetmath_flushed_subnormal_lanes_check() {
  using Scalar = float;
  using PacketTraits = internal::packet_traits<Scalar>;
  constexpr bool kCheck = !internal::is_scalar<Packet>::value && PacketTraits::HasSqrt && PacketTraits::HasRsqrt;
  EIGEN_IF_CONSTEXPR (kCheck) {
    constexpr int PacketSize = internal::unpacket_traits<Packet>::size;
    const Scalar inf = NumTraits<Scalar>::infinity();
    const numext::uint32_t subnormal_bits[] = {0x00000001u, 0x00000400u, 0x00400000u, 0x007fffffu};
    const Scalar neighbors[] = {Scalar(4), Scalar(0), inf};
    EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar in[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar root[PacketSize];
    EIGEN_ALIGN_TO_BOUNDARY(internal::unpacket_traits<Packet>::alignment) Scalar rroot[PacketSize];
    test::packet_helper<PacketTraits::HasSqrt, Packet> h;
    for (const bool negative : {false, true}) {
      for (const numext::uint32_t magnitude : subnormal_bits) {
        const Scalar subnormal = numext::bit_cast<Scalar>(magnitude | (negative ? 0x80000000u : 0u));
        for (int k = 0; k < PacketSize; ++k) {
          for (int i = 0; i < PacketSize; ++i) in[i] = i == k ? subnormal : neighbors[(i + k) % 3];
          h.store(root, internal::psqrt(h.load(in)));
          h.store(rroot, internal::prsqrt(h.load(in)));
          for (int i = 0; i < PacketSize; ++i) {
            if (i == k) {
              VERIFY(test::biteq(root[i], in[i]) || root[i] == Scalar(0) ||
                     (!negative && numext::abs(root[i] - numext::sqrt(in[i])) <= Scalar(1e-3) * numext::sqrt(in[i])));
              VERIFY(!(numext::isnan)(rroot[i]) && (rroot[i] > 0) == !negative);
            } else if (in[i] == Scalar(4)) {
              VERIFY_IS_APPROX(root[i], Scalar(2));
              VERIFY_IS_APPROX(rroot[i], Scalar(0.5));
            } else if (in[i] == Scalar(0)) {
              VERIFY(test::biteq(root[i], Scalar(0)));
              VERIFY(test::biteq(rroot[i], inf));
            } else {
              VERIFY(test::biteq(root[i], inf));
              VERIFY(test::biteq(rroot[i], Scalar(0)));
            }
          }
        }
      }
    }
  }
}
#endif

template <typename Scalar, typename Packet>
std::enable_if_t<std::is_same<Scalar, float>::value, void> packetmath_flushed_subnormal_lanes() {
#if EIGEN_ARCH_ARM
  packetmath_flushed_subnormal_lanes_check<Packet>();  // 32-bit ARM flushes whatever FPSCR says.
#elif EIGEN_ARCH_ARM64
  ScopedFlushToZero flush;
  if (!flush.isSupported()) return;
  VERIFY(ScopedFlushToZero::hardwareFlushesSubnormalInputs());
  packetmath_flushed_subnormal_lanes_check<Packet>();
#endif
}

template <typename Scalar, typename Packet>
void packetmath_redux_infinities() {
  const Scalar infinity = NumTraits<Scalar>::infinity();
  const Packet positive_infinity = internal::pset1<Packet>(infinity);
  VERIFY_IS_EQUAL(internal::predux_min(positive_infinity), infinity);
  VERIFY_IS_EQUAL(internal::predux_max(positive_infinity), infinity);

  const Packet negative_infinity = internal::pset1<Packet>(-infinity);
  VERIFY_IS_EQUAL(internal::predux_min(negative_infinity), -infinity);
  VERIFY_IS_EQUAL(internal::predux_max(negative_infinity), -infinity);
}

#if defined(EIGEN_VECTORIZE_SSE2)
void packetmath_packet16b_reductions() {
  const internal::Packet16b packet(_mm_setr_epi8(0, 1, -1, 2, 0, -128, 127, 0, 0, 0, 3, -2, 0, 42, 0, -1));
  VERIFY_IS_EQUAL(internal::predux_count(packet), 9);
  VERIFY(!internal::predux_all(packet));

  const internal::Packet16b all_nonzero(_mm_set1_epi8(-1));
  VERIFY(internal::predux_all(all_nonzero));

  EIGEN_ALIGN16 bool values[16];
  for (int i = 0; i < 16; ++i) values[i] = i % 3 != 0;
  const internal::Packet16b canonical_packet = internal::pload<internal::Packet16b>(values);
  VERIFY_IS_EQUAL(internal::predux_count_impl<internal::Packet16b>::run(canonical_packet), 10);
}

void packetmath_packet16b_select() {
  EIGEN_ALIGN16 bool condition[16];
  EIGEN_ALIGN16 bool then_values[16];
  EIGEN_ALIGN16 bool else_values[16];
  EIGEN_ALIGN16 bool actual[16];

  for (int i = 0; i < 16; ++i) {
    condition[i] = (i % 3) == 0;
    then_values[i] = (i % 2) == 0;
    else_values[i] = (i % 5) == 0;
  }

  const internal::Packet16b condition_packet = internal::pload<internal::Packet16b>(condition);
  const internal::Packet16b mask = internal::pcmp_eq(condition_packet, internal::pzero(condition_packet));
  const internal::Packet16b selected = internal::pselect(mask, internal::pload<internal::Packet16b>(else_values),
                                                         internal::pload<internal::Packet16b>(then_values));
  internal::pstore(actual, selected);

  for (int i = 0; i < 16; ++i) {
    VERIFY_IS_EQUAL(actual[i], condition[i] ? then_values[i] : else_values[i]);
  }
}
#endif

template <typename Scalar, typename Packet>
void packetmath_abs_bits() {
  using Bits = typename numext::get_integer_by_size<sizeof(Scalar)>::unsigned_type;
  constexpr int PacketSize = unpacket_traits<Packet>::size;
  constexpr Bits Sign = Bits(1) << (8 * sizeof(Scalar) - 1);
  constexpr Bits MinNormal = Bits(1) << (std::numeric_limits<Scalar>::digits - 1);
  constexpr Bits Inf = (Sign - 1) ^ (MinNormal - 1);
  // Move operands between the Scalar arrays and their bit patterns with memcpy only. Reading output[i] through
  // bit_cast lets GCC 14 on ppc64le extract the lane from the pabs result with the signaling xscvspdp conversion,
  // which quiets a signaling NaN before its bits are compared.
  Bits input_bits[PacketSize], output_bits[PacketSize];
  Scalar input[PacketSize], output[PacketSize];
  const auto check = [&] {
    std::memcpy(input, input_bits, sizeof(input));
    internal::pstoreu(output, internal::pabs(internal::ploadu<Packet>(input)));
    std::memcpy(output_bits, output, sizeof(output));
    for (int i = 0; i < PacketSize; ++i) {
      const Bits expected = input_bits[i] & (Sign - 1);
      const Bits actual = output_bits[i];
      if (std::is_same<Scalar, Packet>::value && std::is_floating_point<Scalar>::value && expected > Inf) {
        // Scalar floating-point loads/stores (notably x87) may quiet signaling NaNs. Preserve all other bits.
        VERIFY(actual == expected || actual == Bits(expected | (MinNormal >> 1)));
      } else {
        VERIFY_IS_EQUAL(actual, expected);
      }
    }
  };
  const auto run = [&] {
    EIGEN_IF_CONSTEXPR (sizeof(Scalar) == 2) {
      // Exhaust half/bfloat16 encodings, including signaling NaNs and their payloads.
      for (int first = 0; first < 65536; first += PacketSize) {
        for (int i = 0; i < PacketSize; ++i) input_bits[i] = Bits(first + i);
        check();
      }
    } else {
      const Bits samples[] = {Bits(0),
                              Bits(1),
                              Bits(2),
                              Bits(MinNormal - 1),
                              MinNormal,
                              Bits(MinNormal + 1),
                              numext::bit_cast<Bits>(Scalar(1)),
                              Bits(Inf - 1),
                              Inf,
                              Bits(Inf | 1),
                              Bits(Inf | (MinNormal >> 1)),
                              Bits(Sign - 1)};
      const int count = sizeof(samples) / sizeof(samples[0]);
      for (int offset = 0; offset < count; ++offset) {
        for (Bits sign : {Bits(0), Sign}) {
          for (int i = 0; i < PacketSize; ++i) input_bits[i] = Bits(samples[(offset + i) % count] | sign);
          check();
        }
      }
    }
  };
  run();
  ScopedFlushToZero flush_to_zero;
  run();
}

// psqrt, prsqrt and preciprocal of float and double against correctly rounded references, over every binade. On x86
// and AArch64 the square root is within 1 ulp wherever it is refined from an estimate (the correctly rounded value
// or a neighbour of it) and exact for squares. The reciprocal square root and the reciprocal are held to the bounds
// of their Newton steps: 3 ulps for float, whose x86 estimates have 12 bits, and 2 ulps for double.
template <typename Scalar, typename Packet>
std::enable_if_t<!std::is_floating_point<Scalar>::value, void> packetmath_sqrt_rounding() {}

template <typename Scalar, typename Packet>
std::enable_if_t<std::is_floating_point<Scalar>::value, void> packetmath_sqrt_rounding() {
#if EIGEN_ARCH_i386_OR_x86_64 || EIGEN_ARCH_ARM64
  using PacketTraits = internal::packet_traits<Scalar>;
  using Wide = std::conditional_t<std::is_same<Scalar, float>::value, double, long double>;
  // 1 / sqrt(x) in Wide rounds once more on the way to Scalar; where long double is double the reference itself
  // may be one ulp off.
  const bool wide_reference = std::numeric_limits<Wide>::digits > std::numeric_limits<Scalar>::digits;
  const uint64_t newton_ulps = std::is_same<Scalar, float>::value ? 3 : 2;
  const uint64_t rsqrt_ulps = newton_ulps + (wide_reference ? 0 : 1);
  const uint64_t reciprocal_ulps = newton_ulps;
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  const int size = PacketSize * 4;
  const int digits = std::numeric_limits<Scalar>::digits;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[PacketSize * 4];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[PacketSize * 4];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[PacketSize * 4];
  const Scalar eps = NumTraits<Scalar>::epsilon();
  const Scalar mantissas[] = {Scalar(1), Scalar(1) + eps, Scalar(2) - eps, Scalar(1.5), Scalar(1.25) - eps};
  const int num_fixed = int(sizeof(mantissas) / sizeof(mantissas[0]));
  // Every exponent, the subnormal ones included: the estimate-based square roots switch algorithm below 2^-92
  // (float) and 2^-956 (double).
  const int min_exponent = std::numeric_limits<Scalar>::min_exponent - digits;
  const int max_exponent = std::numeric_limits<Scalar>::max_exponent - 1;
  for (int e = min_exponent; e <= max_exponent; ++e) {
    for (int i = 0; i < size; ++i) {
      const Scalar m = i < num_fixed ? mantissas[i] : Scalar(1) + internal::random<Scalar>(Scalar(0), Scalar(1));
      const Scalar x = numext::ldexp(m, e);
      data1[i] = (numext::is_exactly_zero(x) || !(numext::isfinite)(x)) ? Scalar(1) : x;
    }
    if (PacketTraits::HasSqrt) {
      test::packet_helper<PacketTraits::HasSqrt, Packet> h;
      for (int i = 0; i < size; ++i) ref[i] = Scalar(std::sqrt(data1[i]));
      for (int j = 0; j < size; j += PacketSize) h.store(data2 + j, internal::psqrt(h.load(data1 + j)));
      VERIFY(test::areWithinUlps(ref, data2, size, 1) && "internal::psqrt");
    }
    if (PacketTraits::HasRsqrt) {
      test::packet_helper<PacketTraits::HasRsqrt, Packet> h;
      for (int i = 0; i < size; ++i) ref[i] = Scalar(Wide(1) / std::sqrt(Wide(data1[i])));
      for (int j = 0; j < size; j += PacketSize) h.store(data2 + j, internal::prsqrt(h.load(data1 + j)));
      VERIFY(test::areWithinUlps(ref, data2, size, rsqrt_ulps) && "internal::prsqrt");
    }
    // Reciprocals that neither overflow nor are subnormal.
    if (PacketTraits::HasReciprocal && e > std::numeric_limits<Scalar>::min_exponent &&
        e < std::numeric_limits<Scalar>::max_exponent - 2) {
      test::packet_helper<PacketTraits::HasReciprocal, Packet> h;
      for (int i = 0; i < size; ++i) ref[i] = Scalar(1) / data1[i];
      for (int j = 0; j < size; j += PacketSize) h.store(data2 + j, internal::preciprocal(h.load(data1 + j)));
      VERIFY(test::areWithinUlps(ref, data2, size, reciprocal_ulps) && "internal::preciprocal");
    }
  }
  // Squares, whose roots a correctly formed residual leaves exact: k^2 4^j for k below 2^(digits / 2).
  if (PacketTraits::HasSqrt) {
    test::packet_helper<PacketTraits::HasSqrt, Packet> h;
    for (int j = (std::numeric_limits<Scalar>::min_exponent + digits) / 2;
         j < (std::numeric_limits<Scalar>::max_exponent - digits) / 2; j += 7) {
      for (int i = 0; i < size; ++i) {
        const Scalar k = Scalar(1 + internal::random<int>(0, (1 << (digits / 2 - 1)) - 2));
        ref[i] = numext::ldexp(k, j);
        data1[i] = numext::ldexp(Scalar(k * k), 2 * j);
      }
      for (int i = 0; i < size; i += PacketSize) h.store(data2 + i, internal::psqrt(h.load(data1 + i)));
      VERIFY(test::areEqualBits(ref, data2, size) && "internal::psqrt of a square");
    }
  }
#endif
}

template <typename Scalar, typename Packet>
void packetmath_notcomplex() {
  packetmath_ieee_special_values<Scalar, Packet>();
  packetmath_special_value_lanes<Scalar, Packet>();
  packetmath_sqrt_rounding<Scalar, Packet>();
  packetmath_flushed_subnormal_lanes<Scalar, Packet>();

  using PacketTraits = internal::packet_traits<Scalar>;
  const int PacketSize = internal::unpacket_traits<Packet>::size;

  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[PacketSize * 4];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[PacketSize * 4];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[PacketSize * 4];

  Array<Scalar, Dynamic, 1>::Map(data1, PacketSize * 4).setRandom();

  VERIFY((!PacketTraits::Vectorizable) || PacketTraits::HasMin);
  VERIFY((!PacketTraits::Vectorizable) || PacketTraits::HasMax);

  CHECK_CWISE2_IF(PacketTraits::HasMin, (std::min), internal::pmin);
  CHECK_CWISE2_IF(PacketTraits::HasMax, (std::max), internal::pmax);

  CHECK_CWISE2_IF(PacketTraits::HasMin, propagate_number_min, internal::pmin<PropagateNumbers>);
  CHECK_CWISE2_IF(PacketTraits::HasMax, propagate_number_max, internal::pmax<PropagateNumbers>);
  CHECK_CWISE1(numext::abs, internal::pabs);
  // Vectorized versions may give a different result in the case of signed int overflow,
  // which is undefined behavior (e.g. NEON).
  // Also note that unsigned integers with size < sizeof(int) may be implicitly converted to a signed
  // int, which can also trigger UB.
  if (Eigen::NumTraits<Scalar>::IsInteger) {
    for (int i = 0; i < 2 * PacketSize; ++i) {
      data1[i] = data1[i] / Scalar(2);
    }
  }
  CHECK_CWISE2_IF(PacketTraits::HasAbsDiff, REF_ABS_DIFF, internal::pabsdiff);

  ref[0] = data1[0];
  for (int i = 0; i < PacketSize; ++i) ref[0] = internal::pmin(ref[0], data1[i]);
  VERIFY(internal::isApprox(ref[0], internal::predux_min(internal::pload<Packet>(data1))) && "internal::predux_min");
  ref[0] = data1[0];
  for (int i = 0; i < PacketSize; ++i) ref[0] = internal::pmax(ref[0], data1[i]);
  VERIFY(internal::isApprox(ref[0], internal::predux_max(internal::pload<Packet>(data1))) && "internal::predux_max");

  for (int i = 0; i < PacketSize; ++i) ref[i] = data1[0] + Scalar(i);
  internal::pstore(data2, internal::plset<Packet>(data1[0]));
  VERIFY(test::areApprox(ref, data2, PacketSize) && "internal::plset");
  if (NumTraits<Scalar>::IsInteger && NumTraits<Scalar>::IsSigned) {
    // The carry out of the low 32 bits must reach the high bits of 64-bit lanes.
    for (int i = 0; i < PacketSize; ++i) ref[i] = Scalar(-1) + Scalar(i);
    internal::pstore(data2, internal::plset<Packet>(Scalar(-1)));
    VERIFY(test::areApprox(ref, data2, PacketSize) && "internal::plset(-1)");
  }

  {
    unsigned char* data1_bits = reinterpret_cast<unsigned char*>(data1);
    for (unsigned int i = 0; i < PacketSize * sizeof(Scalar); ++i) data1_bits[i] = 0xff;
    VERIFY(internal::predux_all(internal::pload<Packet>(data1)) && "internal::predux_all(1111)");
    for (int k = 0; k < PacketSize; ++k) {
      for (unsigned int i = 0; i < sizeof(Scalar); ++i) data1_bits[k * sizeof(Scalar) + i] = 0x0;
      VERIFY((!internal::predux_all(internal::pload<Packet>(data1))) && "internal::predux_all(0101)");
      for (unsigned int i = 0; i < sizeof(Scalar); ++i) data1_bits[k * sizeof(Scalar) + i] = 0xff;
    }

    // predux_any
    for (unsigned int i = 0; i < PacketSize * sizeof(Scalar); ++i) data1_bits[i] = 0x0;
    VERIFY((!internal::predux_any(internal::pload<Packet>(data1))) && "internal::predux_any(0000)");
    for (int k = 0; k < PacketSize; ++k) {
      for (unsigned int i = 0; i < sizeof(Scalar); ++i) data1_bits[k * sizeof(Scalar) + i] = 0xff;
      VERIFY(internal::predux_any(internal::pload<Packet>(data1)) && "internal::predux_any(0101)");
      VERIFY_IS_EQUAL(internal::predux_count(internal::pload<Packet>(data1)), k + 1);
    }
    for (int k = 0; k < PacketSize; ++k) {
      for (unsigned int i = 0; i < sizeof(Scalar); ++i) data1_bits[k * sizeof(Scalar) + i] = 0x00;
    }
    // Each lane alone: a reduction must not lose any lane, including lanes that share a wider register lane.
    for (int k = 0; k < PacketSize; ++k) {
      for (unsigned int i = 0; i < sizeof(Scalar); ++i) data1_bits[k * sizeof(Scalar) + i] = 0xff;
      VERIFY(internal::predux_any(internal::pload<Packet>(data1)) && "internal::predux_any(0010)");
      for (unsigned int i = 0; i < sizeof(Scalar); ++i) data1_bits[k * sizeof(Scalar) + i] = 0x00;
    }
    data1[0] = Scalar(-0.0);
    VERIFY_IS_EQUAL(internal::predux_count(internal::pload<Packet>(data1)), 0);

    for (int k = 0; k < PacketSize; ++k) {
      data1[k] = Scalar(1);
      VERIFY_IS_EQUAL(internal::predux_count(internal::pload<Packet>(data1)), k + 1);
    }

    if (!NumTraits<Scalar>::IsInteger) {
      for (int k = 0; k < PacketSize; ++k) data2[k] = Scalar(0);
      data2[PacketSize - 1] = NumTraits<Scalar>::quiet_NaN();
      VERIFY_IS_EQUAL(internal::predux_count(internal::pload<Packet>(data2)), 1);
    }
  }

  // Test NaN propagation.
  if (!NumTraits<Scalar>::IsInteger) {
    packetmath_minmax_propagation_test<Scalar, Packet>::run();

    // Test reductions with no NaNs.
    ref[0] = data1[0];
    for (int i = 0; i < PacketSize; ++i) ref[0] = internal::pmin<PropagateNumbers>(ref[0], data1[i]);
    VERIFY(internal::isApprox(ref[0], internal::predux_min<PropagateNumbers>(internal::pload<Packet>(data1))) &&
           "internal::predux_min<PropagateNumbers>");
    ref[0] = data1[0];
    for (int i = 0; i < PacketSize; ++i) ref[0] = internal::pmin<PropagateNaN>(ref[0], data1[i]);
    VERIFY(internal::isApprox(ref[0], internal::predux_min<PropagateNaN>(internal::pload<Packet>(data1))) &&
           "internal::predux_min<PropagateNaN>");
    ref[0] = data1[0];
    for (int i = 0; i < PacketSize; ++i) ref[0] = internal::pmax<PropagateNumbers>(ref[0], data1[i]);
    VERIFY(internal::isApprox(ref[0], internal::predux_max<PropagateNumbers>(internal::pload<Packet>(data1))) &&
           "internal::predux_max<PropagateNumbers>");
    ref[0] = data1[0];
    for (int i = 0; i < PacketSize; ++i) ref[0] = internal::pmax<PropagateNaN>(ref[0], data1[i]);
    VERIFY(internal::isApprox(ref[0], internal::predux_max<PropagateNaN>(internal::pload<Packet>(data1))) &&
           "internal::predux_max<PropagateNumbers>");
    // A single NaN.
    const size_t index = std::numeric_limits<size_t>::quiet_NaN() % PacketSize;
    data1[index] = NumTraits<Scalar>::quiet_NaN();
    VERIFY(PacketSize == 1 || !(numext::isnan)(internal::predux_min<PropagateNumbers>(internal::pload<Packet>(data1))));
    VERIFY((numext::isnan)(internal::predux_min<PropagateNaN>(internal::pload<Packet>(data1))));
    VERIFY(PacketSize == 1 || !(numext::isnan)(internal::predux_max<PropagateNumbers>(internal::pload<Packet>(data1))));
    VERIFY((numext::isnan)(internal::predux_max<PropagateNaN>(internal::pload<Packet>(data1))));
    // All NaNs.
    for (int i = 0; i < 4 * PacketSize; ++i) data1[i] = NumTraits<Scalar>::quiet_NaN();
    VERIFY((numext::isnan)(internal::predux_min<PropagateNumbers>(internal::pload<Packet>(data1))));
    VERIFY((numext::isnan)(internal::predux_min<PropagateNaN>(internal::pload<Packet>(data1))));
    VERIFY((numext::isnan)(internal::predux_max<PropagateNumbers>(internal::pload<Packet>(data1))));
    VERIFY((numext::isnan)(internal::predux_max<PropagateNaN>(internal::pload<Packet>(data1))));

    // Test NaN propagation for coefficient-wise min and max.
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = internal::random<bool>() ? NumTraits<Scalar>::quiet_NaN() : Scalar(0);
      data1[i + PacketSize] = internal::random<bool>() ? NumTraits<Scalar>::quiet_NaN() : Scalar(0);
    }
    // Note: NaN propagation is implementation defined for pmin/pmax, so we do not test it here.
    CHECK_CWISE2_IF(PacketTraits::HasMin, propagate_number_min, (internal::pmin<PropagateNumbers>));
    CHECK_CWISE2_IF(PacketTraits::HasMax, propagate_number_max, internal::pmax<PropagateNumbers>);
    CHECK_CWISE2_IF(PacketTraits::HasMin, propagate_nan_min, (internal::pmin<PropagateNaN>));
    CHECK_CWISE2_IF(PacketTraits::HasMax, propagate_nan_max, internal::pmax<PropagateNaN>);
  }

  packetmath_boolean_mask_ops_notcomplex_test<Scalar, Packet>::run();
  packetmath_split_half_compare_test<Scalar, Packet>::run();
}

template <typename Scalar, typename Packet, bool ConjLhs, bool ConjRhs>
void test_conj_helper(Scalar* data1, Scalar* data2, Scalar* ref, Scalar* pval) {
  const int PacketSize = internal::unpacket_traits<Packet>::size;

  internal::conj_if<ConjLhs> cj0;
  internal::conj_if<ConjRhs> cj1;
  internal::conj_helper<Scalar, Scalar, ConjLhs, ConjRhs> cj;
  internal::conj_helper<Packet, Packet, ConjLhs, ConjRhs> pcj;

  for (int i = 0; i < PacketSize; ++i) {
    ref[i] = cj0(data1[i]) * cj1(data2[i]);
    VERIFY(internal::isApprox(ref[i], cj.pmul(data1[i], data2[i])) && "conj_helper pmul");
  }
  internal::pstore(pval, pcj.pmul(internal::pload<Packet>(data1), internal::pload<Packet>(data2)));
  VERIFY(test::areApprox(ref, pval, PacketSize) && "conj_helper pmul");

  for (int i = 0; i < PacketSize; ++i) {
    Scalar tmp = ref[i];
    ref[i] += cj0(data1[i]) * cj1(data2[i]);
    VERIFY(internal::isApprox(ref[i], cj.pmadd(data1[i], data2[i], tmp)) && "conj_helper pmadd");
  }
  internal::pstore(
      pval, pcj.pmadd(internal::pload<Packet>(data1), internal::pload<Packet>(data2), internal::pload<Packet>(pval)));
  VERIFY(test::areApprox(ref, pval, PacketSize) && "conj_helper pmadd");
}

// The FE_DIVBYZERO, FE_INVALID and FE_OVERFLOW flags raised by op(operands, results), where operands are copies of
// in[0, NumIn) and results are copied to out[0, NumOut); none where the environment cannot be held.
template <int NumIn, int NumOut, typename Scalar, typename Op>
int raised_exceptions(const Scalar* in, Scalar* out, Op op) {
  return (std::max)(
      0, fp_exceptions_raised_by_staged<NumIn, NumOut>(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW, in, out, op));
}

template <typename Scalar, typename Packet, bool HasExp = internal::packet_traits<Scalar>::HasExp>
struct exp_complex_test_impl {
  using RealScalar = typename Scalar::value_type;

  static Scalar pexp1(const Scalar& x) {
    Packet px = internal::pset1<Packet>(x);
    Packet py = internal::pexp(px);
    return internal::pfirst(py);
  }

  static Scalar cis(const RealScalar& x) { return Scalar(numext::cos(x), numext::sin(x)); }

  // Verify equality with signed zero.
  static bool is_exactly_equal(RealScalar a, RealScalar b) {
    // NaNs are always unsigned, and always compare not equal directly.
    if ((numext::isnan)(a)) {
      return (numext::isnan)(b);
    }

    RealScalar zero(0);
#if EIGEN_ARCH_ARM
    // 32-bit ARM NEON flushes subnormals to zero.
    // Preserve sign by multiplying by +0.
    if (numext::abs(a) < (std::numeric_limits<RealScalar>::min)()) {
      a = a * zero;
    }
    if (numext::abs(b) < (std::numeric_limits<RealScalar>::min)()) {
      b = b * zero;
    }
#endif

    // Signed zero.
    if (a == zero) {
      // Signs are either 0 or NaN, so verify that their comparisons to zero are equal.
      return (a == b) && ((numext::signbit(a) == zero) == (numext::signbit(b) == zero));
    }
    // Allow _some_ tolerance.
    return verifyIsApprox(a, b);
  }

  // Verify equality with signed zero.
  static bool is_exactly_equal(const Scalar& a, const Scalar& b, bool quiet = false) {
    bool result = is_exactly_equal(numext::real_ref(a), numext::real_ref(b)) &&
                  is_exactly_equal(numext::imag_ref(a), numext::imag_ref(b));
    if (!result && !quiet) {
      std::cout << a << " != " << b << std::endl;
    }
    return result;
  }

  static bool is_sign_exp_unspecified(const Scalar& z) {
    const RealScalar inf = std::numeric_limits<RealScalar>::infinity();
    // If z is (-∞,±∞), the result is (±0,±0) (signs are unspecified)
    if (numext::real_ref(z) == -inf && (numext::isinf)(numext::imag_ref(z))) {
      return true;
    }
    // If z is (+∞,±∞), the result is (±∞,NaN) and FE_INVALID is raised (the sign of the real part is unspecified)
    if (numext::real_ref(z) == +inf && (numext::isinf)(numext::imag_ref(z))) {
      return true;
    }
    // If z is (-∞,NaN), the result is (±0,±0) (signs are unspecified)
    if (numext::real_ref(z) == -inf && (numext::isnan)(numext::imag_ref(z))) {
      return true;
    }
    // If z is (+∞,NaN), the result is (±∞,NaN) (the sign of the real part is unspecified)
    if (numext::real_ref(z) == +inf && (numext::isnan)(numext::imag_ref(z))) {
      return true;
    }
    // If exp(x) overflows to inf and y is finite nonzero, the result involves inf * cos(y) and
    // inf * sin(y). When cos(y) or sin(y) is near a zero crossing (e.g., cos(pi/2)), different
    // trig implementations may produce different signs, so the signs of the result are unspecified.
    if (!(numext::isinf)(numext::imag_ref(z)) && !(numext::isnan)(numext::imag_ref(z)) && numext::imag_ref(z) != 0 &&
        (numext::isinf)(std::exp(numext::real_ref(z)))) {
      return true;
    }
    return false;
  }

  static void run(Scalar* data1, Scalar* data2, Scalar* ref, int size) {
    const int PacketSize = internal::unpacket_traits<Packet>::size;

    for (int i = 0; i < size; ++i) {
      data1[i] = Scalar(internal::random<RealScalar>(), internal::random<RealScalar>());
    }
    CHECK_CWISE1_N(std::exp, internal::pexp, size);

    // Test all corner cases (and more).
    const RealScalar edges[] = {RealScalar(0),
                                RealScalar(1),
                                RealScalar(2),
                                RealScalar(EIGEN_PI / 2),
                                RealScalar(EIGEN_PI),
                                RealScalar(3 * EIGEN_PI / 2),
                                RealScalar(2 * EIGEN_PI),
                                numext::log(NumTraits<RealScalar>::highest()) - 1,
                                NumTraits<RealScalar>::highest(),
                                std::numeric_limits<RealScalar>::infinity(),
                                std::numeric_limits<RealScalar>::quiet_NaN(),
                                -RealScalar(0),
                                -RealScalar(1),
                                -RealScalar(2),
                                -RealScalar(EIGEN_PI / 2),
                                -RealScalar(EIGEN_PI),
                                -RealScalar(3 * EIGEN_PI / 2),
                                -RealScalar(2 * EIGEN_PI),
                                -numext::log(NumTraits<RealScalar>::highest()) + 1,
                                -NumTraits<RealScalar>::highest(),
                                -std::numeric_limits<RealScalar>::infinity(),
                                -std::numeric_limits<RealScalar>::quiet_NaN()};

    for (RealScalar x : edges) {
      for (RealScalar y : edges) {
        Scalar z = Scalar(x, y);
        Scalar w = pexp1(z);
        if (is_sign_exp_unspecified(z)) {
          Scalar abs_w = Scalar(numext::abs(numext::real_ref(w)), numext::abs(numext::imag_ref(w)));
          Scalar expected = numext::exp(z);
          // C99 Annex G: exp(+inf + i inf) = (+-inf, NaN); the macOS libm returns (NaN, NaN).
          if (numext::real_ref(z) == std::numeric_limits<RealScalar>::infinity() &&
              (numext::isinf)(numext::imag_ref(z))) {
            expected =
                Scalar(std::numeric_limits<RealScalar>::infinity(), std::numeric_limits<RealScalar>::quiet_NaN());
          }
          Scalar abs_expected =
              Scalar(numext::abs(numext::real_ref(expected)), numext::abs(numext::imag_ref(expected)));
          VERIFY(is_exactly_equal(abs_w, abs_expected));
        } else {
          Scalar expected = numext::exp(z);
          // C99 Annex G requires cexp(conj(z)) = conj(cexp(z)), so exp(x -+ 0i) has the imaginary part -+0. The macOS
          // libm returns +0 for -0i, and libstdc++ forwards std::exp(std::complex) to it; for an infinite or overflowed
          // real part, the comparison below then takes the relative error of (inf, +0) and (inf, -0), which is NaN.
          if (numext::imag_ref(z) == RealScalar(0) && numext::imag_ref(expected) == RealScalar(0)) {
            numext::imag_ref(expected) = std::copysign(RealScalar(0), numext::imag_ref(z));
          }
          // First try exact equality (handles NaN, signed zeros correctly).
          // Fall back to approximate comparison to allow for small differences
          // in trig functions near zero crossings (e.g., vectorized sincos may
          // compute cos(pi/2) = 0 while scalar std::exp gives ~6.12e-17).
          VERIFY(is_exactly_equal(w, expected, /*quiet=*/true) || verifyIsApprox(w, expected));
        }
      }
    }

    // Where exp(x) overflows, exp(x) cos(y) or exp(x) sin(y) can still be finite: here the real part for y = 1.2 and
    // the imaginary part for y = 3. The reference forms exp(x) = 2^64 exp(x - 64 ln(2)).
    const RealScalar x_big = numext::log(NumTraits<RealScalar>::highest()) + RealScalar(0.5);
    const RealScalar exp_scaled = numext::exp(x_big - RealScalar(64) * RealScalar(EIGEN_LN2));
    for (const RealScalar y : {RealScalar(1.2), RealScalar(3)}) {
      const Scalar w = pexp1(Scalar(x_big, y));
      const RealScalar parts[] = {numext::real_ref(w), numext::imag_ref(w)};
      const RealScalar expected[] = {std::ldexp(exp_scaled * numext::cos(y), 64),
                                     std::ldexp(exp_scaled * numext::sin(y), 64)};
      for (int k = 0; k < 2; ++k) {
        if ((numext::isinf)(expected[k])) {
          VERIFY_IS_EQUAL(parts[k], expected[k]);
        } else {
          VERIFY_IS_APPROX(parts[k], expected[k]);
        }
      }
    }

    const RealScalar inf = std::numeric_limits<RealScalar>::infinity();
    const RealScalar log_highest = numext::log(NumTraits<RealScalar>::highest());
#if !EIGEN_ARCH_ARM  // 32-bit ARM flushes subnormals.
    // Where exp(x / 2) overflows too, exp(x) sin(y) is still finite for a subnormal y, which is sin(y) exactly. The
    // reference is exp(x) y in a wider type that holds exp(x); without one, it is (((y h) h) h) h with h = exp(x / 4),
    // whose partial products are normal.
    using Wide = std::conditional_t<std::is_same<RealScalar, float>::value, double, long double>;
    constexpr bool kWideHoldsExp =
        std::numeric_limits<Wide>::max_exponent > 4 * std::numeric_limits<RealScalar>::max_exponent &&
        std::numeric_limits<Wide>::digits > std::numeric_limits<RealScalar>::digits + 8;
    const RealScalar denorm_min = std::numeric_limits<RealScalar>::denorm_min();
    const RealScalar huge_args[][2] = {
        {RealScalar(2) * log_highest + RealScalar(2), RealScalar(12345) * denorm_min},
        {log_highest - numext::log(RealScalar(4)) - numext::log(denorm_min), denorm_min}};
    for (const auto& arg : huge_args) {
      for (const RealScalar y : {arg[1], -arg[1]}) {
        const Scalar w = pexp1(Scalar(arg[0], y));
        VERIFY_IS_EQUAL(numext::real(w), inf);
        if (kWideHoldsExp) {
          // Within 4 eps (the implementation is within about 2.1 ulps).
          const Wide expected = std::exp(Wide(arg[0])) * Wide(y);
          VERIFY(std::abs(Wide(numext::imag(w)) - expected) <=
                 Wide(4) * Wide(NumTraits<RealScalar>::epsilon()) * std::abs(expected));
        } else {
          const RealScalar h = numext::exp(arg[0] / RealScalar(4));
          VERIFY_IS_APPROX(numext::imag(w), y * h * h * h * h);
        }
      }
    }

    // From (max_exponent - min_exponent + digits) ln(2) on, even exp(x) denorm_min overflows.
    const int max_shift = std::numeric_limits<RealScalar>::max_exponent -
                          std::numeric_limits<RealScalar>::min_exponent + std::numeric_limits<RealScalar>::digits;
    for (const RealScalar shift : {RealScalar(0.5), RealScalar(4)}) {
      for (const RealScalar y : {denorm_min, -denorm_min}) {
        const Scalar w = pexp1(Scalar((RealScalar(max_shift) + shift) * RealScalar(EIGEN_LN2), y));
        VERIFY_IS_EQUAL(numext::real(w), inf);
        VERIFY_IS_EQUAL(numext::imag(w), y > 0 ? inf : -inf);
      }
    }
#endif

    // pexp raises no FE_DIVBYZERO, FE_INVALID or FE_OVERFLOW beyond those of the real pexp of the real parts, which it
    // starts from: also not for x = +-inf or -highest while another element takes the overflow branch.
    {
      using RealPacket = typename internal::unpacket_traits<Packet>::as_real;
      const RealScalar near_overflow = log_highest - RealScalar(0.25);
      for (const RealScalar x0 : {inf, -inf, -NumTraits<RealScalar>::highest()}) {
        Scalar z[PacketSize], w[PacketSize];
        RealScalar x[2 * PacketSize], expx[2 * PacketSize];
        for (int i = 0; i < PacketSize; ++i) {
          z[i] = i == 0 ? Scalar(x0, RealScalar(1)) : Scalar(near_overflow, RealScalar(0.5));
          x[2 * i] = x[2 * i + 1] = numext::real(z[i]);
        }
        const int complex_raised = raised_exceptions<PacketSize, PacketSize>(z, w, [](const Scalar* in, Scalar* out) {
          internal::pstoreu(out, internal::pexp(internal::ploadu<Packet>(in)));
        });
        const int real_raised =
            raised_exceptions<2 * PacketSize, 2 * PacketSize>(x, expx, [](const RealScalar* in, RealScalar* out) {
              internal::pstoreu(out, internal::pexp(internal::ploadu<RealPacket>(in)));
            });
        VERIFY_IS_EQUAL(complex_raised & ~real_raised, 0);
      }
    }

    // An element whose exp(x) is finite gets the same result whatever shares its packet.
    if (PacketSize > 1) {
      Scalar data[PacketSize], alone[PacketSize], mixed[PacketSize];
      for (int i = 0; i < PacketSize; ++i) data[i] = Scalar(RealScalar(1.75) + RealScalar(i), RealScalar(0.5));
      internal::pstoreu(alone, internal::pexp(internal::ploadu<Packet>(data)));
      data[0] = Scalar(x_big, RealScalar(1.2));
      internal::pstoreu(mixed, internal::pexp(internal::ploadu<Packet>(data)));
      for (int i = 1; i < PacketSize; ++i) {
        VERIFY_IS_EQUAL(numext::real(mixed[i]), numext::real(alone[i]));
        VERIFY_IS_EQUAL(numext::imag(mixed[i]), numext::imag(alone[i]));
      }
    }
  }
};

template <typename Scalar, typename Packet>
struct exp_complex_test_impl<Scalar, Packet, false> {
  using RealScalar = typename Scalar::value_type;
  static void run(Scalar*, Scalar*, Scalar*, int){};
};

template <typename Scalar, typename Packet>
void exp_complex_test(Scalar* data1, Scalar* data2, Scalar* ref, int size) {
  exp_complex_test_impl<Scalar, Packet>::run(data1, data2, ref, size);
}

// Computes pdiv(x, y) in every element, checks that the elements agree, stores their value in quotient, and returns the
// FE_DIVBYZERO, FE_INVALID and FE_OVERFLOW flags it raised.
template <typename Scalar, typename Packet>
int pdiv_complex_exceptions(const Scalar& x, const Scalar& y, Scalar& quotient) {
  constexpr int PacketSize = internal::unpacket_traits<Packet>::size;
  Scalar operands[2 * PacketSize], q[PacketSize];
  for (int i = 0; i < PacketSize; ++i) {
    operands[i] = x;
    operands[PacketSize + i] = y;
  }
  const int raised = raised_exceptions<2 * PacketSize, PacketSize>(operands, q, [](const Scalar* in, Scalar* out) {
    internal::pstoreu(out, internal::pdiv(internal::ploadu<Packet>(in),
                                          internal::ploadu<Packet>(in + internal::unpacket_traits<Packet>::size)));
  });
  quotient = q[0];
  for (int i = 1; i < PacketSize; ++i) {
    VERIFY_IS_EQUAL(numext::real(q[i]), numext::real(quotient));
    VERIFY_IS_EQUAL(numext::imag(q[i]), numext::imag(quotient));
  }
  return raised;
}

template <typename Scalar, typename Packet>
void test_mixed_conj_helper(long) {}

template <typename Scalar, typename Packet, typename RealPacket, bool ConjLhs, bool ConjRhs>
void test_mixed_conj_helper_conjugation() {
  using Real = typename NumTraits<Scalar>::Real;
  constexpr int Size = internal::unpacket_traits<Packet>::size;
  Scalar values[Size], actual[Size];
  for (int i = 0; i < Size; ++i) values[i] = Scalar(Real(i + 1), Real(i + 2));
  const Packet y = internal::ploadu<Packet>(values);
  const RealPacket x = internal::pset1<RealPacket>(Real(2));
  const Packet c = internal::pset1<Packet>(Scalar(3, 4));
  internal::conj_helper<RealPacket, Packet, ConjLhs, ConjRhs> real_first;
  internal::conj_helper<Packet, RealPacket, ConjLhs, ConjRhs> complex_first;
  for (int operation = 0; operation < 3; ++operation) {
    for (bool reverse : {false, true}) {
      const Packet result = operation == 0   ? (reverse ? complex_first.pmul(y, x) : real_first.pmul(x, y))
                            : operation == 1 ? (reverse ? complex_first.pmadd(y, x, c) : real_first.pmadd(x, y, c))
                                             : (reverse ? complex_first.pmsub(y, x, c) : real_first.pmsub(x, y, c));
      internal::pstoreu(actual, result);
      for (int i = 0; i < Size; ++i) {
        const Scalar value = (reverse ? ConjLhs : ConjRhs) ? numext::conj(values[i]) : values[i];
        const Scalar expected = Real(2) * value + (operation == 0   ? Scalar(0)
                                                   : operation == 1 ? Scalar(3, 4)
                                                                    : Scalar(-3, -4));
        VERIFY_IS_APPROX(actual[i], expected);
      }
    }
  }
}

template <typename Scalar, typename Packet, typename RealPacket = decltype(std::declval<Packet>().v)>
void test_mixed_conj_helper(int) {
  test_mixed_conj_helper_conjugation<Scalar, Packet, RealPacket, false, false>();
  test_mixed_conj_helper_conjugation<Scalar, Packet, RealPacket, false, true>();
  test_mixed_conj_helper_conjugation<Scalar, Packet, RealPacket, true, false>();
  test_mixed_conj_helper_conjugation<Scalar, Packet, RealPacket, true, true>();
  using Real = typename NumTraits<Scalar>::Real;
  static constexpr int Size = internal::unpacket_traits<Packet>::size;
  const Real eps = NumTraits<Real>::epsilon();
  Real infinity = (std::numeric_limits<Real>::infinity)();
  Real nan = (std::numeric_limits<Real>::quiet_NaN)();
  EIGEN_FAST_MATH_CONSTANT_BARRIER(infinity);
  EIGEN_FAST_MATH_CONSTANT_BARRIER(nan);
  for (int mode = 0; mode < 7; ++mode) {
    Real real[2 * Size];
    Scalar complex[Size], accumulator[Size], expected[Size], actual[Size];
    for (int i = 0; i < Size; ++i) {
      real[2 * i] = real[2 * i + 1] = Real(1) + eps;
      complex[i] = Scalar(Real(1) - eps, -(Real(1) - eps));
      accumulator[i] = Scalar(-1, 1);
      if (mode == 1) {
        real[2 * i] = real[2 * i + 1] = internal::random<Real>();
        complex[i] = internal::random<Scalar>();
        accumulator[i] = internal::random<Scalar>();
      } else if (mode == 2) {
        real[2 * i] = real[2 * i + 1] = Real(0);
        complex[i] = Scalar(Real(-0.0), Real(0));
        accumulator[i] = Scalar(Real(-0.0), Real(0));
      } else if (mode == 3) {
        complex[i] = Scalar(infinity, -infinity);
      } else if (mode == 4) {
        complex[i] = Scalar(nan, Real(i + 1));
      } else if (mode == 5) {
        complex[i] = Scalar((std::numeric_limits<Real>::min)(), -(std::numeric_limits<Real>::min)());
      } else if (mode == 6) {
        real[2 * i] = real[2 * i + 1] = Real(2);
        complex[i] = Scalar((std::numeric_limits<Real>::max)(), -(std::numeric_limits<Real>::max)());
        accumulator[i] = -complex[i];
      }
    }
    const RealPacket x = internal::ploadu<RealPacket>(real);
    const Packet y = internal::ploadu<Packet>(complex), c = internal::ploadu<Packet>(accumulator);
    internal::conj_helper<RealPacket, Packet, false, false> realFirst;
    internal::conj_helper<Packet, RealPacket, false, false> complexFirst;
    for (bool subtract : {false, true}) {
      const Packet accumulator_packet = subtract ? internal::pnegate(c) : c;
      internal::pstoreu(expected, subtract ? Packet(internal::pmsub(x, y.v, accumulator_packet.v))
                                           : Packet(internal::pmadd(x, y.v, accumulator_packet.v)));
      for (int order = 0; order < 2; ++order) {
        const Packet result = subtract ? (order == 0 ? realFirst.pmsub(x, y, accumulator_packet)
                                                     : complexFirst.pmsub(y, x, accumulator_packet))
                                       : (order == 0 ? realFirst.pmadd(x, y, accumulator_packet)
                                                     : complexFirst.pmadd(y, x, accumulator_packet));
        internal::pstoreu(actual, result);
        for (int i = 0; i < Size; ++i)
          for (int component = 0; component < 2; ++component) {
            const Real a = component == 0 ? numext::real(actual[i]) : numext::imag(actual[i]);
            const Real e = component == 0 ? numext::real(expected[i]) : numext::imag(expected[i]);
            if ((numext::isnan)(e)) {
              VERIFY((numext::isnan)(a));
            } else {
              VERIFY_IS_EQUAL(a, e);
              if (e == Real(0)) VERIFY((std::signbit)(a) == (std::signbit)(e));
            }
          }
      }
    }
  }
}

template <typename Scalar, typename Packet>
void packetmath_complex() {
  using PacketTraits = internal::packet_traits<Scalar>;
  using RealScalar = typename Scalar::value_type;
  const int PacketSize = internal::unpacket_traits<Packet>::size;

  const int size = PacketSize * 4;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[PacketSize * 4];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data2[PacketSize * 4];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar ref[PacketSize * 4];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar pval[PacketSize * 4];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) RealScalar realdata[PacketSize * 4];
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) RealScalar realref[PacketSize * 4];

  for (int i = 0; i < size; ++i) {
    data1[i] = internal::random<Scalar>() * Scalar(1e2);
    data2[i] = internal::random<Scalar>() * Scalar(1e2);
  }

  test_conj_helper<Scalar, Packet, false, false>(data1, data2, ref, pval);
  test_conj_helper<Scalar, Packet, false, true>(data1, data2, ref, pval);
  test_conj_helper<Scalar, Packet, true, false>(data1, data2, ref, pval);
  test_conj_helper<Scalar, Packet, true, true>(data1, data2, ref, pval);
  test_mixed_conj_helper<Scalar, Packet>(0);

  // Test pcplxflip.
  {
    for (int i = 0; i < PacketSize; ++i) ref[i] = Scalar(std::imag(data1[i]), std::real(data1[i]));
    internal::pstore(pval, internal::pcplxflip(internal::pload<Packet>(data1)));
    VERIFY(test::areApprox(ref, pval, PacketSize) && "pcplxflip");
  }

  // pcmp_eq is true for a complex element only where both components are equal: data2[i] - data1[i] is (0, 0), (1, 0)
  // or (0, 1) as (i + shift) % 3 is 0, 1 or 2.
  for (int shift = 0; shift < 3; ++shift) {
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = Scalar(RealScalar(i + 1), RealScalar(-i - 2));
      const int k = (i + shift) % 3;
      data2[i] = data1[i] + Scalar(RealScalar(k == 1), RealScalar(k == 2));
    }
    const Packet a = internal::pload<Packet>(data1);
    internal::pstore(pval, internal::pcmp_eq(a, internal::pload<Packet>(data2)));
    internal::pstore(ref, internal::ptrue(a));
    for (int i = 0; i < PacketSize; ++i) {
      if ((i + shift) % 3 != 0) ref[i] = Scalar(0);
    }
    VERIFY(test::areEqualBits(ref, pval, PacketSize, false) && "pcmp_eq");
  }

  const RealScalar zero = RealScalar(0);
  const RealScalar one = RealScalar(1);
  const RealScalar inf = std::numeric_limits<RealScalar>::infinity();
  const RealScalar nan = std::numeric_limits<RealScalar>::quiet_NaN();

  // Test division by a denominator with equal real and imaginary magnitudes
  // to ensure pdiv scaling avoids division by zero (e.g. 1.0 - 1.0i).
  if (PacketTraits::HasDiv) {
    for (int i = 0; i < PacketSize; ++i) {
      data1[i] = Scalar(one, zero);
      RealScalar sign_re = (i & 1) ? -one : one;
      RealScalar sign_im = (i & 2) ? -one : one;
      data2[i] = Scalar(sign_re, sign_im);
    }
    internal::pstore(pval, internal::pdiv(internal::pload<Packet>(data1), internal::pload<Packet>(data2)));
    for (int i = 0; i < PacketSize; ++i) {
      Scalar expected = data1[i] / data2[i];
      VERIFY_IS_APPROX(pval[i], expected);
    }

    // Finite quotients of operands near the overflow threshold, beside an ordinary one. The exact quotients are given:
    // libgcc's complex<double> division overflows on the second.
    const RealScalar big = RealScalar(0.75) * NumTraits<RealScalar>::highest();
    const RealScalar half = RealScalar(0.5);
    const Scalar numerators[] = {Scalar(big, zero), Scalar(big, big), Scalar(big, big), Scalar(one, RealScalar(2))};
    const Scalar denominators[] = {Scalar(big, big), Scalar(one, one), Scalar(big, -big), Scalar(RealScalar(3), one)};
    const Scalar quotients[] = {Scalar(half, -half), Scalar(big, zero), Scalar(zero, one), Scalar(half, half)};
    for (int k = 0; k < 4; ++k) {
      for (int i = 0; i < PacketSize; ++i) {
        data1[i] = numerators[(i + k) % 4];
        data2[i] = denominators[(i + k) % 4];
      }
      internal::pstore(pval, internal::pdiv(internal::pload<Packet>(data1), internal::pload<Packet>(data2)));
      for (int i = 0; i < PacketSize; ++i) VERIFY_IS_APPROX(pval[i], quotients[(i + k) % 4]);
    }

    // Zero components, components of equal magnitude and infinite denominators raise no exception for a finite
    // quotient.
    const RealScalar two = RealScalar(2), three = RealScalar(3), four = RealScalar(4), three_halves = RealScalar(1.5);
    const Scalar exact_operands[][3] = {{Scalar(one, zero), Scalar(one, zero), Scalar(one, zero)},
                                        {Scalar(three, four), Scalar(zero, two), Scalar(two, -three_halves)},
                                        {Scalar(three, four), Scalar(-two, zero), Scalar(-three_halves, -two)},
                                        {Scalar(four, zero), Scalar(two, two), Scalar(one, -one)},
                                        {Scalar(three, four), Scalar(inf, zero), Scalar(zero, zero)},
                                        {Scalar(three, four), Scalar(zero, inf), Scalar(zero, -zero)},
                                        {Scalar(three, four), Scalar(inf, inf), Scalar(zero, zero)}};
    Scalar quotient;
    for (const auto& operands : exact_operands) {
      VERIFY_IS_EQUAL((pdiv_complex_exceptions<Scalar, Packet>(operands[0], operands[1], quotient)), 0);
      VERIFY_IS_EQUAL(numext::real(quotient), numext::real(operands[2]));
      VERIFY_IS_EQUAL(numext::imag(quotient), numext::imag(operands[2]));
    }

    // A zero denominator, whatever the signs of its zeros, raises no exception other than FE_DIVBYZERO.
    const Scalar zero_denominators[] = {Scalar(zero, zero), Scalar(-zero, zero), Scalar(zero, -zero),
                                        Scalar(-zero, -zero)};
    for (const Scalar& denominator : zero_denominators) {
      VERIFY_IS_EQUAL(
          (pdiv_complex_exceptions<Scalar, Packet>(Scalar(three, four), denominator, quotient)) & ~FE_DIVBYZERO, 0);
      VERIFY((numext::isinf)(numext::real(quotient)) && (numext::isinf)(numext::imag(quotient)));
    }

#if !EIGEN_ARCH_ARM  // 32-bit ARM flushes subnormals.
    // A large component beside a subnormal one, divided by one, must come back exactly: scaling the numerator by 1/4
    // would flush the subnormal component.
    const RealScalar tiny = std::numeric_limits<RealScalar>::denorm_min();
    const Scalar mixed[] = {Scalar(big, tiny), Scalar(tiny, -big)};
    for (int k = 0; k < 2; ++k) {
      for (int i = 0; i < PacketSize; ++i) {
        data1[i] = mixed[(i + k) % 2];
        data2[i] = Scalar(one, zero);
      }
      internal::pstore(pval, internal::pdiv(internal::pload<Packet>(data1), internal::pload<Packet>(data2)));
      for (int i = 0; i < PacketSize; ++i) {
        VERIFY_IS_EQUAL(numext::real(pval[i]), numext::real(mixed[(i + k) % 2]));
        VERIFY_IS_EQUAL(numext::imag(pval[i]), numext::imag(mixed[(i + k) % 2]));
      }
    }
#endif
  }

  // Test pisnan.
  {
    const Scalar values[4] = {Scalar(one, one), Scalar(nan, zero), Scalar(zero, nan), Scalar(nan, nan)};
    const bool expect_nan[4] = {false, true, true, true};
    // The scalar instantiation must remain callable with plain std::complex arguments.
    for (int i = 0; i < 4; ++i) {
      VERIFY(numext::is_exactly_zero(internal::pisnan(values[i])) == !expect_nan[i] && "scalar pisnan");
    }
    for (int i = 0; i < size; ++i) data1[i] = values[i % 4];
    for (int j = 0; j < size; j += PacketSize) {
      internal::pstore(data2 + j, internal::pisnan(internal::pload<Packet>(data1 + j)));
    }
    for (int i = 0; i < size; ++i) {
      VERIFY(numext::is_exactly_zero(data2[i]) == !expect_nan[i % 4] && "pisnan");
    }
  }

  // Multiplication and Division.
  {
    std::array<RealScalar, 8> special_values = {zero, one, inf, nan, -zero, -one, -inf, -nan};
    for (RealScalar a : special_values) {
      for (RealScalar b : special_values) {
        for (RealScalar c : special_values) {
          for (RealScalar d : special_values) {
            // CHECK_CWISE2_IF takes the second operand from data1 + PacketSize.
            for (int i = 0; i < PacketSize; ++i) {
              data1[i] = Scalar(a, b);
              data1[i + PacketSize] = Scalar(c, d);
            }
            CHECK_CWISE2_IF(PacketTraits::HasMul, internal::complex_multiply, internal::pmul);
            // pdiv follows Smith's algorithm, but where the scalar version forms 0/0 or inf/inf from a zero divisor or
            // one with two infinite components, pdiv returns the infinite or zero quotient instead.
            if (!(c == zero && d == zero) && !((numext::isinf)(c) && (numext::isinf)(d))) {
              CHECK_CWISE2_IF(PacketTraits::HasDiv, internal::complex_divide_smith, internal::pdiv);
            }
          }
        }
      }
    }
  }

  if (PacketTraits::HasSqrt) {
    for (int i = 0; i < size; ++i) {
      data1[i] = Scalar(internal::random<RealScalar>(), internal::random<RealScalar>());
    }
    CHECK_CWISE1_N(numext::sqrt, internal::psqrt, size);

    // Test misc. corner cases.
    data1[0] = Scalar(zero, zero);
    data1[1] = Scalar(-zero, zero);
    data1[2] = Scalar(one, zero);
    data1[3] = Scalar(zero, one);
    CHECK_CWISE1_N(numext::sqrt, internal::psqrt, 4);
    data1[0] = Scalar(-one, zero);
    data1[1] = Scalar(zero, -one);
    data1[2] = Scalar(one, one);
    data1[3] = Scalar(-one, -one);
    CHECK_CWISE1_N(numext::sqrt, internal::psqrt, 4);
    data1[0] = Scalar(inf, zero);
    data1[1] = Scalar(zero, inf);
    data1[2] = Scalar(-inf, zero);
    data1[3] = Scalar(zero, -inf);
    CHECK_CWISE1_N(numext::sqrt, internal::psqrt, 4);
    data1[0] = Scalar(inf, inf);
    data1[1] = Scalar(-inf, inf);
    data1[2] = Scalar(inf, -inf);
    data1[3] = Scalar(-inf, -inf);
    CHECK_CWISE1_N(numext::sqrt, internal::psqrt, 4);
    // The sign of a zero is part of these results, and CHECK_CWISE1_N compares +0 equal to -0.
    const auto check_sqrt_bits = [&]() {
      for (int i = 0; i < 4; ++i) ref[i] = numext::sqrt(data1[i]);
      for (int j = 0; j < 4; j += PacketSize)
        internal::pstore(data2 + j, internal::psqrt(internal::pload<Packet>(data1 + j)));
      VERIFY(test::areEqualBits(ref, data2, 4) && "internal::psqrt");
    };
    data1[0] = Scalar(-inf, -zero);
    data1[1] = Scalar(-inf, -one);
    data1[2] = Scalar(inf, -zero);
    data1[3] = Scalar(inf, -one);
    check_sqrt_bits();
    data1[0] = Scalar(zero, -zero);
    data1[1] = Scalar(-zero, -zero);
    data1[2] = Scalar(RealScalar(4), -zero);
    data1[3] = Scalar(RealScalar(-4), -zero);
    check_sqrt_bits();
    // |x| + |z| overflows, or |z| / 2 underflows to zero.
    const RealScalar big = NumTraits<RealScalar>::highest();
#if !EIGEN_ARCH_ARM
    const RealScalar denorm = (std::numeric_limits<RealScalar>::denorm_min)();
#else
    // 32-bit ARM flushes denormal inputs to zero.
    const RealScalar denorm = (std::numeric_limits<RealScalar>::min)();
#endif
    data1[0] = Scalar(big, zero);
    data1[1] = Scalar(-big, big);
    data1[2] = Scalar(denorm, zero);
    data1[3] = Scalar(zero, -denorm);
    CHECK_CWISE1_N(numext::sqrt, internal::psqrt, 4);
    // The scaled paths with |y| << |x| or |x| << |y|, and both sides of their thresholds highest / 4 and 2 * min. The
    // comparison above is relative to |z| and cannot see the smaller component, so compare components.
    const auto check_sqrt_components = [&]() {
      for (int j = 0; j < 4; j += PacketSize)
        internal::pstore(data2 + j, internal::psqrt(internal::pload<Packet>(data1 + j)));
      for (int i = 0; i < 4; ++i) {
        const Scalar r = numext::sqrt(data1[i]);
        VERIFY_IS_APPROX(numext::real(data2[i]), numext::real(r));
        VERIFY_IS_APPROX(numext::imag(data2[i]), numext::imag(r));
      }
    };
    const RealScalar eps = NumTraits<RealScalar>::epsilon();
    const RealScalar tiny = eps * eps;
    data1[0] = Scalar(big, tiny);
    data1[1] = Scalar(big, -tiny);
    data1[2] = Scalar(-big, tiny);
    data1[3] = Scalar(-big, -tiny);
    check_sqrt_components();
    const RealScalar quarter = big / RealScalar(4);
    const RealScalar above_quarter = numext::nextafter(quarter, inf);
    data1[0] = Scalar(quarter, one);
    data1[1] = Scalar(-above_quarter, one);
    data1[2] = Scalar(one, quarter);
    data1[3] = Scalar(one, -above_quarter);
    check_sqrt_components();
    const RealScalar two_min = RealScalar(2) * (std::numeric_limits<RealScalar>::min)();
    const RealScalar below_two_min = numext::nextafter(two_min, zero);
    data1[0] = Scalar(two_min, denorm);
    data1[1] = Scalar(-below_two_min, denorm);
    data1[2] = Scalar(-(std::numeric_limits<RealScalar>::min)(), -denorm);
    data1[3] = Scalar(denorm, -below_two_min);
    check_sqrt_components();
#if !EIGEN_ARCH_ARM
    // A subnormal minor component is rounded once: 0.5 * (y / rho) rounded (2/3) * denorm_min to 0.
    const RealScalar nine_sixteenths = RealScalar(0.5625);
    data1[0] = Scalar(nine_sixteenths, denorm);
    data1[1] = Scalar(-nine_sixteenths, denorm);
    data1[2] = Scalar(nine_sixteenths, -denorm);
    data1[3] = Scalar(-nine_sixteenths, -denorm);
    check_sqrt_components();
#endif
    data1[0] = Scalar(nan, zero);
    data1[1] = Scalar(zero, nan);
    data1[2] = Scalar(nan, one);
    data1[3] = Scalar(one, nan);
    CHECK_CWISE1_N(numext::sqrt, internal::psqrt, 4);
    data1[0] = Scalar(nan, nan);
    data1[1] = Scalar(inf, nan);
    data1[2] = Scalar(nan, inf);
    data1[3] = Scalar(-inf, nan);
    CHECK_CWISE1_N(numext::sqrt, internal::psqrt, 4);
    // One infinite lane among ordinary ones still selects the handling of extreme inputs, also when pmax drops the
    // inf of (NaN, inf).
    for (const Scalar& special : {Scalar(nan, inf), Scalar(nan, -inf), Scalar(-inf, -one), Scalar(one, -inf)}) {
      for (int k = 0; k < 4; ++k) {
        for (int i = 0; i < 4; ++i) data1[i] = Scalar(i % 2 ? RealScalar(-4) : RealScalar(4), zero);
        data1[k] = special;
        check_sqrt_bits();
      }
    }
  }
  if (PacketTraits::HasLog) {
    const auto check_finite_log = [&]() {
      for (int j = 0; j < size; j += PacketSize)
        internal::pstore(data2 + j, internal::plog(internal::pload<Packet>(data1 + j)));
      for (int i = 0; i < size; ++i) {
        const std::complex<long double> z(static_cast<long double>(data1[i].real()),
                                          static_cast<long double>(data1[i].imag()));
        const std::complex<long double> expected = std::log(z);
        // The rounded hypot loses relative accuracy in log(|z|) near |z| = 1; arg(z) keeps a relative bound.
        const long double eps = 8 * static_cast<long double>(NumTraits<RealScalar>::epsilon());
        if ((std::isfinite)(expected.real())) {
          VERIFY(std::abs(static_cast<long double>(data2[i].real()) - expected.real()) <=
                 eps * (1 + std::abs(expected.real())));
        } else {
          VERIFY_IS_EQUAL(data2[i].real(), static_cast<RealScalar>(expected.real()));
        }
        VERIFY(std::abs(static_cast<long double>(data2[i].imag()) - expected.imag()) <=
               eps * std::abs(expected.imag()));
      }
    };
    for (int i = 0; i < size; ++i) {
      data1[i] = Scalar(internal::random<RealScalar>(), internal::random<RealScalar>());
    }
    check_finite_log();
    for (int i = 0; i < size; ++i) data1[i] = Scalar(one, (i % 2 ? -one : one) * NumTraits<RealScalar>::epsilon());
    check_finite_log();

    // Test misc. corner cases.
    for (RealScalar x : {zero, one, inf}) {
      for (RealScalar y : {zero, one, inf}) {
        data1[0] = Scalar(x, y);
        data1[1] = Scalar(-x, y);
        data1[2] = Scalar(x, -y);
        data1[3] = Scalar(-x, -y);
        CHECK_CWISE1_IM1ULP_N(std::log, internal::plog, 4);
      }
    }
    // |z|^2 overflows or underflows while log|z| is finite.
    const RealScalar big = numext::sqrt(NumTraits<RealScalar>::highest()) * RealScalar(4);
    const RealScalar tiny = numext::sqrt((std::numeric_limits<RealScalar>::min)()) / RealScalar(4);
    data1[0] = Scalar(big, one);
    data1[1] = Scalar(-big, big);
    data1[2] = Scalar(tiny, zero);
    data1[3] = Scalar(tiny, -tiny);
    CHECK_CWISE1_N(std::log, internal::plog, 4);
    // |z| itself overflows, or rounds to a subnormal and loses its factor sqrt(2). libc++'s std::log takes
    // log(abs(z)) and fails the same way, so the reference is log|(r, r)| = log(r) + log(2) / 2.
    const RealScalar highest = NumTraits<RealScalar>::highest();
#if EIGEN_ARCH_ARM  // 32-bit ARM flushes subnormals.
    const RealScalar smallest = highest;
#else
    const RealScalar smallest = std::numeric_limits<RealScalar>::denorm_min();
#endif
    const RealScalar half_ln2 = RealScalar(EIGEN_LN2) / RealScalar(2);
    const RealScalar quarter_pi = RealScalar(EIGEN_PI) / RealScalar(4);
    data1[0] = Scalar(highest, highest);
    data1[1] = Scalar(-highest, -highest);
    data1[2] = Scalar(smallest, smallest);
    data1[3] = Scalar(-smallest, smallest);
    ref[0] = Scalar(numext::log(highest) + half_ln2, quarter_pi);
    ref[1] = Scalar(numext::log(highest) + half_ln2, RealScalar(-3) * quarter_pi);
    ref[2] = Scalar(numext::log(smallest) + half_ln2, quarter_pi);
    ref[3] = Scalar(numext::log(smallest) + half_ln2, RealScalar(3) * quarter_pi);
    for (int j = 0; j < 4; j += PacketSize)
      internal::pstore(data2 + j, internal::plog(internal::pload<Packet>(data1 + j)));
    VERIFY(test::areApprox(ref, data2, 4) && "internal::plog");
    // Set reference results to nan.
    // Some architectures don't handle IEEE edge cases correctly
    ref[0] = Scalar(nan, nan);
    ref[1] = Scalar(nan, nan);
    ref[2] = Scalar(nan, nan);
    ref[3] = Scalar(nan, nan);
    for (RealScalar x : {zero, one}) {
      data1[0] = Scalar(x, nan);
      data1[1] = Scalar(-x, nan);
      data1[2] = Scalar(nan, x);
      data1[3] = Scalar(nan, -x);
      for (int j = 0; j < size; j += PacketSize)
        internal::pstore(data2 + j, internal::plog(internal::pload<Packet>(data1 + j)));
      VERIFY(test::areApprox(ref, data2, 4));
    }
    data1[0] = Scalar(inf, nan);
    data1[1] = Scalar(-inf, nan);
    data1[2] = Scalar(nan, inf);
    data1[3] = Scalar(nan, -inf);
    CHECK_CWISE1_IM1ULP_N(numext::log, internal::plog, 4);

    // plog2 against the scalar functor, with each input alone among ordinary lanes: signed zeros, an infinity beside a
    // NaN, and a modulus that overflows or is subnormal.
    const internal::scalar_log2_op<Scalar> log2_op;
    for (const Scalar& special :
         {Scalar(-zero, -zero), Scalar(-one, -zero), Scalar(one, -zero), Scalar(inf, nan), Scalar(-inf, nan),
          Scalar(nan, inf), Scalar(nan, -inf), Scalar(highest, highest), Scalar(smallest, smallest)}) {
      for (int k = 0; k < PacketSize; ++k) {
        for (int i = 0; i < PacketSize; ++i) data1[i] = Scalar(RealScalar(3), RealScalar(-4));
        data1[k] = special;
        internal::pstore(data2, internal::plog2(internal::pload<Packet>(data1)));
        for (int i = 0; i < PacketSize; ++i) {
          const Scalar expected = log2_op(data1[i]);
          VERIFY(log_part_matches(data2[i].real(), expected.real()) && "internal::plog2");
          VERIFY(log_part_matches(data2[i].imag(), expected.imag()) && "internal::plog2");
        }
      }
    }
    complex_hypot_test<Scalar, Packet,
                       typename std::conditional<std::is_same<RealScalar, float>::value, double, long double>::type>();
  }
  exp_complex_test<Scalar, Packet>(data1, data2, ref, size);
}

template <typename Scalar, typename Packet>
void packetmath_scatter_gather() {
  using RealScalar = typename NumTraits<Scalar>::Real;
  const int PacketSize = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_TO_BOUNDARY(unpacket_traits<Packet>::alignment) Scalar data1[PacketSize];
  RealScalar refvalue = RealScalar(0);
  for (int i = 0; i < PacketSize; ++i) {
    data1[i] = internal::random<Scalar>();
  }

  int stride = internal::random<int>(1, 20);

  // Buffer of zeros.
  EIGEN_ALIGN_MAX Scalar buffer[PacketSize * 20] = {};

  Packet packet = internal::pload<Packet>(data1);
  internal::pscatter<Scalar, Packet>(buffer, packet, stride);

  for (int i = 0; i < PacketSize * 20; ++i) {
    if ((i % stride) == 0 && i < stride * PacketSize) {
      VERIFY(test::isApproxAbs(buffer[i], data1[i / stride], refvalue) && "pscatter");
    } else {
      VERIFY(test::isApproxAbs(buffer[i], Scalar(0), refvalue) && "pscatter");
    }
  }

  for (int i = 0; i < PacketSize * 7; ++i) {
    buffer[i] = internal::random<Scalar>();
  }
  packet = internal::pgather<Scalar, Packet>(buffer, 7);
  internal::pstore(data1, packet);
  for (int i = 0; i < PacketSize; ++i) {
    VERIFY(test::isApproxAbs(data1[i], buffer[i * 7], refvalue) && "pgather");
  }

  for (Index N = 0; N <= PacketSize; ++N) {
    for (Index i = 0; i < N; ++i) {
      data1[i] = internal::random<Scalar>();
    }

    for (Index i = 0; i < N * 20; ++i) {
      buffer[i] = Scalar(0);
    }

    packet = internal::pload_partial<Packet>(data1, N);
    internal::pscatter_partial<Scalar, Packet>(buffer, packet, stride, N);

    for (Index i = 0; i < N * 20; ++i) {
      if ((i % stride) == 0 && i < stride * N) {
        VERIFY(test::isApproxAbs(buffer[i], data1[i / stride], refvalue) && "pscatter_partial");
      } else {
        VERIFY(test::isApproxAbs(buffer[i], Scalar(0), refvalue) && "pscatter_partial");
      }
    }

    for (Index i = 0; i < N * 7; ++i) {
      buffer[i] = internal::random<Scalar>();
    }
    packet = internal::pgather_partial<Scalar, Packet>(buffer, 7, N);
    internal::pstore_partial(data1, packet, N);
    for (Index i = 0; i < N; ++i) {
      VERIFY(test::isApproxAbs(data1[i], buffer[i * 7], refvalue) && "pgather_partial");
    }
  }
}

// At saturated unsigned short operands the scalar pmul family must wrap, not overflow the int that
// integral promotion would otherwise multiply in.
void packetmath_unsigned_short() {
  // Volatile inputs keep sanitizer builds from folding away the promotions.
  volatile unsigned short values[] = {0, 1, 32768, 40232, 58075, 65535};
  const unsigned short c = 65535;
  for (unsigned short a : values) {
    for (unsigned short b : values) {
      VERIFY_IS_EQUAL(internal::pmul(a, b), test::REF_MUL(a, b));
      VERIFY_IS_EQUAL(internal::pmadd(a, b, c), REF_MADD(a, b, c));
      VERIFY_IS_EQUAL(internal::pmsub(a, b, c), REF_MSUB(a, b, c));
      VERIFY_IS_EQUAL(internal::pnmadd(a, b, c), REF_NMADD(a, b, c));
      VERIFY_IS_EQUAL(internal::pnmsub(a, b, c), REF_NMSUB(a, b, c));
    }
  }
}

void packetmath_bfloat16_abs_array() {
  // Keep public evaluator coverage with complete packets and a scalar tail.
  constexpr Index count = 2 * internal::packet_traits<bfloat16>::size + 1;
  const numext::uint16_t samples[] = {0x8000, 0x8001, 0x807f, 0x8080, 0xbf80, 0xff80, 0xff81, 0xffff};
  Array<bfloat16, Dynamic, 1> input(count), result(count);
  for (Index i = 0; i < count; ++i) {
    input(i) = numext::bit_cast<bfloat16>(samples[i % 8]);
  }
  input(count - 1) = numext::bit_cast<bfloat16>(numext::uint16_t(0xffff));
  result = input.abs();
  for (Index i = 0; i < count; ++i) {
    const auto expected = static_cast<numext::uint16_t>(numext::bit_cast<numext::uint16_t>(input(i)) & 0x7fff);
    VERIFY_IS_EQUAL(numext::bit_cast<numext::uint16_t>(result(i)), expected);
  }
}

template <typename Scalar>
void packetmath_binary_sign_subnormals() {
  using Packet = typename internal::packet_traits<Scalar>::type;
  using Binary = internal::binary_floating_point_traits<Scalar>;
  using Bits = typename Binary::Bits;
  constexpr Index packet_size = internal::unpacket_traits<Packet>::size;
  constexpr Index count = 12 * packet_size + 1;
  const Bits sign = Binary::kSignBit;
  const Bits min_normal = Binary::kExponentUnit;
  const Bits infinity = Binary::kExponentMask;
  const Bits one = Binary::bits(Scalar(1));
  const Bits nan = infinity | (min_normal >> 1) | Bits(0x12345);
  const Bits samples[] = {Bits(0),
                          sign,
                          Bits(1),
                          sign | Bits(1),
                          min_normal - 1,
                          sign | (min_normal - 1),
                          one,
                          sign | one,
                          infinity,
                          sign | infinity,
                          nan,
                          sign | nan};
  Array<Scalar, Dynamic, 1> input(count), result(count);
  for (Index i = 0; i < count; ++i) input(i) = numext::bit_cast<Scalar>(samples[i % 12]);
  input(count - 1) = numext::bit_cast<Scalar>(sign | Bits(1));  // Exercise the scalar tail.
  result = input.sign();
  for (Index i = 0; i < count; ++i) {
    const Bits bits = numext::bit_cast<Bits>(input(i));
    const Bits magnitude = bits & ~sign;
    const Bits expected = magnitude > infinity ? bits : magnitude == 0 ? Bits(0) : (bits & sign) | one;
    VERIFY_IS_EQUAL(numext::bit_cast<Bits>(result(i)), expected);
  }

  EIGEN_ALIGN_MAX Scalar lanes[packet_size];
  for (Index i = 0; i < packet_size; ++i) lanes[i] = numext::bit_cast<Scalar>(samples[2 + (i % 4)]);
  const Packet packet = internal::psign(internal::ploadu<Packet>(lanes));
  internal::pstoreu(lanes, packet);
  for (Index i = 0; i < packet_size; ++i) {
    const Bits bits = samples[2 + (i % 4)];
    const Bits expected = bits & sign ? sign | one : one;
    VERIFY_IS_EQUAL(numext::bit_cast<Bits>(lanes[i]), expected);
  }
}

#if EIGEN_ARCH_i386_OR_x86_64
// Under flush-to-zero inputs, psqrt of a subnormal may return the lane unchanged (as the AVX-512 fast-math kernel does)
// or a zero of its sign, but not NaN, and must leave the other lanes alone.
template <typename Scalar>
void packetmath_sqrt_flushed_subnormals() {
  using Packet = typename internal::packet_traits<Scalar>::type;
  using Binary = internal::binary_floating_point_traits<Scalar>;
  using Bits = typename Binary::Bits;
  constexpr Index packet_size = internal::unpacket_traits<Packet>::size;
  const Bits sign = Binary::kSignBit;
  const Bits subnormals[] = {Bits(1), Bits(3), Binary::kExponentUnit >> 1, Binary::kExponentUnit - 1};
  EIGEN_ALIGN_MAX Scalar input[packet_size], output[packet_size];
  for (const Bits subnormal : subnormals) {
    for (const Bits sign_bit : {Bits(0), sign}) {
      for (Index i = 0; i < packet_size; ++i) {
        input[i] = i % 2 == 0 ? numext::bit_cast<Scalar>(subnormal | sign_bit) : Scalar(4);
      }
      internal::pstore(output, internal::psqrt(internal::pload<Packet>(input)));
      for (Index i = 0; i < packet_size; ++i) {
        const Bits bits = numext::bit_cast<Bits>(output[i]);
        if (i % 2 == 0) {
          VERIFY(bits == (subnormal | sign_bit) || bits == sign_bit);
        } else {
          VERIFY_IS_EQUAL(output[i], Scalar(2));
        }
      }
    }
  }
}

#endif  // EIGEN_ARCH_i386_OR_x86_64

#if defined(EIGEN_VECTORIZE_AVX2)
// Packet4d <-> Packet4l casts, which are an intrinsic with AVX-512DQ+VL and bit manipulation or a scalar loop
// otherwise, against the scalar casts at the edges of the int64 range and of the double significand.
void packetmath_cast_double_int64_edges() {
  using internal::Packet4d;
  using internal::Packet4l;
  const double doubles[] = {0.0,
                            -0.0,
                            0.5,
                            -0.5,
                            0.9999999999999999,
                            -0.9999999999999999,
                            1.0,
                            -1.0,
                            1.5,
                            -1.5,
                            4503599627370495.5,
                            -4503599627370495.5,
                            4503599627370496.0,
                            9007199254740992.0,
                            4611686018427387904.0,
                            -4611686018427387904.0,
                            9223372036854774784.0,
                            -9223372036854774784.0,
                            -9223372036854775808.0,
                            std::numeric_limits<double>::denorm_min(),
                            -std::numeric_limits<double>::denorm_min()};
  const int64_t integers[] = {0,
                              1,
                              -1,
                              9007199254740993LL,
                              -9007199254740993LL,
                              9007199254740995LL,
                              4611686018427387905LL,
                              NumTraits<int64_t>::highest(),
                              NumTraits<int64_t>::lowest(),
                              NumTraits<int64_t>::highest() - 1};
  constexpr int kDoubles = sizeof(doubles) / sizeof(doubles[0]);
  constexpr int kIntegers = sizeof(integers) / sizeof(integers[0]);
  EIGEN_ALIGN_MAX double d[4], d_out[4];
  EIGEN_ALIGN_MAX int64_t l[4], l_out[4];
  for (int first = 0; first < kDoubles; ++first) {
    for (int i = 0; i < 4; ++i) d[i] = doubles[(first + 5 * i) % kDoubles];
    internal::pstore(l_out, internal::pcast<Packet4d, Packet4l>(internal::pload<Packet4d>(d)));
    for (int i = 0; i < 4; ++i) VERIFY_IS_EQUAL(l_out[i], static_cast<int64_t>(d[i]));
  }
  for (int first = 0; first < kIntegers; ++first) {
    for (int i = 0; i < 4; ++i) l[i] = integers[(first + 3 * i) % kIntegers];
    internal::pstore(d_out, internal::pcast<Packet4l, Packet4d>(internal::pload<Packet4l>(l)));
    for (int i = 0; i < 4; ++i) VERIFY_IS_EQUAL(d_out[i], static_cast<double>(l[i]));
  }
}
#endif

// Calls test() with subnormal inputs flushed to zero, where the hardware can.
template <typename Test>
void packetmath_with_flushed_inputs(Test test) {
  ScopedFlushToZero flush;
  if (!flush.isSupported()) return;
#if EIGEN_ARCH_i386_OR_x86_64 && defined(_MM_SET_DENORMALS_ZERO_MODE)
  // FTZ flushes results; DAZ makes float comparisons read subnormal inputs as zero.
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
  VERIFY(ScopedFlushToZero::hardwareFlushesSubnormalInputs());
  test();
}

#if defined(EIGEN_VECTORIZE_AVX) || defined(EIGEN_VECTORIZE_AVX512) || defined(EIGEN_VECTORIZE_NEON) || \
    defined(EIGEN_VECTORIZE_ALTIVEC) || defined(EIGEN_VECTORIZE_VSX)
void packetmath_bfloat16_sign_bits() {
  using Packet = internal::packet_traits<bfloat16>::type;
  constexpr int packet_size = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_MAX bfloat16 input[packet_size], output[packet_size];
  for (unsigned first = 0; first < 65536; first += packet_size) {
    for (int i = 0; i < packet_size; ++i) {
      input[i] = numext::bit_cast<bfloat16>(static_cast<numext::uint16_t>(first + i));
    }
    internal::pstoreu(output, internal::psign(internal::ploadu<Packet>(input)));
    for (int i = 0; i < packet_size; ++i) {
      const numext::uint16_t bits = static_cast<numext::uint16_t>(first + i);
      const numext::uint16_t magnitude = bits & 0x7fff;
      numext::uint16_t expected = 0;
      if (magnitude > 0x7f80) {
        expected = bits;
      } else if (magnitude != 0) {
        expected = static_cast<numext::uint16_t>((bits & 0x8000) | 0x3f80);
      }
      VERIFY_IS_EQUAL(numext::bit_cast<numext::uint16_t>(output[i]), expected);
    }
  }
}
#endif

#if defined(EIGEN_VECTORIZE_ALTIVEC) || defined(EIGEN_VECTORIZE_VSX)
// Lanes above 65535 saturate and leave the other lanes alone, for every placement of the overflowing lanes among the
// even and the odd lanes.
void packetmath_bfloat16_to_unsigned_short_cast() {
  using BfPacket = internal::Packet8bf;
  using UsPacket = internal::Packet8us;
  EIGEN_ALIGN_MAX bfloat16 input[8];
  EIGEN_ALIGN_MAX numext::uint16_t output[8];
  for (int overflow = 0; overflow < 256; ++overflow) {
    for (int i = 0; i < 8; ++i) {
      input[i] = bfloat16(((overflow >> i) & 1) ? 70000.0f + 1000.0f * i : 10.0f * (i + 1));
    }
    internal::pstore(output, internal::pcast<BfPacket, UsPacket>(internal::pload<BfPacket>(input)));
    for (int i = 0; i < 8; ++i) {
      VERIFY_IS_EQUAL(output[i], static_cast<numext::uint16_t>(((overflow >> i) & 1) ? 65535 : 10 * (i + 1)));
    }
  }
}
#endif

#if defined(EIGEN_VECTORIZE_AVX) || defined(EIGEN_VECTORIZE_AVX512) || defined(EIGEN_VECTORIZE_NEON) || \
    defined(EIGEN_VECTORIZE_SME) || defined(EIGEN_VECTORIZE_RVV10BF16)
// The bfloat16 arithmetic packets round a float result to nearest even. Check them against that rounding applied to
// the float packet op, over every encoding of one operand and a fixed set for the other that puts sums and products
// on exact midpoints: 1 and 3 against [256, 512), 1 + 2^-7 and 2^-7 against values near 1, plus the range ends and
// the special values. NaN lanes compare as NaN, since a kernel may keep the operand's payload.
template <typename Packet>
void packetmath_bfloat16_arithmetic_rounding() {
  constexpr int packet_size = internal::unpacket_traits<Packet>::size;
  using FloatPacket =
      typename internal::find_packet_by_size<float, internal::plain_enum_min(
                                                        packet_size, internal::packet_traits<float>::size)>::type;
  constexpr int float_size = internal::unpacket_traits<FloatPacket>::size;
  static_assert(packet_size % float_size == 0, "the bfloat16 packet must span whole float packets");
  const numext::uint16_t others[] = {0x0000, 0x8000, 0x3f80, 0x4040, 0x3f81, 0x3c00, 0x4380, 0xbf81,
                                     0x7f7f, 0x0080, 0x0001, 0x7f80, 0xff80, 0x7fc0, 0x7f81, 0x3f7f};
  constexpr int count = sizeof(others) / sizeof(others[0]);
  EIGEN_ALIGN_MAX bfloat16 a[packet_size], b[packet_size], c[packet_size], out[packet_size];
  EIGEN_ALIGN_MAX float fa[packet_size], fb[packet_size], fc[packet_size], ref[packet_size];
  // op is applied to the float operands one float packet at a time.
  auto verify = [&](const Packet& result, auto op) {
    internal::pstore(out, result);
    for (int k = 0; k < packet_size; k += float_size) {
      internal::pstore(ref + k, op(internal::pload<FloatPacket>(fa + k), internal::pload<FloatPacket>(fb + k),
                                   internal::pload<FloatPacket>(fc + k)));
    }
    for (int i = 0; i < packet_size; ++i) {
      numext::uint16_t got = numext::bit_cast<numext::uint16_t>(out[i]);
      numext::uint16_t want = numext::bit_cast<numext::uint16_t>(static_cast<bfloat16>(ref[i]));
      if ((want & 0x7fff) > 0x7f80) {
        VERIFY((got & 0x7fff) > 0x7f80);
      } else {
        VERIFY_IS_EQUAL(got, want);
      }
    }
  };
  for (int j = 0; j < count; ++j) {
    for (int i = 0; i < packet_size; ++i) {
      b[i] = numext::bit_cast<bfloat16>(others[j]);
      c[i] = numext::bit_cast<bfloat16>(others[(j + 1) % count]);
      fb[i] = static_cast<float>(b[i]);
      fc[i] = static_cast<float>(c[i]);
    }
    Packet qb = internal::pload<Packet>(b), qc = internal::pload<Packet>(c);
    for (unsigned first = 0; first < 65536; first += packet_size) {
      for (int i = 0; i < packet_size; ++i) {
        a[i] = numext::bit_cast<bfloat16>(static_cast<numext::uint16_t>(first + i));
        fa[i] = static_cast<float>(a[i]);
      }
      Packet qa = internal::pload<Packet>(a);
      using P = const FloatPacket&;
      verify(internal::padd(qa, qb), [](P x, P y, P) { return internal::padd(x, y); });
      verify(internal::psub(qa, qb), [](P x, P y, P) { return internal::psub(x, y); });
      verify(internal::pmul(qa, qb), [](P x, P y, P) { return internal::pmul(x, y); });
      verify(internal::pdiv(qa, qb), [](P x, P y, P) { return internal::pdiv(x, y); });
      verify(internal::pabsdiff(qa, qb), [](P x, P y, P) { return internal::pabsdiff(x, y); });
      verify(internal::pmadd(qa, qb, qc), [](P x, P y, P z) { return internal::pmadd(x, y, z); });
      verify(internal::pmsub(qa, qb, qc), [](P x, P y, P z) { return internal::pmsub(x, y, z); });
      verify(internal::pnmadd(qa, qb, qc), [](P x, P y, P z) { return internal::pnmadd(x, y, z); });
      verify(internal::pnmsub(qa, qb, qc), [](P x, P y, P z) { return internal::pnmsub(x, y, z); });
    }
  }
}

// The nearest bfloat16 to a double, ties to even. Rounding through float first could tip a bfloat16 tie, so the
// candidates are the truncation of float(value) and its neighbours, compared in double.
numext::uint16_t round_to_bfloat16_bits(double value) {
  float single = static_cast<float>(value);
  numext::uint16_t truncated = static_cast<numext::uint16_t>(numext::bit_cast<numext::uint32_t>(single) >> 16);
  if (!(numext::isfinite)(single) || single == 0.0f) return truncated;
  numext::uint16_t best = truncated;
  double best_error = NumTraits<double>::infinity();
  for (int step = -1; step <= 1; ++step) {
    numext::uint16_t candidate = static_cast<numext::uint16_t>(truncated + step);
    double error = numext::abs(static_cast<double>(static_cast<float>(numext::bit_cast<bfloat16>(candidate))) - value);
    if (error < best_error || (error == best_error && (candidate & 1) == 0)) {
      best = candidate;
      best_error = error;
    }
  }
  return best;
}

// psqrt and prsqrt over every bfloat16 encoding against references rounded once from double: the backends that
// enable this claim correctly rounded results. With flushed set, the FPU reads a subnormal input as a zero of its
// sign, and so does the reference; a kernel that passes such a lane through unchanged, as the AVX-512 fast-math
// psqrt does under DAZ, is accepted too.
template <typename Packet>
void packetmath_bfloat16_sqrt_exhaustive(bool flushed) {
  constexpr int packet_size = internal::unpacket_traits<Packet>::size;
  EIGEN_ALIGN_MAX bfloat16 input[packet_size], sqrt_output[packet_size], rsqrt_output[packet_size];
  for (unsigned first = 0; first < 65536; first += packet_size) {
    for (int i = 0; i < packet_size; ++i) {
      input[i] = numext::bit_cast<bfloat16>(static_cast<numext::uint16_t>(first + i));
    }
    internal::pstoreu(sqrt_output, internal::psqrt(internal::ploadu<Packet>(input)));
    internal::pstoreu(rsqrt_output, internal::prsqrt(internal::ploadu<Packet>(input)));
    for (int i = 0; i < packet_size; ++i) {
      numext::uint16_t input_bits = static_cast<numext::uint16_t>(first + i);
      bool flushed_subnormal = flushed && (input_bits & 0x7f80) == 0 && (input_bits & 0x7f) != 0;
      numext::uint16_t bits = flushed_subnormal ? static_cast<numext::uint16_t>(input_bits & 0x8000) : input_bits;
      numext::uint16_t sqrt_bits = numext::bit_cast<numext::uint16_t>(sqrt_output[i]);
      numext::uint16_t rsqrt_bits = numext::bit_cast<numext::uint16_t>(rsqrt_output[i]);
      if ((bits & 0x7fff) > 0x7f80 || bits > 0x8000) {
        // NaN, or negative and not -0.
        VERIFY((sqrt_bits & 0x7fff) > 0x7f80);
        VERIFY((rsqrt_bits & 0x7fff) > 0x7f80);
      } else {
        double x = static_cast<double>(static_cast<float>(numext::bit_cast<bfloat16>(bits)));
        numext::uint16_t sqrt_expected = round_to_bfloat16_bits(std::sqrt(x));
        if (flushed_subnormal && sqrt_bits == input_bits) sqrt_expected = input_bits;
        VERIFY_IS_EQUAL(sqrt_bits, sqrt_expected);
        VERIFY_IS_EQUAL(rsqrt_bits, round_to_bfloat16_bits(1.0 / std::sqrt(x)));
      }
    }
  }
}

template <typename Packet>
void packetmath_bfloat16_sqrt_exhaustive_flushed() {
  ScopedFlushToZero flush_to_zero(FlushToZeroMode::Both);
  if (flush_to_zero.mode() != FlushToZeroMode::Both) return;
  packetmath_bfloat16_sqrt_exhaustive<Packet>(true);
}
#endif

namespace Eigen {
namespace test {

template <typename Scalar, typename PacketType>
struct runall<Scalar, PacketType, false, false> {  // i.e. float or double
  static void run() {
    if (g_first_pass) packetmath_abs_bits<Scalar, PacketType>();
    packetmath<Scalar, PacketType>();
    packetmath_scatter_gather<Scalar, PacketType>();
    packetmath_notcomplex<Scalar, PacketType>();
    packetmath_real<Scalar, PacketType>();
  }
};

template <typename Scalar, typename PacketType>
struct runall<Scalar, PacketType, false, true> {  // i.e. int
  static void run() {
    packetmath<Scalar, PacketType>();
    packetmath_scatter_gather<Scalar, PacketType>();
    packetmath_notcomplex<Scalar, PacketType>();
  }
};

template <typename Scalar, typename PacketType>
struct runall<Scalar, PacketType, true, false> {  // i.e. complex
  static void run() {
    packetmath<Scalar, PacketType>();
    packetmath_scatter_gather<Scalar, PacketType>();
    packetmath_complex<Scalar, PacketType>();
  }
};

}  // namespace test
}  // namespace Eigen

// SimdInstructionSetsInUse() must name a backend exactly when Eigen vectorizes.
static void simd_instruction_sets_in_use() {
  const std::string isa = SimdInstructionSetsInUse();
#ifdef EIGEN_VECTORIZE
  VERIFY(isa != "None");
#else
  VERIFY_IS_EQUAL(isa, std::string("None"));
#endif
}

EIGEN_DECLARE_TEST(packetmath) {
  CALL_SUBTEST_14(simd_instruction_sets_in_use());
  g_first_pass = true;
  for (int i = 0; i < g_repeat; i++) {
    CALL_SUBTEST_1(test::runner<float>::run());
    CALL_SUBTEST_2(test::runner<double>::run());
    CALL_SUBTEST_3(test::runner<int8_t>::run());
    CALL_SUBTEST_4(test::runner<uint8_t>::run());
    CALL_SUBTEST_5(test::runner<int16_t>::run());
    CALL_SUBTEST_6(test::runner<uint16_t>::run());
    CALL_SUBTEST_6(packetmath_unsigned_short());
    CALL_SUBTEST_7(test::runner<int32_t>::run());
    CALL_SUBTEST_8(test::runner<uint32_t>::run());
    CALL_SUBTEST_9(test::runner<int64_t>::run());
    CALL_SUBTEST_10(test::runner<uint64_t>::run());
    CALL_SUBTEST_11(test::runner<std::complex<float>>::run());
    CALL_SUBTEST_12(test::runner<std::complex<double>>::run());
    CALL_SUBTEST_13(test::runner<half>::run());
    CALL_SUBTEST_14((packetmath<bool, internal::packet_traits<bool>::type>()));
    CALL_SUBTEST_14((packetmath_scatter_gather<bool, internal::packet_traits<bool>::type>()));
#if defined(EIGEN_VECTORIZE_SSE2)
    CALL_SUBTEST_14(packetmath_packet16b_reductions());
    CALL_SUBTEST_14(packetmath_packet16b_select());
#endif
    CALL_SUBTEST_15(test::runner<bfloat16>::run());
    g_first_pass = false;
  }

  CALL_SUBTEST_15(packetmath_bfloat16_abs_array());
  CALL_SUBTEST_15({
    ScopedFlushToZero flush_to_zero;
    packetmath_bfloat16_abs_array();
  });

  CALL_SUBTEST_1(packetmath_binary_sign_subnormals<float>());
  CALL_SUBTEST_2(packetmath_binary_sign_subnormals<double>());
  CALL_SUBTEST_1(packetmath_with_flushed_inputs(packetmath_binary_sign_subnormals<float>));
  CALL_SUBTEST_2(packetmath_with_flushed_inputs(packetmath_binary_sign_subnormals<double>));
#if defined(EIGEN_VECTORIZE_AVX2)
  CALL_SUBTEST_9(packetmath_cast_double_int64_edges());
#endif
#if EIGEN_ARCH_i386_OR_x86_64
  CALL_SUBTEST_1(packetmath_with_flushed_inputs(packetmath_sqrt_flushed_subnormals<float>));
  CALL_SUBTEST_2(packetmath_with_flushed_inputs(packetmath_sqrt_flushed_subnormals<double>));
#endif

#if defined(EIGEN_VECTORIZE_AVX) || defined(EIGEN_VECTORIZE_AVX512) || defined(EIGEN_VECTORIZE_NEON) || \
    defined(EIGEN_VECTORIZE_ALTIVEC) || defined(EIGEN_VECTORIZE_VSX)
  CALL_SUBTEST_15(packetmath_bfloat16_sign_bits());
  CALL_SUBTEST_15(packetmath_with_flushed_inputs(packetmath_bfloat16_sign_bits));
#endif

#if defined(EIGEN_VECTORIZE_ALTIVEC) || defined(EIGEN_VECTORIZE_VSX)
  CALL_SUBTEST_15(packetmath_bfloat16_to_unsigned_short_cast());
#endif

#if defined(EIGEN_VECTORIZE_AVX) || defined(EIGEN_VECTORIZE_AVX512) || defined(EIGEN_VECTORIZE_NEON) || \
    defined(EIGEN_VECTORIZE_SME) || defined(EIGEN_VECTORIZE_RVV10BF16)
  using Bf16Packet = internal::packet_traits<bfloat16>::type;
  using Bf16HalfPacket = internal::packet_traits<bfloat16>::half;
  CALL_SUBTEST_15(packetmath_bfloat16_arithmetic_rounding<Bf16Packet>());
  CALL_SUBTEST_15(packetmath_bfloat16_arithmetic_rounding<Bf16HalfPacket>());
#endif

#if defined(EIGEN_VECTORIZE_AVX) || defined(EIGEN_VECTORIZE_AVX512) || defined(EIGEN_VECTORIZE_NEON) || \
    defined(EIGEN_VECTORIZE_SME)
  // 32-bit ARM NEON flushes subnormals whatever FPSCR says.
  CALL_SUBTEST_15(packetmath_bfloat16_sqrt_exhaustive<Bf16Packet>(EIGEN_ARCH_ARM != 0));
  CALL_SUBTEST_15(packetmath_bfloat16_sqrt_exhaustive<Bf16HalfPacket>(EIGEN_ARCH_ARM != 0));
  CALL_SUBTEST_15(packetmath_bfloat16_sqrt_exhaustive_flushed<Bf16Packet>());
  CALL_SUBTEST_15(packetmath_bfloat16_sqrt_exhaustive_flushed<Bf16HalfPacket>());
#endif

#if defined(EIGEN_VECTORIZE_RVV10)
  CALL_SUBTEST_1((packetmath_redux_infinities<float, internal::Packet1Xf>()));
  CALL_SUBTEST_1((packetmath_redux_infinities<float, internal::Packet2Xf>()));
  CALL_SUBTEST_1((packetmath_redux_infinities<float, internal::Packet4Xf>()));
  CALL_SUBTEST_2((packetmath_redux_infinities<double, internal::Packet1Xd>()));
  CALL_SUBTEST_2((packetmath_redux_infinities<double, internal::Packet2Xd>()));
  CALL_SUBTEST_2((packetmath_redux_infinities<double, internal::Packet4Xd>()));
#endif

#if defined(EIGEN_VECTORIZE_RVV10FP16)
  CALL_SUBTEST_13((packetmath_redux_infinities<half, internal::Packet1Xh>()));
  CALL_SUBTEST_13((packetmath_redux_infinities<half, internal::Packet2Xh>()));
#endif
}
