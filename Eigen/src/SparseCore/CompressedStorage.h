// This file is part of Eigen, a lightweight C++ template library
// for linear algebra.
//
// Copyright (C) 2008-2014 Gael Guennebaud <gael.guennebaud@inria.fr>
//
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
// SPDX-License-Identifier: MPL-2.0

#ifndef EIGEN_COMPRESSED_STORAGE_H
#define EIGEN_COMPRESSED_STORAGE_H

// IWYU pragma: private
#include "./InternalHeaderCheck.h"

namespace Eigen {

namespace internal {

/** \internal
 * Stores a sparse set of values as a list of values and a list of indices.
 *
 */
template <typename Scalar_, typename StorageIndex_>
class CompressedStorage {
 public:
  using Scalar = Scalar_;
  using StorageIndex = StorageIndex_;

  CompressedStorage() = default;

  explicit CompressedStorage(Index size) : CompressedStorage() { resize(size); }

  // Delegating makes the object complete before the body runs, so the destructor frees a partial allocation if the
  // assignment throws.
  CompressedStorage(const CompressedStorage& other) : CompressedStorage() { *this = other; }

  CompressedStorage& operator=(const CompressedStorage& other) {
    if (this == &other) return *this;
    resize(other.size());
    if (other.size() > 0) {
      internal::smart_copy(other.m_values, other.m_values + m_size, m_values);
      internal::smart_copy(other.m_indices, other.m_indices + m_size, m_indices);
    }
    return *this;
  }

  void swap(CompressedStorage& other) {
    std::swap(m_values, other.m_values);
    std::swap(m_indices, other.m_indices);
    std::swap(m_size, other.m_size);
    std::swap(m_allocatedSize, other.m_allocatedSize);
  }

  ~CompressedStorage() {
    conditional_aligned_delete_auto<Scalar, true>(m_values, m_allocatedSize);
    conditional_aligned_delete_auto<StorageIndex, true>(m_indices, m_allocatedSize);
  }

  void reserve(Index size) {
    if (size > NumTraits<Index>::highest() - m_size) internal::throw_std_bad_alloc();
    Index newAllocatedSize = m_size + size;
    if (newAllocatedSize > m_allocatedSize) reallocate(newAllocatedSize);
  }

  void squeeze() {
    if (m_allocatedSize > m_size) reallocate(m_size);
  }

  void resize(Index size, double reserveSizeFactor = 0) {
    if (m_allocatedSize < size) {
      // Avoid underflow on the std::min<Index> call by choosing the smaller index type.
      using SmallerIndexType = std::conditional_t<static_cast<size_t>((std::numeric_limits<Index>::max)()) <
                                                      static_cast<size_t>((std::numeric_limits<StorageIndex>::max)()),
                                                  Index, StorageIndex>;
      Index realloc_size =
          (std::min<Index>)(NumTraits<SmallerIndexType>::highest(), size + Index(reserveSizeFactor * double(size)));
      if (realloc_size < size) internal::throw_std_bad_alloc();
      reallocate(realloc_size);
    }
    m_size = size;
  }

  void append(const Scalar& v, Index i) {
    Index id = m_size;
    resize(m_size + 1, 1);
    m_values[id] = v;
    m_indices[id] = internal::convert_index<StorageIndex>(i);
  }

  inline Index size() const { return m_size; }
  inline Index allocatedSize() const { return m_allocatedSize; }
  inline void clear() { m_size = 0; }

  const Scalar* valuePtr() const { return m_values; }
  Scalar* valuePtr() { return m_values; }
  const StorageIndex* indexPtr() const { return m_indices; }
  StorageIndex* indexPtr() { return m_indices; }

  inline Scalar& value(Index i) {
    eigen_internal_assert(m_values != 0);
    return m_values[i];
  }
  inline const Scalar& value(Index i) const {
    eigen_internal_assert(m_values != 0);
    return m_values[i];
  }

  inline StorageIndex& index(Index i) {
    eigen_internal_assert(m_indices != 0);
    return m_indices[i];
  }
  inline const StorageIndex& index(Index i) const {
    eigen_internal_assert(m_indices != 0);
    return m_indices[i];
  }

  /** \returns the largest \c k such that for all \c j in [0,k) index[\c j]\<\a key */
  inline Index searchLowerIndex(Index key) const { return searchLowerIndex(0, m_size, key); }

  /** \returns the largest \c k in [start,end) such that for all \c j in [start,k) index[\c j]\<\a key */
  inline Index searchLowerIndex(Index start, Index end, Index key) const {
    return static_cast<Index>(std::distance(m_indices, std::lower_bound(m_indices + start, m_indices + end, key)));
  }

  /** \returns the stored value at index \a key
   * If the value does not exist, then the value \a defaultValue is returned without any insertion. */
  inline Scalar at(Index key, const Scalar& defaultValue = Scalar(0)) const {
    if (m_size == 0)
      return defaultValue;
    else if (key == m_indices[m_size - 1])
      return m_values[m_size - 1];
    // ^^  optimization: let's first check if it is the last coefficient
    // (very common in high level algorithms)
    const Index id = searchLowerIndex(0, m_size - 1, key);
    return ((id < m_size) && (m_indices[id] == key)) ? m_values[id] : defaultValue;
  }

  /** Like at(), but the search is performed in the range [start,end) */
  inline Scalar atInRange(Index start, Index end, Index key, const Scalar& defaultValue = Scalar(0)) const {
    if (start >= end)
      return defaultValue;
    else if (end > start && key == m_indices[end - 1])
      return m_values[end - 1];
    // ^^  optimization: let's first check if it is the last coefficient
    // (very common in high level algorithms)
    const Index id = searchLowerIndex(start, end - 1, key);
    return ((id < end) && (m_indices[id] == key)) ? m_values[id] : defaultValue;
  }

  /** \returns a reference to the value at index \a key
   * If the value does not exist, then the value \a defaultValue is inserted
   * such that the keys are sorted. */
  inline Scalar& atWithInsertion(Index key, const Scalar& defaultValue = Scalar(0)) {
    Index id = searchLowerIndex(0, m_size, key);
    if (id >= m_size || m_indices[id] != key) {
      if (m_allocatedSize < m_size + 1) {
        Index newAllocatedSize = 2 * (m_size + 1);
        reallocate(newAllocatedSize);
      }
      if (m_size > id) {
        internal::move_or_copy_backward(m_values + id, m_values + m_size, m_values + m_size + 1);
        std::move_backward(m_indices + id, m_indices + m_size, m_indices + m_size + 1);
      }
      m_size++;
      m_indices[id] = internal::convert_index<StorageIndex>(key);
      m_values[id] = defaultValue;
    }
    return m_values[id];
  }

 protected:
  inline void reallocate(Index size) {
#ifdef EIGEN_SPARSE_COMPRESSED_STORAGE_REALLOCATE_PLUGIN
    EIGEN_SPARSE_COMPRESSED_STORAGE_REALLOCATE_PLUGIN
#endif
    eigen_internal_assert(size != m_allocatedSize);
    EIGEN_IF_CONSTEXPR (!NumTraits<Scalar>::RequireInitialization && !NumTraits<StorageIndex>::RequireInitialization &&
                        std::is_trivially_copyable<Scalar>::value && std::is_trivially_copyable<StorageIndex>::value) {
      const Index old_capacity = m_allocatedSize;
      m_values = conditional_aligned_realloc_new_auto<Scalar, true>(m_values, size, old_capacity);
      EIGEN_TRY { m_indices = conditional_aligned_realloc_new_auto<StorageIndex, true>(m_indices, size, old_capacity); }
      EIGEN_CATCH(...) {
        // The value buffer may have shrunk; never advertise more capacity than either buffer holds.
        m_allocatedSize = (std::min)(old_capacity, size);
        EIGEN_THROW;
      }
      m_allocatedSize = size;
      return;
    }
    // Prepare indices first: once values have moved, no allocation may throw before committing the capacity.
    StorageIndex* new_indices = conditional_aligned_new_auto<StorageIndex, true>(size);
    EIGEN_TRY {
      const Index copy_size = (std::min)(m_size, size);
      if (copy_size > 0) internal::smart_copy(m_indices, m_indices + copy_size, new_indices);
      EIGEN_IF_CONSTEXPR (NumTraits<Scalar>::RequireInitialization) {
        // Every slot of the old buffer holds a constructed Scalar, and every slot of the new one must.
        m_values = conditional_aligned_realloc_new_auto<Scalar, true>(m_values, size, m_allocatedSize);
      } else {
        // Slots past m_size hold no entry and may be uninitialized, so only the stored entries are relocated.
        Scalar* new_values = conditional_aligned_new_auto<Scalar, true>(size);
        EIGEN_TRY { move_construct_elements_of_array(new_values, m_values, static_cast<std::size_t>(copy_size)); }
        EIGEN_CATCH(...) {
          conditional_aligned_delete_auto<Scalar, true>(new_values, size);
          EIGEN_THROW;
        }
        conditional_aligned_delete_auto<Scalar, true>(m_values, m_allocatedSize);
        m_values = new_values;
      }
    }
    EIGEN_CATCH(...) {
      conditional_aligned_delete_auto<StorageIndex, true>(new_indices, size);
      EIGEN_THROW;
    }
    conditional_aligned_delete_auto<StorageIndex, true>(m_indices, m_allocatedSize);
    m_indices = new_indices;
    m_allocatedSize = size;
  }

 protected:
  Scalar* m_values = nullptr;
  StorageIndex* m_indices = nullptr;
  Index m_size = 0;
  Index m_allocatedSize = 0;
};

}  // end namespace internal

}  // end namespace Eigen

#endif  // EIGEN_COMPRESSED_STORAGE_H
