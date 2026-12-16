// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "shared_weights_types.hpp"

namespace ov {
namespace intel_npu {
namespace transformations {

/**
 * @brief Collects model constants eligible for sharing and replaces them with constants backed by shared sources.
 *
 * Constants smaller than the system page size, larger than the configured per-source limit (if any), or requiring
 * conversion for a configured device context are not shared. Without a per-source limit each constant is placed
 * into its own source.
 */
class SharedWeightsAssigner {
public:
    /// Configuration used when selecting and creating shared weight sources.
    struct Options {
        /// Device contexts whose data type requirements are considered when selecting constants.
        std::vector<std::string> shared_device_contexts;
        /// Maximum aligned size, in bytes, of one shared source buffer.
        /// When empty (default), every constant gets its own source whose size is the page-aligned size of the
        /// constant, so the constant offset within its source is always 0. Set an explicit value to pack several
        /// constants into one source; use std::numeric_limits<size_t>::max() to put all eligible constants of the
        /// model into a single source.
        std::optional<size_t> single_weight_shared_source_size_max;
        /// Whether to copy the weightless-cache runtime attribute to replacement constants.
        bool preserve_weightless_cache_attr = true;
        /// Generates source IDs for newly allocated shared source buffers.
        std::function<ov::weight_sharing::DataID()> source_id_generator;
    };

    /// Counts and byte totals describing collection and partitioning results.
    struct Statistic {
        /// Number of eligible constants in each shared source.
        std::vector<size_t> partition_constant_counts;
        /// Number of constants selected for sharing.
        size_t collected_constants_count = 0;
        /// Number of model constants rejected for sharing.
        size_t constant_cannot_be_shared_count = 0;
        /// Total aligned size, in bytes, of the constants in shared sources.
        size_t total_shared_constant_bytes = 0;
        /// Sum of original constant data sizes represented by shared constants.
        size_t total_non_shared_constant_bytes_released = 0;

        /// Sets the counts recorded during constant collection.
        /// @param collected_constants_count Number of constants selected for sharing.
        /// @param constant_cannot_be_shared_count Number of constants rejected for sharing.
        void set_collection_statistics(size_t collected_constants_count, size_t constant_cannot_be_shared_count);

        /// Computes per-partition counts and byte totals.
        /// @param partitioned_constants Constants grouped by shared source.
        /// @param alignment Alignment in bytes used for each constant in a source.
        void set_partition_statistics(const PartitionedConstants& partitioned_constants, size_t alignment);

        /// Formats the recorded statistics as a string.
        /// @return A human-readable representation of the statistics.
        std::string to_string() const;
    };

    /// Collection statistics and the constants grouped for sharing.
    struct CollectResult {
        Statistic statistic;
        PartitionedConstants partitioned_constants;
    };

    /// Creates an assigner with the supplied configuration.
    /// @param options Device compatibility, source sizing, and attribute-preservation options.
    explicit SharedWeightsAssigner(Options options);

    /// Selects constants eligible for sharing and groups them within the configured source-size limit.
    /// @param model Model whose constants are inspected.
    /// @return Collection statistics and the resulting constant partitions.
    CollectResult collect_and_partition(const std::shared_ptr<ov::Model>& model);

    /// Replaces each partition's constants in the model with constants backed by a shared source buffer.
    /// Takes ownership of @p partitioned_constants: the caller's container is empty after the call.
    /// The constants must come from collect_and_partition() on the same model, which must not have been modified
    /// in between.
    /// @param partitioned_constants Constants grouped by shared source, typically from collect_and_partition().
    /// @return Each allocated source buffer paired with the replacement constants backed by it.
    SharedSourcesWithConstants mutate_model_with_constant_sharing(PartitionedConstants&& partitioned_constants);

    /// Finds an already existing shared source that holds the data of a constant at offset 0.
    /// Returns nullptr to keep the constant as is.
    using ExistingSourceFinder = std::function<std::shared_ptr<ov::AlignedBuffer>(const ov::op::v0::Constant&)>;

    /// Replaces each constant for which @p find_source returns a source with a constant viewing that source:
    /// unlike mutate_model_with_constant_sharing(), nothing is allocated and nothing is copied. Use it when the
    /// shared memory has been created by someone else (e.g. a weights bank), so that another device can import the
    /// very same memory.
    /// A returned source must have a descriptor with a valid source ID, and it must hold the constant's data, at
    /// offset 0: it serves one constant only, so every partition must hold one constant (default Options).
    /// The source replaces the original: the original is released (unless other holders remain) and hinted to be
    /// evicted, so that mmap-backed data stops occupying memory even while another holder keeps it mapped.
    /// Takes ownership of @p partitioned_constants, as mutate_model_with_constant_sharing() does.
    /// @param partitioned_constants Constants grouped by shared source, typically from collect_and_partition().
    /// @param find_source Finds the existing source of a constant.
    /// @return Each existing source paired with the replacement constants viewing it. Constants that were not
    /// replaced are not listed.
    SharedSourcesWithConstants rebind_constants_to_existing_sources(PartitionedConstants&& partitioned_constants,
                                                                    const ExistingSourceFinder& find_source);

    /// Whether a constant is eligible for sharing: at least one page, a trivially copyable element type, within the
    /// per-source limit (if any) and usable without conversion by every configured device context.
    bool constant_can_be_shared(const ov::op::v0::Constant& constant) const;

private:
    // Replaces @p constant in its model with a constant viewing @p source at @p offset (no data copy). The view
    // carries a descriptor with the source ID and the offset, which is the constant ID.
    SharedConstant replace_with_shared_constant(const SharedConstant& constant,
                                                const std::shared_ptr<ov::AlignedBuffer>& source,
                                                size_t offset) const;

    std::tuple<std::vector<SharedConstant>, size_t> collect_weights_to_share(
        const std::shared_ptr<ov::Model>& model) const;

    PartitionedConstants partition_constants_by_size(std::vector<SharedConstant>&& constants) const;

    std::shared_ptr<ov::AlignedBuffer> make_shared_source(const std::vector<SharedConstant>& partition) const;

    size_t get_constant_aligned_size(const ov::op::v0::Constant& constant) const;

    Options m_options;
    size_t m_min_relocate_bytes = 0;
};

}  // namespace transformations
}  // namespace intel_npu
}  // namespace ov
