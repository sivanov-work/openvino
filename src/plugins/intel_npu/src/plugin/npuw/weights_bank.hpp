// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "lazy_tensor.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/tensor.hpp"
#include "orc.hpp"
#include "orc/schema_npuw.hpp"
#include "weight_sharing_context_adapter.hpp"

namespace ov {
namespace npuw {
namespace weights {
class Bank;
}  // namespace weights
namespace orc {
void serialize(ov::npuw::orc::Stream& stream, ov::npuw::weights::Bank& var);
}  // namespace orc
}  // namespace npuw
}  // namespace ov

namespace ov {
namespace npuw {
// Forward declaration
class LLMCompiledModel;
class CompiledModel;
namespace weights {

class Bank : public WeightSharingContextAccessor {
public:
    static constexpr ov::npuw::orc::TypeId kOrcType =
        static_cast<ov::npuw::orc::TypeId>(ov::npuw::orc::schema_npuw::WeightsBank::ID);
    // Version 0 is the frozen baseline on the wire. Any further layout changes
    // must be introduced through a new versioned payload rather than by mutating v0.
    static constexpr ov::npuw::orc::Version kOrcVersion = 0u;

    Bank(const std::shared_ptr<const ov::ICore>& core,
         const std::string& alloc_device,
         const std::string& bank_name,
         std::shared_ptr<ov::weight_sharing::Context> weight_sharing_context = nullptr);

    // Register LazyTensor in a bank if it's not there. Returns LazyTensor's unique id.
    int64_t registerLT(const LazyTensor& tensor, const std::string& device, ov::AnyMap params = {});

    // Get registered, allocated and evaluated tensor on a specified device
    ov::Tensor get(int64_t uid, const std::string& device);

    // Evaluate and allocate all LazyTensors in the bank
    void evaluate_and_allocate();

    // Evaluate and allocate only the unmodified weights: the pure `Const` LazyTensors not evaluated yet.
    // Run before the compilation of the models reading them, so that share_unmodified_weights() can rebind those
    // models to the bank's memory before a device consumes their constants. The rest is left to
    // evaluate_and_allocate().
    // The LazyTensors are not detached: the same constant may also be the input of a transformation evaluated
    // later (LazyTensor copies share their state). Their owner must detach them once all is evaluated.
    void evaluate_and_allocate_unmodified();

    bool is_remote(int64_t uid) const;

    std::string get_name() const;

    // Result of share_unmodified_weights()
    struct SharedWeightsRebind {
        // Context to pass to the consumer (e.g. GPU) through ov::internal::model_sharing_context.
        // Holds the sources weakly in m_cache_sources, the rebound constants hold them strongly.
        std::shared_ptr<ov::weight_sharing::Context> context;
        std::size_t eligible_constants = 0;  // constants of the model eligible for sharing
        std::size_t rebound_constants = 0;   // eligible constants rebound to the bank's sources
        std::size_t rebound_bytes = 0;
    };

    // Rebinds every Constant of `model` that the bank keeps unmodified (a pure `Const` LazyTensor that is already
    // evaluated) to the bank's own page-aligned shared source, so that another device can import the very same
    // memory instead of allocating its own copy. Eligibility and the graph replacement are those of
    // ov::intel_npu::transformations::SharedWeightsAssigner: `shared_device_contexts` (e.g. {"NPU", "GPU"}) excludes
    // the element types a listed device would convert anyway. Weights the bank transforms, weights not yet
    // evaluated and write-combined device weights are left untouched. The model is mutated in place: pass a clone
    // (clones share the constant buffers, so matching by data pointer still works) if the original must stay intact.
    // `only_uids` restricts the rebind to the weights the caller registered: a bank shared with models compiled
    // earlier may hold weights whose constants are freed, and whose data pointers may have been reused since.
    SharedWeightsRebind share_unmodified_weights(const std::shared_ptr<ov::Model>& model,
                                                 const std::vector<std::string>& shared_device_contexts = {},
                                                 const std::optional<std::unordered_set<int64_t>>& only_uids = {});

    struct Statistics {
        std::string to_string() const;
        std::unordered_map<std::string, std::size_t> values;
    };

private:
    friend class ov::npuw::LLMCompiledModel;
    friend class ov::npuw::CompiledModel;
    friend void ov::npuw::orc::serialize(ov::npuw::orc::Stream& stream, ov::npuw::weights::Bank& var);

    struct StoredTensor {
        LazyTensor lt;
        ov::Tensor tensor;
        std::optional<ov::AnyMap> params;
        bool is_evaluated() const;
    };
    // Bank for specified device and their allocated memory
    struct DeviceBank {
        std::unordered_map<int64_t, StoredTensor> storage;
        std::unordered_map<LazyTensor, int64_t, LazyTensor::Hash> registered_tensors;
    };
    std::unordered_map<std::string, DeviceBank> m_device_banks;

    void evaluate_cpu(DeviceBank& device_bank, const std::vector<LazyTensor>& to_process, bool detach);
    void evaluate_and_allocate_on_device(DeviceBank& device_bank,
                                         const std::vector<LazyTensor>& to_process,
                                         const std::string& device,
                                         bool detach);

    void serialize(ov::npuw::orc::Stream& stream);
    void deserialize(ov::npuw::orc::Stream& stream);
    void deserialize_without_weight_context_impl(ov::npuw::orc::Stream& stream);
    void read_and_add_tensor(ov::npuw::orc::Stream& stream, int64_t uid, const std::string& device);

    mutable std::mutex m_mutex;
    std::mutex m_weight_sharing_mutex;
    std::shared_ptr<const ov::ICore> m_core = nullptr;
    std::string m_alloc_device;
    int64_t uid_count = 0;
    std::string m_bank_name;
    std::unordered_map<std::string, Statistics> m_statistics;
};

std::shared_ptr<Bank> bank(const std::string& bank_name,
                           const std::shared_ptr<const ov::ICore>& core,
                           const std::string& alloc_device,
                           std::shared_ptr<ov::weight_sharing::Context> weight_shared_context = nullptr);

}  // namespace weights
}  // namespace npuw
}  // namespace ov
