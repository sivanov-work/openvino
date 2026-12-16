// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "shared_weights_types.hpp"

namespace ov {
class Any;
class Model;
namespace intel_npu {
namespace transformations {

/**
 * @brief Parses the shared weight property into the list of shared device contexts.
 *
 * @param shared_weight_property A string listing the devices that share the weights, e.g. "NPU,GPU".
 * @return The shared device contexts; empty if the property is empty.
 */
std::vector<std::string> parse_shared_device_contexts(const ov::Any& shared_weight_property);

/**
 * @brief Assigns shareable model constants to shared weight sources when the property is configured.
 *
 * An empty property leaves the model unchanged and returns an empty result. Otherwise, the property must contain
 * a string describing the shared device contexts.
 * @param model Model whose constants may be moved to shared sources.
 * @param shared_weight_property Property describing the shared device contexts; an empty property disables sharing.
 * @return The allocated shared source buffers and a context registering their constants.
 */
SharedWeightsResult assign_shared_weight_to_model_if_possible(const std::shared_ptr<ov::Model>& model,
                                                              const ov::Any& shared_weight_property);

}  // namespace transformations
}  // namespace intel_npu
}  // namespace ov
