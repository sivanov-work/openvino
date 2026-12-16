// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "openvino/core/any.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/mmap_object.hpp"
#include "shared_weights_assigner.hpp"
#include "shared_weights_context_extractor.hpp"
#include "shared_weights_producer.hpp"

namespace {

using SharedConstant = ov::intel_npu::transformations::SharedConstant;
using PartitionedConstants = ov::intel_npu::transformations::PartitionedConstants;
using SharedSourcesWithConstants = ov::intel_npu::transformations::SharedSourcesWithConstants;

std::shared_ptr<ov::Model> make_test_model(
    size_t element_count,
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>>& by_name) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{element_count});

    std::vector<uint8_t> data_a(element_count, 1);
    std::vector<uint8_t> data_b(element_count, 2);
    std::vector<uint8_t> data_c(element_count, 3);

    auto c1 = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{element_count}, data_a);
    auto c2 = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{element_count}, data_b);
    auto c3 = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{element_count}, data_c);

    c1->set_friendly_name("c1");
    c2->set_friendly_name("c2");
    c3->set_friendly_name("c3");

    by_name["c1"] = c1;
    by_name["c2"] = c2;
    by_name["c3"] = c3;

    auto add1 = std::make_shared<ov::op::v1::Add>(input, c1);
    auto add2 = std::make_shared<ov::op::v1::Add>(add1, c2);
    auto mul = std::make_shared<ov::op::v1::Multiply>(add2, c3);

    auto result = std::make_shared<ov::op::v0::Result>(mul);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input});
}

std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> collect_named_constants(
    const std::shared_ptr<ov::Model>& model) {
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> result;
    for (const auto& op : model->get_ops()) {
        auto constant = std::dynamic_pointer_cast<ov::op::v0::Constant>(op);
        if (!constant) {
            continue;
        }
        result[constant->get_friendly_name()] = constant;
    }
    return result;
}

ov::intel_npu::transformations::SharedWeightsAssigner::Options make_options(
    std::optional<size_t> max_source_size = std::nullopt) {
    ov::intel_npu::transformations::SharedWeightsAssigner::Options options;
    options.single_weight_shared_source_size_max = max_source_size;
    options.preserve_weightless_cache_attr = true;
    options.source_id_generator = [id = static_cast<ov::weight_sharing::DataID>(100)]() mutable {
        return id++;
    };
    return options;
}

TEST(SharedWeightsAssignerTest, OptionsDefaultToNoSharedSourceSizeLimit) {
    const ov::intel_npu::transformations::SharedWeightsAssigner::Options options{};
    EXPECT_FALSE(options.single_weight_shared_source_size_max.has_value());
}

TEST(SharedWeightsAssignerTest, EmptySourceSizeLimitUsesOneSourcePerConstant) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    const size_t model_constants_count = original_by_name.size();

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);

    ASSERT_EQ(collect_result.partitioned_constants.size(), model_constants_count);
    ASSERT_EQ(collect_result.statistic.partition_constant_counts.size(), model_constants_count);
    for (const auto count : collect_result.statistic.partition_constant_counts) {
        EXPECT_EQ(count, 1u);
    }

    auto shared_sources_with_constants =
        assigner.mutate_model_with_constant_sharing(std::move(collect_result.partitioned_constants));
    ASSERT_EQ(shared_sources_with_constants.size(), model_constants_count);
    for (const auto& [source, constants] : shared_sources_with_constants) {
        EXPECT_EQ(source->size(), page_size);
        ASSERT_EQ(constants.size(), 1u);
        // Single constant per source: its offset (constant ID) is always 0.
        EXPECT_EQ(constants.front()->get_data_ptr(), source->data_as<char>());
        EXPECT_EQ(ov::weight_sharing::Extension::get_constant_source_buffer(*constants.front()), source);
    }
}

TEST(SharedWeightsAssignerTest, EmptySourceSizeLimitSharesLargeConstants) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    // A constant bigger than any small explicit limit is still shared when no limit is set.
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size * 4, original_by_name);

    ov::intel_npu::transformations::SharedWeightsAssigner limited(make_options(page_size));
    EXPECT_EQ(limited.collect_and_partition(model).statistic.constant_cannot_be_shared_count, original_by_name.size());

    ov::intel_npu::transformations::SharedWeightsAssigner unlimited(make_options());
    auto result = unlimited.collect_and_partition(model);
    EXPECT_EQ(result.statistic.constant_cannot_be_shared_count, 0u);
    EXPECT_EQ(result.partitioned_constants.size(), original_by_name.size());
}

TEST(SharedWeightsAssignerTest, ExplicitMaxLimitPacksAllConstantsIntoOneSource) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options(std::numeric_limits<size_t>::max()));
    auto collect_result = assigner.collect_and_partition(model);
    ASSERT_EQ(collect_result.partitioned_constants.size(), 1u);
    EXPECT_EQ(collect_result.partitioned_constants.front().size(), original_by_name.size());
}

TEST(SharedWeightsAssignerTest, ZeroSourceSizeLimitIsRejected) {
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(static_cast<size_t>(ov::util::get_system_page_size()), original_by_name);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options(0));
    EXPECT_THROW(assigner.collect_and_partition(model), ov::Exception);
}

TEST(SharedWeightsAssignerTest, OriginalConstantsAreReleasedAfterMutation) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    std::vector<std::weak_ptr<ov::op::v0::Constant>> originals;
    for (const auto& [name, constant] : original_by_name) {
        originals.push_back(constant);
    }
    original_by_name.clear();

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);
    auto shared_sources_with_constants =
        assigner.mutate_model_with_constant_sharing(std::move(collect_result.partitioned_constants));

    EXPECT_TRUE(collect_result.partitioned_constants.empty());
    for (const auto& original : originals) {
        EXPECT_TRUE(original.expired());
    }
}

TEST(SharedWeightsAssignerTest, CollectAndPartitionProvidesStatsWithoutMutation) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    const size_t model_constants_count = original_by_name.size();

    size_t expected_constant_partition_count = (model_constants_count - 1);
    ov::intel_npu::transformations::SharedWeightsAssigner assigner(
        make_options(expected_constant_partition_count * page_size));
    auto collect_result = assigner.collect_and_partition(model);

    ASSERT_EQ(collect_result.statistic.collected_constants_count, model_constants_count);
    ASSERT_EQ(collect_result.statistic.partition_constant_counts.size(), expected_constant_partition_count);
    ASSERT_EQ(collect_result.statistic.partition_constant_counts[0], (model_constants_count - 1));
    ASSERT_EQ(collect_result.statistic.partition_constant_counts[1], 1u);
    ASSERT_EQ(collect_result.statistic.constant_cannot_be_shared_count, 0u);
    ASSERT_EQ(collect_result.statistic.total_shared_constant_bytes, model_constants_count * page_size);
    ASSERT_EQ(collect_result.statistic.total_non_shared_constant_bytes_released, model_constants_count * page_size);

    auto current_by_name = collect_named_constants(model);
    ASSERT_EQ(current_by_name.size(), model_constants_count);
    for (auto& [name, constant] : current_by_name) {
        ASSERT_EQ(constant.get(), original_by_name.at(name).get());
    }
}

TEST(SharedWeightsAssignerTest, MutateModelWithConstantSharingReturnsExpectedBuffers) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());

    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    const size_t model_constants_count = original_by_name.size();

    const size_t expected_constant_partition_count = model_constants_count - 1;
    ov::intel_npu::transformations::SharedWeightsAssigner assigner(
        make_options(expected_constant_partition_count * page_size));
    auto collect_result = assigner.collect_and_partition(model);
    auto shared_sources_with_constants =
        assigner.mutate_model_with_constant_sharing(std::move(collect_result.partitioned_constants));

    ASSERT_EQ(shared_sources_with_constants.size(), expected_constant_partition_count);
    EXPECT_EQ(shared_sources_with_constants[0].first->size(), (model_constants_count - 1) * page_size);
    EXPECT_EQ(shared_sources_with_constants[1].first->size(), page_size);
    EXPECT_EQ(shared_sources_with_constants[0].second.size(), model_constants_count - 1);
    EXPECT_EQ(shared_sources_with_constants[1].second.size(), 1u);

    // All returned constants should point inside their partition buffer ranges.
    for (const auto& [source, shared_constants] : shared_sources_with_constants) {
        const auto source_begin = reinterpret_cast<uintptr_t>(source->data_as<char>());
        const auto source_end = source_begin + source->size();
        for (const auto& shared_constant : shared_constants) {
            const auto data_begin = reinterpret_cast<uintptr_t>(shared_constant->get_data_ptr());
            const auto data_end = data_begin + shared_constant->get_byte_size();
            EXPECT_GE(data_begin, source_begin);
            EXPECT_LE(data_end, source_end);
        }
    }

    auto mutated_by_name = collect_named_constants(model);
    ASSERT_EQ(mutated_by_name.size(), model_constants_count);
    for (auto& [name, constant] : mutated_by_name) {
        ASSERT_NE(constant.get(), original_by_name.at(name).get());
    }

    auto model_context =
        ov::intel_npu::transformations::SharedWeightsContextExtractor::extract_weight_sharing_context(model);
    ASSERT_EQ(model_context->m_runtime_sources.size(), expected_constant_partition_count);
    EXPECT_TRUE(model_context->m_cache_sources.empty());
    size_t model_context_constant_count = 0;
    for (const auto& registry_entry : model_context->m_weight_registry) {
        model_context_constant_count += registry_entry.second.size();
    }
    EXPECT_EQ(model_context_constant_count, model_constants_count);

    auto shared_sources_context =
        ov::intel_npu::transformations::SharedWeightsContextExtractor::extract_weight_sharing_context(
            shared_sources_with_constants);
    ASSERT_EQ(shared_sources_context->m_runtime_sources.size(), expected_constant_partition_count);
    EXPECT_TRUE(shared_sources_context->m_cache_sources.empty());
    size_t shared_sources_constant_count = 0;
    for (const auto& registry_entry : shared_sources_context->m_weight_registry) {
        shared_sources_constant_count += registry_entry.second.size();
    }
    EXPECT_EQ(shared_sources_constant_count, model_constants_count);
}

TEST(SharedWeightsAssignerTest, StringConstantsAreNotShared) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    // Enough strings for the constant's byte size to reach a full page, so only the type can reject it.
    const size_t string_count = page_size / sizeof(std::string) + 1;
    auto string_constant = ov::op::v0::Constant::create(ov::element::string,
                                                        ov::Shape{string_count},
                                                        std::vector<std::string>(string_count, "text"));
    auto result = std::make_shared<ov::op::v0::Result>(string_constant);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{});

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options(std::numeric_limits<size_t>::max()));
    auto collect_result = assigner.collect_and_partition(model);

    EXPECT_EQ(collect_result.statistic.collected_constants_count, 0u);
    EXPECT_EQ(collect_result.statistic.constant_cannot_be_shared_count, 1u);
    EXPECT_TRUE(collect_result.partitioned_constants.empty());
}

TEST(SharedWeightsProducerTest, EmptyPropertyDoesNotMutateModel) {
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(static_cast<size_t>(ov::util::get_system_page_size()), original_by_name);

    auto [sources, context] =
        ov::intel_npu::transformations::assign_shared_weight_to_model_if_possible(model, ov::Any{});

    EXPECT_TRUE(sources.empty());
    EXPECT_EQ(context, nullptr);
    auto current_by_name = collect_named_constants(model);
    for (const auto& [name, constant] : original_by_name) {
        EXPECT_EQ(current_by_name.at(name), constant);
    }
}

TEST(SharedWeightsProducerTest, ReturnsSourcesAndContextForSharedConstants) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);

    auto [sources, context] =
        ov::intel_npu::transformations::assign_shared_weight_to_model_if_possible(model, std::string("NPU"));

    // The producer does not set a per-source limit, so every constant gets its own source.
    ASSERT_EQ(sources.size(), original_by_name.size());
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->m_runtime_sources.size(), sources.size());
    for (const auto& source : sources) {
        EXPECT_EQ(source->size(), page_size);
        const auto source_id = source->get_descriptor()->get_id();
        EXPECT_EQ(context->m_runtime_sources.at(source_id).m_weights.lock(), source);
        ASSERT_EQ(context->m_weight_registry.count(source_id), 1u);
        EXPECT_EQ(context->m_weight_registry.at(source_id).size(), 1u);
    }

    auto current_by_name = collect_named_constants(model);
    ASSERT_EQ(current_by_name.size(), original_by_name.size());
    for (const auto& [name, original] : original_by_name) {
        const auto& constant = current_by_name.at(name);
        EXPECT_NE(constant, original);
        const auto source_buffer = ov::weight_sharing::Extension::get_constant_source_buffer(*constant);
        EXPECT_NE(std::find(sources.begin(), sources.end(), source_buffer), sources.end());
    }
}

TEST(SharedWeightsProducerTest, RejectsNonStringProperty) {
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(static_cast<size_t>(ov::util::get_system_page_size()), original_by_name);

    EXPECT_THROW(ov::intel_npu::transformations::assign_shared_weight_to_model_if_possible(model, 123), ov::Exception);
}

// A shared source created by someone else (e.g. a weights bank) holding a copy of a constant's data at offset 0
std::shared_ptr<ov::AlignedBuffer> make_existing_source(const ov::op::v0::Constant& constant,
                                                        ov::weight_sharing::DataID source_id) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    auto raw = std::make_shared<ov::AlignedBuffer>(constant.get_byte_size(), page_size);
    std::memcpy(raw->data(), constant.get_data_ptr(), constant.get_byte_size());
    return std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
        raw->data_as<char>(),
        raw->size(),
        raw,
        ov::create_base_descriptor(source_id, 0, raw));
}

TEST(SharedWeightsAssignerTest, RebindToExistingSourcesViewsTheSourcesWithoutCopy) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    ov::WeightlessCacheAttribute attr(page_size, 1234, ov::element::u8);
    original_by_name.at("c1")->get_rt_info()[ov::WeightlessCacheAttribute::get_type_info_static()] = attr;
    const auto source = make_existing_source(*original_by_name.at("c1"), 42);
    const auto c2_data = original_by_name.at("c2")->get_data_ptr();

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);
    ASSERT_EQ(collect_result.partitioned_constants.size(), 3u);
    const auto rebound = assigner.rebind_constants_to_existing_sources(
        std::move(collect_result.partitioned_constants),
        [&](const ov::op::v0::Constant& constant) -> std::shared_ptr<ov::AlignedBuffer> {
            return constant.get_friendly_name() == "c1" ? source : nullptr;
        });

    // REQUIREMENT: only the constants with an existing source are replaced, and listed
    ASSERT_EQ(rebound.size(), 1u);
    EXPECT_EQ(rebound[0].first, source);
    ASSERT_EQ(rebound[0].second.size(), 1u);
    const auto constants = collect_named_constants(model);
    EXPECT_EQ(constants.at("c1"), rebound[0].second[0]);
    EXPECT_EQ(constants.at("c2")->get_data_ptr(), c2_data);

    // REQUIREMENT: the replacement views the existing source (no copy) and carries its IDs
    const auto& c1 = *constants.at("c1");
    EXPECT_EQ(c1.get_data_ptr(), source->data());
    EXPECT_EQ(ov::weight_sharing::Extension::get_constant_source_id(c1), 42u);
    EXPECT_EQ(ov::weight_sharing::Extension::get_constant_id(c1), 0u);
    EXPECT_EQ(ov::weight_sharing::Extension::get_constant_source_buffer(c1), source);
    EXPECT_TRUE(std::all_of(c1.get_data_ptr<uint8_t>(), c1.get_data_ptr<uint8_t>() + page_size, [](uint8_t v) {
        return v == 1;
    }));
    // REQUIREMENT: the weightless-cache attribute survives the replacement
    const auto& rt_info = c1.get_rt_info();
    const auto attr_it = rt_info.find(ov::WeightlessCacheAttribute::get_type_info_static());
    ASSERT_NE(attr_it, rt_info.end());
    EXPECT_EQ(attr_it->second.as<ov::WeightlessCacheAttribute>().bin_offset, 1234u);
}

TEST(SharedWeightsAssignerTest, RebindToExistingSourcesGroupsConstantsOfOneSource) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);
    const auto source = make_existing_source(*original_by_name.at("c1"), 7);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);
    // Pretend c1 and c2 are clones of one constant: the same source serves both
    const auto rebound = assigner.rebind_constants_to_existing_sources(
        std::move(collect_result.partitioned_constants),
        [&](const ov::op::v0::Constant& constant) -> std::shared_ptr<ov::AlignedBuffer> {
            return constant.get_friendly_name() == "c3" ? nullptr : source;
        });

    ASSERT_EQ(rebound.size(), 1u);
    EXPECT_EQ(rebound[0].second.size(), 2u);
}

TEST(SharedWeightsAssignerTest, RebindToExistingSourcesRejectsInvalidInput) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;

    // REQUIREMENT: an existing source serves one constant, packed partitions are rejected
    {
        auto model = make_test_model(page_size, original_by_name);
        ov::intel_npu::transformations::SharedWeightsAssigner assigner(
            make_options(std::numeric_limits<size_t>::max()));
        auto collect_result = assigner.collect_and_partition(model);
        EXPECT_THROW(assigner.rebind_constants_to_existing_sources(
                         std::move(collect_result.partitioned_constants),
                         [](const ov::op::v0::Constant&) -> std::shared_ptr<ov::AlignedBuffer> {
                             return nullptr;
                         }),
                     ov::Exception);
    }
    // REQUIREMENT: a source without a descriptor cannot be imported, nor a source smaller than the constant
    {
        auto model = make_test_model(page_size, original_by_name);
        ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
        auto collect_result = assigner.collect_and_partition(model);
        EXPECT_THROW(assigner.rebind_constants_to_existing_sources(
                         std::move(collect_result.partitioned_constants),
                         [&](const ov::op::v0::Constant&) -> std::shared_ptr<ov::AlignedBuffer> {
                             return std::make_shared<ov::AlignedBuffer>(page_size, page_size);
                         }),
                     ov::Exception);
    }
    {
        auto model = make_test_model(page_size, original_by_name);
        ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
        auto collect_result = assigner.collect_and_partition(model);
        auto raw = std::make_shared<ov::AlignedBuffer>(page_size / 2, page_size);
        auto small = std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(
            raw->data_as<char>(),
            raw->size(),
            raw,
            ov::create_base_descriptor(9, 0, raw));
        EXPECT_THROW(assigner.rebind_constants_to_existing_sources(
                         std::move(collect_result.partitioned_constants),
                         [&](const ov::op::v0::Constant&) -> std::shared_ptr<ov::AlignedBuffer> {
                             return small;
                         }),
                     ov::Exception);
    }
}

TEST(SharedWeightsAssignerTest, ConstantCanBeSharedFollowsDeviceContexts) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    const auto i64_constant = ov::op::v0::Constant::create(ov::element::i64,
                                                           ov::Shape{page_size / sizeof(int64_t)},
                                                           std::vector<int64_t>(page_size / sizeof(int64_t), 1));
    const auto small_constant = ov::op::v0::Constant::create(ov::element::u8, ov::Shape{1}, std::vector<uint8_t>{1});

    auto npu_only = make_options();
    npu_only.shared_device_contexts = {"NPU"};
    auto npu_gpu = make_options();
    npu_gpu.shared_device_contexts =
        ov::intel_npu::transformations::parse_shared_device_contexts(std::string("NPU, GPU.1"));

    EXPECT_TRUE(ov::intel_npu::transformations::SharedWeightsAssigner(npu_only).constant_can_be_shared(*i64_constant));
    // REQUIREMENT: the GPU converts i64, its copy would not be the shared one
    EXPECT_FALSE(ov::intel_npu::transformations::SharedWeightsAssigner(npu_gpu).constant_can_be_shared(*i64_constant));
    EXPECT_FALSE(
        ov::intel_npu::transformations::SharedWeightsAssigner(npu_only).constant_can_be_shared(*small_constant));
}

TEST(SharedWeightsContextExtractorTest, ImportContextRegistersCacheSources) {
    const size_t page_size = static_cast<size_t>(ov::util::get_system_page_size());
    std::unordered_map<std::string, std::shared_ptr<ov::op::v0::Constant>> original_by_name;
    auto model = make_test_model(page_size, original_by_name);

    ov::intel_npu::transformations::SharedWeightsAssigner assigner(make_options());
    auto collect_result = assigner.collect_and_partition(model);
    const auto shared = assigner.mutate_model_with_constant_sharing(std::move(collect_result.partitioned_constants));
    const auto context =
        ov::intel_npu::transformations::SharedWeightsContextExtractor::extract_weight_sharing_context_for_import(
            shared);

    // REQUIREMENT: an importing device resolves every constant through ov::weight_sharing::get_buffer(),
    // which reads m_cache_sources
    EXPECT_TRUE(context->m_runtime_sources.empty());
    ASSERT_EQ(context->m_cache_sources.size(), shared.size());
    for (const auto& [source, constants] : shared) {
        for (const auto& constant : constants) {
            const auto buffer =
                ov::weight_sharing::get_buffer(*context,
                                               ov::weight_sharing::Extension::get_constant_source_id(*constant),
                                               ov::weight_sharing::Extension::get_constant_id(*constant));
            ASSERT_NE(buffer, nullptr);
            EXPECT_EQ(buffer->data(), constant->get_data_ptr());
        }
    }
}

TEST(SharedWeightsProducerTest, ParsesSharedDeviceContexts) {
    using ov::intel_npu::transformations::parse_shared_device_contexts;
    EXPECT_TRUE(parse_shared_device_contexts(ov::Any{}).empty());
    EXPECT_EQ(parse_shared_device_contexts(std::string("NPU,GPU")), (std::vector<std::string>{"NPU", "GPU"}));
    EXPECT_THROW(parse_shared_device_contexts(123), ov::Exception);
}

}  // namespace
