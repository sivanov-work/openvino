// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weights_bank.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "fake_npu_remote_context.hpp"
#include "lazy_tensor.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/mmap_object.hpp"
#include "serialization.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#include "weight_sharing_context_adapter.hpp"

namespace {

using ov::npuw::weights::TransformationWeightContextIDMapper;
using UID_Type = TransformationWeightContextIDMapper::UID_Type;
using ov::test::npuw::FakeNpuRemoteContext;
using ov::test::npuw::tensor_data_ptr;

class TestBank : public ov::npuw::weights::Bank {
public:
    using Bank::Bank;

    const TransformationWeightContextIDMapper& get_ids_mapper() const {
        return ids_mapper;
    }
};

std::vector<float> read_f32(const ov::Tensor& tensor) {
    ov::Tensor host(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(host);
    return {host.data<float>(), host.data<float>() + host.get_size()};
}

void expect_runtime_weight_sources(const TestBank& bank_instance,
                                   const std::set<UID_Type>& uids,
                                   const ov::weight_sharing::WeightSourceRegistry& sources,
                                   const std::string& device) {
    for (const auto uid : uids) {
        const auto context_ids = bank_instance.get_ids_mapper().get_ov_context_ids(uid);
        ASSERT_TRUE(context_ids.has_value());
        const auto source_it = sources.find(context_ids->first);
        ASSERT_NE(source_it, sources.end());
        const auto& source = source_it->second;
        EXPECT_EQ(source.m_device, device);
        EXPECT_FALSE(source.m_weights.expired());
    }
}

void expect_weight_sources_equal(const ov::weight_sharing::WeightSourceRegistry& expected,
                                 const ov::weight_sharing::WeightSourceRegistry& actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (const auto& [source_id, expected_source] : expected) {
        const auto actual_source_it = actual.find(source_id);
        ASSERT_NE(actual_source_it, actual.end());
        const auto& actual_source = actual_source_it->second;
        EXPECT_EQ(expected_source.m_device, actual_source.m_device);

        const auto expected_weights = expected_source.m_weights.lock();
        const auto actual_weights = actual_source.m_weights.lock();
        ASSERT_EQ(static_cast<bool>(expected_weights), static_cast<bool>(actual_weights));
        if (!expected_weights) {
            continue;
        }
        ASSERT_EQ(expected_weights->size(), actual_weights->size());
        EXPECT_EQ(std::memcmp(expected_weights->data(), actual_weights->data(), expected_weights->size()), 0);
    }
}

void expect_weight_sharing_contexts_equal(const ov::weight_sharing::Context& expected,
                                          const ov::weight_sharing::Context& actual) {
    ASSERT_EQ(expected.m_weight_registry.size(), actual.m_weight_registry.size());
    for (const auto& [source_id, expected_constants] : expected.m_weight_registry) {
        const auto actual_constants_it = actual.m_weight_registry.find(source_id);
        ASSERT_NE(actual_constants_it, actual.m_weight_registry.end());
        const auto& actual_constants = actual_constants_it->second;
        ASSERT_EQ(expected_constants.size(), actual_constants.size());
        for (const auto& [constant_id, expected_metadata] : expected_constants) {
            const auto actual_metadata_it = actual_constants.find(constant_id);
            ASSERT_NE(actual_metadata_it, actual_constants.end());
            const auto& actual_metadata = actual_metadata_it->second;
            EXPECT_EQ(expected_metadata.m_offset, actual_metadata.m_offset);
            EXPECT_EQ(expected_metadata.m_size, actual_metadata.m_size);
            EXPECT_EQ(expected_metadata.m_type, actual_metadata.m_type);
        }
    }

    expect_weight_sources_equal(expected.m_cache_sources, actual.m_cache_sources);
    expect_weight_sources_equal(expected.m_runtime_sources, actual.m_runtime_sources);
}

class WeightsBankTest : public ::testing::TestWithParam<std::string> {
protected:
    void SetUp() override {
        m_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
        m_remote_context = std::make_shared<FakeNpuRemoteContext>();
        ON_CALL(*m_core, get_default_context(testing::_))
            .WillByDefault(testing::Return(ov::SoPtr<ov::IRemoteContext>{m_remote_context, nullptr}));
    }

    std::shared_ptr<testing::NiceMock<ov::MockICore>> m_core;
    std::shared_ptr<FakeNpuRemoteContext> m_remote_context;
};

}  // namespace

TEST(TransformationWeightContextIDMapperTest, RegistersUIDsInBothDirections) {
    TransformationWeightContextIDMapper mapper;
    for (const UID_Type uid : {UID_Type{0}, UID_Type{42}, std::numeric_limits<UID_Type>::max()}) {
        const auto expected =
            std::make_pair(static_cast<ov::weight_sharing::DataID>(uid) + 1, ov::weight_sharing::DataID{0});
        EXPECT_EQ(mapper.set_ov_context_ids(uid), expected);
        EXPECT_EQ(mapper.set_ov_context_ids(uid), expected);
        EXPECT_EQ(mapper.get_ov_context_ids(uid), expected);
        EXPECT_EQ(mapper.get_transformation_uid(expected), uid);
    }
}

TEST(TransformationWeightContextIDMapperTest, GetsOrCreatesContextIDs) {
    TransformationWeightContextIDMapper mapper;
    for (const UID_Type uid : {UID_Type{0}, UID_Type{42}, std::numeric_limits<UID_Type>::max()}) {
        const auto expected =
            std::make_pair(static_cast<ov::weight_sharing::DataID>(uid) + 1, ov::weight_sharing::DataID{0});
        EXPECT_EQ(mapper.get_or_create_ov_context_ids(uid), std::make_tuple(false, expected));
        EXPECT_EQ(mapper.get_or_create_ov_context_ids(uid), std::make_tuple(true, expected));
        EXPECT_EQ(mapper.get_ov_context_ids(uid), expected);
        EXPECT_EQ(mapper.get_transformation_uid(expected), uid);
    }
    EXPECT_THROW(mapper.get_or_create_ov_context_ids(-1), ov::Exception);
    EXPECT_FALSE(mapper.get_ov_context_ids(-1).has_value());
    EXPECT_TRUE(std::get<0>(mapper.get_or_create_ov_context_ids(42)));
}

TEST(TransformationWeightContextIDMapperTest, RegistersContextIDsInBothDirections) {
    TransformationWeightContextIDMapper mapper;
    const TransformationWeightContextIDMapper::WSContextIDs context_ids{43, 7};
    EXPECT_EQ(mapper.set_transformation_uid(context_ids), 42);
    EXPECT_EQ(mapper.set_transformation_uid(context_ids), 42);
    EXPECT_EQ(mapper.get_transformation_uid(context_ids), 42);
    EXPECT_EQ(mapper.get_ov_context_ids(42), context_ids);
    EXPECT_EQ(mapper.get_or_create_ov_context_ids(42), std::make_tuple(true, context_ids));
    EXPECT_THROW(mapper.set_ov_context_ids(42), ov::Exception);
    EXPECT_EQ(mapper.get_ov_context_ids(42), context_ids);
    EXPECT_THROW(mapper.get_transformation_uid({43, 0}), std::out_of_range);
}

TEST(TransformationWeightContextIDMapperTest, RejectsUnknownIDsAndInvalidConversions) {
    TransformationWeightContextIDMapper mapper;
    EXPECT_FALSE(mapper.get_ov_context_ids(42).has_value());
    EXPECT_THROW(mapper.get_transformation_uid({43, 0}), std::out_of_range);
    EXPECT_THROW(mapper.set_ov_context_ids(-1), ov::Exception);
    EXPECT_THROW(mapper.set_transformation_uid({0, 0}), ov::Exception);
    EXPECT_THROW(mapper.set_transformation_uid({std::numeric_limits<ov::weight_sharing::DataID>::max(), 0}),
                 ov::Exception);
    EXPECT_FALSE(mapper.get_ov_context_ids(42).has_value());
}

TEST(WeightSharingContextAccessorTest, HasNoTransformationBufferWithoutContext) {
    ov::npuw::weights::WeightSharingContextAccessor accessor(nullptr);
    EXPECT_FALSE(accessor.has_transformation_buffer(42));
}

TEST(WeightSharingContextAccessorTest, HasNoTransformationBufferWithoutMapping) {
    auto context = std::make_shared<ov::weight_sharing::Context>();
    ov::npuw::weights::WeightSharingContextAccessor accessor(context);
    EXPECT_FALSE(accessor.has_transformation_buffer(42));
    EXPECT_TRUE(context->m_runtime_sources.empty());
}

TEST_P(WeightsBankTest, EvaluationUpdatesRuntimeWeightSources) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto shared_context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank_instance(m_core, device, "first-bank", shared_context);

    std::vector<std::shared_ptr<ov::op::v0::Constant>> constants;
    constants.push_back(
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{1.0f, 2.0f}));
    constants.push_back(
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{3.0f, 4.0f}));
    // Collect LazyTensor UIDs:
    // either a shared "constant" or a shared "transformation" of such constants.
    // At this point, NPUW doesn't discern shared "constant" and shared "transformation" of constants.
    // Let's interpret it as "shared transformation"(LazyTensor) as the broader concept.
    std::set<UID_Type> uids;
    for (const auto& constant : constants) {
        uids.insert(bank_instance.registerLT(LazyTensor(constant), device));
    }

    // Evaluate and allocate memory for the "shared transformation" and register it in ov::weight_sharing::Context.
    // The memory for the "shared transformation" is allocated and registered in the shared context
    // under the context IDs associated with its UID by the bank's mapper.
    auto statBeforeEvaluate = this->m_remote_context->get_statistics_snapshot();
    bank_instance.evaluate_and_allocate();

    // REQUIREMENT: Each registered UID must have a runtime source under its mapped source ID.
    ASSERT_EQ(shared_context->m_runtime_sources.size(), uids.size());
    const auto sources_after_first_evaluate = shared_context->m_runtime_sources;
    ASSERT_NO_FATAL_FAILURE(expect_runtime_weight_sources(bank_instance, uids, sources_after_first_evaluate, device));
    auto statAfterFirstEvaluate = this->m_remote_context->get_statistics_snapshot();
    if (device != "CPU") {
        // The number of imported remote tensors must stay the same as the implementation falls back to host tensors.
        // That may be improved in later implementations to achieve the purpose of weight sharing across devices.
        // See CVS-199076, and CVS-189489
        ASSERT_EQ(statAfterFirstEvaluate.imported_remote_tensors, statBeforeEvaluate.imported_remote_tensors);
        // The number of created host tensors must increase by the number of registered UIDs after the first
        // evaluation.
        ASSERT_EQ(statAfterFirstEvaluate.created_host_tensors - statBeforeEvaluate.created_host_tensors, uids.size());
    }

    // Add one more "shared transformation" (aka constant) to the bank
    constants.push_back(
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{5.0f, 6.0f}));
    for (const auto& constant : constants) {
        uids.insert(bank_instance.registerLT(LazyTensor(constant), device));
    }
    bank_instance.evaluate_and_allocate();

    // REQUIREMENT: Double registration of the same "shared transformation" in ov::weight_sharing::Context
    // is forbidden as well as the double registration in NPUW Bank.
    ASSERT_EQ(shared_context->m_runtime_sources.size(), uids.size());
    const auto sources_after_second_evaluate = shared_context->m_runtime_sources;
    ASSERT_NO_FATAL_FAILURE(expect_runtime_weight_sources(bank_instance, uids, sources_after_second_evaluate, device));
    auto statAfterSecondEvaluate = this->m_remote_context->get_statistics_snapshot();
    if (device != "CPU") {
        // The number of imported remote tensors must stay the same as the implementation falls back to host tensors.
        // That may be improved in later implementations to achieve the purpose of weight sharing across devices.
        // See CVS-199076, and CVS-189489
        ASSERT_EQ(statAfterSecondEvaluate.imported_remote_tensors, statBeforeEvaluate.imported_remote_tensors);
        // The number of created host tensors must increase by the number of registered UIDs after the first
        // evaluation.
        ASSERT_EQ(statAfterSecondEvaluate.created_host_tensors - statBeforeEvaluate.created_host_tensors, uids.size());
    }
}

TEST_P(WeightsBankTest, EvaluationFallsBackWithoutWeightSharingContext) {
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto constant =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{5.0f, 6.0f});
    Bank bank(m_core, device, "bank-without-context");
    const auto uid = bank.registerLT(LazyTensor(constant), device);

    EXPECT_NO_THROW(bank.evaluate_and_allocate());
    const auto values = read_f32(bank.get(uid, device));
    EXPECT_EQ(values[0], 5.0f);
    EXPECT_EQ(values[1], 6.0f);
}

TEST_P(WeightsBankTest, WeightSharingAndLegacyFormatsMatchAndRoundtrip) {
    using ov::npuw::s11n::read;
    using ov::npuw::s11n::write;
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto first = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{1.0f, 2.0f});
    auto second =
        std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{2}, std::vector<float>{3.0f, 4.0f});

    Bank original(m_core, device, "original-bank");
    auto orig_weight_sharing_context = std::make_shared<ov::weight_sharing::Context>();
    Bank weight_sharing(m_core, device, "weight-sharing-bank", orig_weight_sharing_context);

    const auto original_uid0 = original.registerLT(LazyTensor(first), device);
    const auto original_uid1 = original.registerLT(LazyTensor(second), device);
    const auto weight_sharing_uid0 = weight_sharing.registerLT(LazyTensor(first), device);
    const auto weight_sharing_uid1 = weight_sharing.registerLT(LazyTensor(second), device);
    ASSERT_EQ(original_uid0, weight_sharing_uid0);
    ASSERT_EQ(original_uid1, weight_sharing_uid1);

    original.evaluate_and_allocate();
    weight_sharing.evaluate_and_allocate();

    std::stringstream stream_orig;
    std::stringstream stream_ov_ws;
    write(stream_orig, original);
    write(stream_ov_ws, weight_sharing);
    ASSERT_EQ(stream_orig.str(), stream_ov_ws.str());

    Bank restored_original_from_ov_ws(m_core, device, "restored-ov-ws");
    read(stream_ov_ws, restored_original_from_ov_ws);

    auto restored_weight_sharing_context = std::make_shared<ov::weight_sharing::Context>();
    Bank restored_weight_sharing_from_orig(m_core, device, "restored-orig", restored_weight_sharing_context);
    read(stream_orig, restored_weight_sharing_from_orig);
    expect_weight_sharing_contexts_equal(*orig_weight_sharing_context, *restored_weight_sharing_context);

    const auto expect_banks_equal = [&](Bank& expected, Bank& actual) {
        EXPECT_EQ(read_f32(expected.get(original_uid0, device)), read_f32(actual.get(original_uid0, device)));
        EXPECT_EQ(read_f32(expected.get(original_uid1, device)), read_f32(actual.get(original_uid1, device)));
    };
    expect_banks_equal(restored_original_from_ov_ws, restored_weight_sharing_from_orig);
    expect_banks_equal(original, restored_weight_sharing_from_orig);
    expect_banks_equal(weight_sharing, restored_original_from_ov_ws);
}

namespace {
std::shared_ptr<ov::op::v0::Constant> make_f32_constant(std::size_t count, float first) {
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = first + static_cast<float>(i);
    }
    return std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{count}, values);
}

// Elements in two pages, so the constant passes the page-size threshold for sharing
std::size_t two_pages_of_f32() {
    return 2 * static_cast<std::size_t>(ov::util::get_system_page_size()) / sizeof(float);
}

std::shared_ptr<ov::Model> make_model_with(const std::vector<std::shared_ptr<ov::op::v0::Constant>>& constants) {
    ov::ResultVector results;
    for (const auto& constant : constants) {
        results.push_back(std::make_shared<ov::op::v0::Result>(constant));
    }
    return std::make_shared<ov::Model>(results, ov::ParameterVector{}, "shared-weights");
}

std::shared_ptr<ov::op::v0::Constant> constant_of_result(const std::shared_ptr<ov::Model>& model, std::size_t idx) {
    return ov::as_type_ptr<ov::op::v0::Constant>(model->get_results()[idx]->get_input_node_shared_ptr(0));
}
}  // namespace

TEST_P(WeightsBankTest, ShareUnmodifiedWeightsRebindsOnlyEvaluatedPureConstants) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto shared_context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank_instance(m_core, device, "share-bank", shared_context);

    const auto count = two_pages_of_f32();
    auto unmodified = make_f32_constant(count, 1.0f);
    auto transformed = make_f32_constant(count, 100.0f);
    auto small = make_f32_constant(4, 7.0f);
    auto model = make_model_with({unmodified, transformed, small});
    const auto expected_values =
        std::vector<float>(unmodified->get_data_ptr<float>(), unmodified->get_data_ptr<float>() + count);

    const auto unmodified_uid = bank_instance.registerLT(LazyTensor(unmodified), device);
    bank_instance.registerLT(LazyTensor(transformed).convert(ov::element::f16), device);
    bank_instance.registerLT(LazyTensor(small), device);

    // REQUIREMENT: nothing is rebound before the bank has evaluated its weights
    {
        auto clone = model->clone();
        const auto rebind = bank_instance.share_unmodified_weights(clone);
        EXPECT_EQ(rebind.rebound_constants, 0u);
        EXPECT_EQ(constant_of_result(clone, 0)->get_data_ptr(), unmodified->get_data_ptr());
    }

    bank_instance.evaluate_and_allocate();

    // A clone shares the constant buffers: the bank recognizes its constants in it
    auto clone = model->clone();
    const auto rebind = bank_instance.share_unmodified_weights(clone);

    // REQUIREMENT: only the evaluated pure constant of at least one page is rebound
    EXPECT_EQ(rebind.rebound_constants, 1u);
    EXPECT_EQ(rebind.rebound_bytes, unmodified->get_byte_size());
    EXPECT_EQ(constant_of_result(clone, 1)->get_data_ptr(), transformed->get_data_ptr());
    EXPECT_EQ(constant_of_result(clone, 2)->get_data_ptr(), small->get_data_ptr());

    // REQUIREMENT: the rebound constant views the bank's own memory (no copy) and keeps its values
    const auto rebound = constant_of_result(clone, 0);
    ASSERT_NE(rebound, unmodified);
    EXPECT_EQ(rebound->get_data_ptr(), tensor_data_ptr(bank_instance.get(unmodified_uid, device)));
    EXPECT_EQ(std::vector<float>(rebound->get_data_ptr<float>(), rebound->get_data_ptr<float>() + count),
              expected_values);
    EXPECT_EQ(rebound->get_friendly_name(), unmodified->get_friendly_name());

    // REQUIREMENT: the consumer finds the memory the way the GPU does it (constant.cpp)
    const auto source_id = ov::weight_sharing::Extension::get_constant_source_id(*rebound);
    const auto constant_id = ov::weight_sharing::Extension::get_constant_id(*rebound);
    const auto context_ids = bank_instance.get_ids_mapper().get_ov_context_ids(unmodified_uid);
    ASSERT_TRUE(context_ids.has_value());
    EXPECT_EQ(source_id, context_ids->first);
    EXPECT_EQ(constant_id, 0u);
    ASSERT_NE(ov::weight_sharing::Extension::get_constant_source_buffer(*rebound), nullptr);
    const auto buffer = ov::weight_sharing::get_buffer(*rebind.context, source_id, constant_id);
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(buffer->data(), rebound->get_data_ptr());
    EXPECT_EQ(buffer->size(), unmodified->get_byte_size());

    // REQUIREMENT: the original model is not touched
    EXPECT_EQ(constant_of_result(model, 0), unmodified);
}

TEST_P(WeightsBankTest, ShareUnmodifiedWeightsSkipsWriteCombinedDeviceWeights) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    if (const char* wc = std::getenv("OPENVINO_NPUW_WC_WEIGHTS")) {
        // Same parsing as the bank: anything else than empty, 1, true or yes disables write-combined weights
        std::string value(wc);
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        if (!(value.empty() || value == "1" || value == "true" || value == "yes")) {
            GTEST_SKIP() << "Write-combined weights are disabled by OPENVINO_NPUW_WC_WEIGHTS";
        }
    }
    // A tensor type in the parameters makes the bank request a dedicated remote context
    ON_CALL(*m_core, create_context(testing::_, testing::_))
        .WillByDefault(testing::Return(ov::SoPtr<ov::IRemoteContext>{m_remote_context, nullptr}));
    auto shared_context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank_instance(m_core, device, "share-wc-bank", shared_context);

    auto constant = make_f32_constant(two_pages_of_f32(), 1.0f);
    auto model = make_model_with({constant});
    bank_instance.registerLT(LazyTensor(constant),
                             device,
                             {ov::intel_npu::tensor_type(ov::intel_npu::TensorType::INPUT)});
    bank_instance.evaluate_and_allocate();

    const auto rebind = bank_instance.share_unmodified_weights(model);
    // REQUIREMENT: write-combined device memory (requested by default) is never handed to another device.
    // The CPU bank ignores the tensor type.
    EXPECT_EQ(rebind.rebound_constants, device == "CPU" ? 1u : 0u);
}

TEST_P(WeightsBankTest, ShareUnmodifiedWeightsFollowsSharedDeviceContexts) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto shared_context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank_instance(m_core, device, "share-device-contexts-bank", shared_context);

    const auto count = 2 * static_cast<std::size_t>(ov::util::get_system_page_size()) / sizeof(int64_t);
    auto i64_constant =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{count}, std::vector<int64_t>(count, 3));
    auto f32_constant = make_f32_constant(two_pages_of_f32(), 1.0f);
    auto model = make_model_with({i64_constant, f32_constant});
    bank_instance.registerLT(LazyTensor(i64_constant), device);
    bank_instance.registerLT(LazyTensor(f32_constant), device);
    bank_instance.evaluate_and_allocate();

    // REQUIREMENT: the GPU converts i64 constants, so sharing them with the GPU would save nothing
    {
        auto clone = model->clone();
        const auto rebind = bank_instance.share_unmodified_weights(clone, {"NPU", "GPU"});
        EXPECT_EQ(rebind.eligible_constants, 1u);
        EXPECT_EQ(rebind.rebound_constants, 1u);
        EXPECT_EQ(constant_of_result(clone, 0)->get_data_ptr(), i64_constant->get_data_ptr());
    }
    {
        auto clone = model->clone();
        const auto rebind = bank_instance.share_unmodified_weights(clone, {"NPU"});
        EXPECT_EQ(rebind.eligible_constants, 2u);
        EXPECT_EQ(rebind.rebound_constants, 2u);
    }
}

TEST_P(WeightsBankTest, ShareUnmodifiedWeightsReplacesTheOriginalWeights) {
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    auto shared_context = std::make_shared<ov::weight_sharing::Context>();
    TestBank bank_instance(m_core, device, "share-replace-bank", shared_context);

    // The original weight's memory, observed through a weak reference
    const auto count = two_pages_of_f32();
    auto original_memory = std::make_shared<std::vector<float>>(count, 2.0f);
    const std::weak_ptr<std::vector<float>> original_alive = original_memory;
    auto original_buffer = std::make_shared<ov::SharedBuffer<std::shared_ptr<std::vector<float>>>>(
        reinterpret_cast<char*>(original_memory->data()),
        count * sizeof(float),
        original_memory);
    original_memory.reset();
    auto model =
        make_model_with({std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{count}, original_buffer)});
    original_buffer.reset();

    bank_instance.registerLT(LazyTensor(constant_of_result(model, 0)), device);
    bank_instance.evaluate_and_allocate();
    auto shared_model = model->clone();
    const auto rebind = bank_instance.share_unmodified_weights(shared_model);
    ASSERT_EQ(rebind.rebound_constants, 1u);

    // REQUIREMENT: once the other holders (here the original model) are gone, the shared copy is the only
    // instance: neither the rebound model nor the bank keeps the original weight
    model.reset();
    EXPECT_TRUE(original_alive.expired());
    const auto rebound = constant_of_result(shared_model, 0);
    EXPECT_EQ(std::vector<float>(rebound->get_data_ptr<float>(), rebound->get_data_ptr<float>() + count),
              std::vector<float>(count, 2.0f));
}

TEST_P(WeightsBankTest, ShareUnmodifiedWeightsNeedsWeightSharingContext) {
    using ov::npuw::weights::Bank;
    using ov::npuw::weights::LazyTensor;

    const auto& device = GetParam();
    Bank bank(m_core, device, "share-bank-without-context");
    auto constant = make_f32_constant(two_pages_of_f32(), 1.0f);
    auto model = make_model_with({constant});
    bank.registerLT(LazyTensor(constant), device);
    bank.evaluate_and_allocate();

    const auto rebind = bank.share_unmodified_weights(model);
    EXPECT_EQ(rebind.rebound_constants, 0u);
    ASSERT_NE(rebind.context, nullptr);
    EXPECT_TRUE(rebind.context->m_weight_registry.empty());
}

INSTANTIATE_TEST_SUITE_P(Devices,
                         WeightsBankTest,
                         ::testing::Values("CPU", "NPU"),
                         [](const ::testing::TestParamInfo<std::string>& info) {
                             return info.param;
                         });
