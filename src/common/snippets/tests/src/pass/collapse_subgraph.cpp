// Copyright (C) 2023 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>
#include <algorithm>
#include <memory>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "snippets/op/subgraph.hpp"
#include <pass/collapse_subgraph.hpp>
#include <subgraph_simple.hpp>
#include <subgraph_fq.hpp>
#include <subgraph_converts.hpp>
#include "snippets/pass/tokenization.hpp"
#include "snippets/pass/collapse_subgraph.hpp"
#include "snippets/utils/tokenization_utils.hpp"
#include "utils.hpp"

namespace ov {
namespace test {
namespace snippets {

void CollapseSubgraphTests::run() {
    ASSERT_TRUE(model);
    manager.register_pass<ov::snippets::pass::EnumerateNodes>();
    manager.register_pass<ov::snippets::pass::TokenizeSnippets>(config);
    // todo: This is a temporary work-around. remove when MatMul tokenization is supported through general pipeline
    manager.get_pass_config()->set_callback<ov::snippets::pass::TokenizeSnippets>(
            [](const std::shared_ptr<const ov::Node>& n) -> bool {
                return ov::is_type<const ov::op::v0::MatMul>(n);
            });
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_Eltwise) {
    const auto& f = EltwiseFunction(std::vector<PartialShape> {{2, 3}, {1, 3}});
    execute_and_validate_function(*this, f);
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_MatMulWithEltwise) {
    const auto& f = MatMulEltwiseBranchesFunction(std::vector<PartialShape> {{1, 3, 4, 4}, {1, 3, 4, 4}});
    execute_and_validate_function(*this, f);
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_AvoidLoopEltwise) {
    const auto& f = EltwiseLogLoopFunction(std::vector<PartialShape> {{2, 5}, {2, 1}});
    execute_and_validate_function(*this, f);
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_OneConvert) {
    const auto& f = ConvertFunction(std::vector<PartialShape>{{2, 5}});
    execute_and_validate_function(*this, f);
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_ConvertInput) {
    const auto& f = ConvertInputFunction(std::vector<PartialShape>{{2, 5}, {1, 5}});
    execute_and_validate_function(*this, f);
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_ConvertOutput) {
    const auto& f = ConvertOutputFunction(std::vector<PartialShape>{{2, 5}, {1, 5}});
    execute_and_validate_function(*this, f);
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_ConvertStub) {
    const auto& f = ConvertStubFunction(std::vector<PartialShape>{{2, 5, 2}, {1, 5, 1}});
    execute_and_validate_function(*this, f);
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_ConvertPartialInputsAndResults) {
    const auto& f = ConvertPartialInputsAndResultsFunction(std::vector<PartialShape>{{2, 5, 1}, {1, 5, 1}, {2, 1, 10}},
                                                           std::vector<ov::element::Type>{ov::element::i8, ov::element::bf16, ov::element::f32},
                                                           std::vector<ov::element::Type>{ov::element::f32, ov::element::i8});
    execute_and_validate_function(*this, f);
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_EltwiseTwoResultsFunction) {
    const auto& f = EltwiseTwoResultsFunction(std::vector<PartialShape>{{2, 5}, {2, 1}});
    comparator.enable(FunctionsComparator::CmpValues::NAMES);
    execute_and_validate_function(*this, f);
}

TEST_F(CollapseSubgraphTests, smoke_Snippets_ThreeFQFunction) {
    const auto& f = ThreeFQFunction(std::vector<PartialShape>{});
    execute_and_validate_function(*this, f);
}

class CompletedSubgraphMergeTests : public testing::TestWithParam<bool> {};

TEST_P(CompletedSubgraphMergeTests, KeepsCompletedInputExternal) {
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 3});
    const auto completed = ov::snippets::op::Subgraph::wrap_node_as_subgraph(
        std::make_shared<ov::op::v0::Relu>(parameter));
    ov::snippets::pass::SetSnippetsSubgraphType(completed, ov::snippets::pass::SnippetsSubgraphType::Completed);

    const ov::Output<ov::Node> branch_input = GetParam() ? completed->output(0) : parameter->output(0);
    const auto unfinished = ov::snippets::op::Subgraph::wrap_node_as_subgraph(
        std::make_shared<ov::op::v0::Exp>(branch_input));
    const auto addition = std::make_shared<ov::op::v1::Add>(unfinished, completed);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{addition}, ov::ParameterVector{parameter});
    ov::snippets::pass::EnumerateNodes().run_on_model(model);

    ASSERT_TRUE(ov::snippets::utils::tokenize_node(addition, ov::snippets::pass::TokenizationConfig(14)));
    model->validate_nodes_and_infer_types();

    const auto merged = ov::as_type_ptr<ov::snippets::op::Subgraph>(model->get_results()[0]->get_input_node_shared_ptr(0));
    ASSERT_NE(merged, nullptr);
    EXPECT_EQ(ov::snippets::pass::GetSnippetsSubgraphType(completed),
              ov::snippets::pass::SnippetsSubgraphType::Completed);
    const auto merged_inputs = merged->input_values();
    EXPECT_NE(std::find_if(merged_inputs.begin(), merged_inputs.end(), [&](const ov::Output<ov::Node>& input) {
                  return input.get_node_shared_ptr() == completed;
              }),
              merged_inputs.end());
}

INSTANTIATE_TEST_SUITE_P(smoke_Snippets_CompletedSubgraph,
                         CompletedSubgraphMergeTests,
                         ::testing::Bool());

}  // namespace snippets
}  // namespace test
}  // namespace ov
