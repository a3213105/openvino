#pragma once

#include <memory>
#include <set>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"

namespace ov::intel_cpu {

inline void disconnect_ov_model(const std::shared_ptr<ov::Model>& model) {
    std::vector<std::shared_ptr<ov::Model>> models{model};
    std::set<const ov::Model*> seenModels;
    std::set<const ov::Node*> seenNodes;
    ov::NodeVector nodes;

    for (size_t index = 0; index < models.size(); ++index) {
        const auto& body = models[index];
        if (!body || !seenModels.insert(body.get()).second) {
            continue;
        }
        for (const auto& node : body->get_ordered_ops()) {
            if (!seenNodes.insert(node.get()).second) {
                continue;
            }
            nodes.push_back(node);
            if (auto subgraph = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(node)) {
                for (const auto& function : subgraph->get_functions()) {
                    if (function) {
                        models.push_back(function);
                    }
                }
            }
        }
    }

    for (const auto& node : nodes) {
        node->set_arguments(ov::OutputVector{});
        node->clear_control_dependencies();
    }
}

}  // namespace ov::intel_cpu
