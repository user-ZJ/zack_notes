#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

struct Request {
    unsigned int days;
};

class Approver {
    std::string name_;
    unsigned int limit_;
public:
    Approver(std::string name, unsigned int limit)
        : name_(std::move(name)), limit_(limit) {}

    std::optional<std::string> handle(Request request) const {
        if (request.days > limit_) return std::nullopt;
        return name_;
    }
};

// 顺序保存在容器中。每个审批人只需判断自己能否处理。
class ApprovalChain {
    std::vector<Approver> steps_;
public:
    void add(Approver step) { steps_.push_back(std::move(step)); }

    std::string submit(Request request) const {
        if (request.days == 0) return "invalid";
        for (const auto& step : steps_) {
            if (auto decision = step.handle(request)) return *decision;
        }
        return "unhandled";
    }
};

int main() {
    ApprovalChain chain;
    if (chain.submit({1}) != "unhandled") return 1;
    chain.add({"team lead", 2});
    chain.add({"manager", 5});

    for (unsigned int days : {0u, 2u, 3u, 6u})
        std::cout << days << " -> " << chain.submit({days}) << '\n';

    if (chain.submit({0}) != "invalid" || chain.submit({2}) != "team lead" ||
        chain.submit({3}) != "manager" || chain.submit({6}) != "unhandled")
        return 1;

    chain.add({"director", 10});
    std::cout << "6 -> " << chain.submit({6}) << '\n';
    return chain.submit({6}) == "director" ? 0 : 1;
}
