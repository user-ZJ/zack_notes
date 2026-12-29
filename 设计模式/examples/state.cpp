#include <iostream>

enum class Event { Submit, Approve, Reject };

struct State {
    virtual ~State() = default;
    virtual const char* name() const = 0;
    virtual const State& next(Event event) const = 0;
};

struct Draft final : State {
    const char* name() const override { return "Draft"; }
    const State& next(Event event) const override;
};

struct Pending final : State {
    const char* name() const override { return "Pending"; }
    const State& next(Event event) const override;
};

struct Approved final : State {
    const char* name() const override { return "Approved"; }
    const State& next(Event) const override { return *this; }
};

// 规则对象没有单据数据，可以安全地共用。
const Draft draft;
const Pending pending;
const Approved approved;

const State& Draft::next(Event event) const {
    if (event == Event::Submit) return pending;
    return *this;
}

const State& Pending::next(Event event) const {
    if (event == Event::Approve) return approved;
    if (event == Event::Reject) return draft;
    return *this;
}

class Document {
    const State* state_ = &draft;

public:
    const State& state() const { return *state_; }

    bool apply(Event event) {
        const State& next = state_->next(event);
        if (&next == state_) return false;
        std::cout << state_->name() << " -> " << next.name() << '\n';
        state_ = &next;
        return true;
    }
};

int main() {
    Document doc;
    if (doc.apply(Event::Approve)) return 1; // 草稿不能直接审批
    if (!doc.apply(Event::Submit) || &doc.state() != &pending) return 1;
    if (!doc.apply(Event::Reject) || &doc.state() != &draft) return 1;
    if (!doc.apply(Event::Submit) || !doc.apply(Event::Approve)) return 1;
    if (doc.apply(Event::Reject)) return 1;  // 已通过的单据不能再驳回
    return &doc.state() == &approved ? 0 : 1;
}
