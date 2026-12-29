#include <iostream>

// 改造后：每个状态只重写允许的操作，其余操作保持原状。
struct NetworkState {
    virtual ~NetworkState() = default;
    virtual const NetworkState& open() const { return *this; }
    virtual const NetworkState& connect() const { return *this; }
    virtual const NetworkState& close() const { return *this; }
};

struct ClosedState final : NetworkState {
    const NetworkState& open() const override;
};

struct OpenState final : NetworkState {
    const NetworkState& connect() const override;
    const NetworkState& close() const override;
};

struct ConnectedState final : NetworkState {
    const NetworkState& close() const override;
};

// 状态对象只提供只读规则，当前状态归各连接所有。
const ClosedState closed;
const OpenState opened;
const ConnectedState connected;

const NetworkState& ClosedState::open() const { return opened; }
const NetworkState& OpenState::connect() const { return connected; }
const NetworkState& OpenState::close() const { return closed; }
const NetworkState& ConnectedState::close() const { return closed; }

class NetworkProcessor {
    const NetworkState* state_ = &closed;

    bool change(const NetworkState& next) {
        if (&next == state_) return false;
        state_ = &next;
        return true;
    }

public:
    const NetworkState& state() const { return *state_; }
    bool open() { return change(state_->open()); }
    bool connect() { return change(state_->connect()); }
    bool close() { return change(state_->close()); }
};

int main() {
    NetworkProcessor network;
    NetworkProcessor other;
    if (network.connect() || network.close()) return 1;
    if (!network.open() || !network.connect() || network.connect()) return 1;
    if (&network.state() != &connected || &other.state() != &closed) return 1;
    std::cout << "Connected\n";
    if (!network.close() || &network.state() != &closed) return 1;
    std::cout << "Closed\n";
    return 0;
}
