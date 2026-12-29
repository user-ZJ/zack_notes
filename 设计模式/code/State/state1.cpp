#include <iostream>

// 改造前：每个操作都要检查当前的网络状态。这里只模拟连接生命周期。
enum class NetworkState { Closed, Open, Connected };

class NetworkProcessor {
    NetworkState state_ = NetworkState::Closed;

public:
    NetworkState state() const { return state_; }

    bool open() {
        if (state_ != NetworkState::Closed) return false;
        state_ = NetworkState::Open;
        return true;
    }

    bool connect() {
        if (state_ != NetworkState::Open) return false;
        state_ = NetworkState::Connected;
        return true;
    }

    bool close() {
        if (state_ == NetworkState::Closed) return false;
        state_ = NetworkState::Closed;
        return true;
    }
};

int main() {
    NetworkProcessor network;
    if (network.connect() || network.close()) return 1;
    if (!network.open() || !network.connect() || network.connect()) return 1;
    if (network.state() != NetworkState::Connected) return 1;
    std::cout << "Connected\n";
    if (!network.close() || network.state() != NetworkState::Closed) return 1;
    std::cout << "Closed\n";
    return 0;
}
