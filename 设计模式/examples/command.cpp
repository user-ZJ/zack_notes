#include <cstddef>
#include <iostream>
#include <memory>
#include <queue>
#include <utility>

// 模拟持仓，每条指令只操作一手，不涉及真实交易。
class Stock {
    int lots_ = 0;

public:
    void buy() { ++lots_; }

    bool sell() {
        if (lots_ == 0) return false;
        --lots_;
        return true;
    }

    int lots() const { return lots_; }
};

struct Order {
    virtual ~Order() = default;
    virtual bool execute() = 0;
};

class BuyStock final : public Order {
    Stock& stock_;

public:
    explicit BuyStock(Stock& stock) : stock_(stock) {}

    bool execute() override {
        stock_.buy();
        return true;
    }
};

class SellStock final : public Order {
    Stock& stock_;

public:
    explicit SellStock(Stock& stock) : stock_(stock) {}
    bool execute() override { return stock_.sell(); }
};

class Broker {
    std::queue<std::unique_ptr<Order>> orders_;

public:
    void enqueue(std::unique_ptr<Order> order) {
        if (order) orders_.push(std::move(order));
    }

    std::size_t executeAll() {
        std::size_t completed = 0;
        while (!orders_.empty()) {
            auto order = std::move(orders_.front());
            orders_.pop();
            if (order->execute()) ++completed;
        }
        return completed;
    }
};

int main() {
    Stock stock;
    Broker broker;
    broker.enqueue(std::make_unique<SellStock>(stock)); // 空仓，卖出会失败
    broker.enqueue(std::make_unique<BuyStock>(stock));
    broker.enqueue(std::make_unique<BuyStock>(stock));
    broker.enqueue(std::make_unique<SellStock>(stock));

    if (stock.lots() != 0) return 1;
    const auto completed = broker.executeAll();
    std::cout << "completed=" << completed << ", lots=" << stock.lots() << '\n';
    return completed == 3 && stock.lots() == 1 && broker.executeAll() == 0 ? 0 : 1;
}
