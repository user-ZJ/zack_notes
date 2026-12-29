#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>

using Context = std::map<char, double>;

struct Expression {
    virtual double eval(const Context& vars) const = 0;
    virtual ~Expression() = default;
};
using Node = std::unique_ptr<Expression>;

struct Variable final : Expression {
    explicit Variable(char key) : name(key) {}
    double eval(const Context& vars) const override { return vars.at(name); }
    char name;
};

struct Binary final : Expression {
    Binary(char symbol, Node lhs, Node rhs)
        : op(symbol), left(std::move(lhs)), right(std::move(rhs)) {}
    double eval(const Context& vars) const override {
        const double a = left->eval(vars), b = right->eval(vars);
        switch (op) {
            case '+': return a + b;
            case '-': return a - b;
            case '*': return a * b;
            default: throw std::logic_error("unknown operator");
        }
    }
    char op;
    Node left, right;
};

// 先由 term 组装乘法节点，再用 parse 将各项从左到右连接起来。
class Parser {
    std::string_view rest_;
    char take() {
        if (rest_.empty()) throw std::invalid_argument("missing operand");
        char c = rest_.front();
        rest_.remove_prefix(1);
        return c;
    }
    Node variable() {
        char name = take();
        if (name < 'a' || name > 'z') throw std::invalid_argument("expected a-z");
        return std::make_unique<Variable>(name);
    }
    Node term() {
        auto left = variable();
        while (!rest_.empty() && rest_.front() == '*') {
            take();
            left = std::make_unique<Binary>('*', std::move(left), variable());
        }
        return left;
    }
public:
    explicit Parser(std::string_view text) : rest_(text) {}
    Node parse() {
        auto left = term();
        while (!rest_.empty()) {
            char op = take();
            if (op != '+' && op != '-') throw std::invalid_argument("expected + or -");
            left = std::make_unique<Binary>(op, std::move(left), term());
        }
        return left;
    }
};

int main() {
    const auto tree = Parser("a+b*c-d").parse();
    Context vars{{'a', 5}, {'b', 2}, {'c', 1}, {'d', 6}};
    const auto first = tree->eval(vars);
    vars['c'] = 3;  // 同一棵树，换一个上下文以验证乘法优先级
    const auto second = tree->eval(vars);
    std::cout << first << '\n' << second << '\n';
    if (first != 1 || second != 5 || Parser("d-b-c").parse()->eval(vars) != 1)
        return 1;
    for (auto bad : {"", "a+", "a/b", "ab", "a**b"}) {
        try { Parser(bad).parse(); return 1; }
        catch (const std::invalid_argument&) {}
    }
    try { tree->eval({}); return 1; }
    catch (const std::out_of_range&) { return 0; }
}
