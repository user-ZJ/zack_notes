// 进阶示例：用两个栈将中缀表达式转为表达式树。正文使用递归下降。
#include <iostream>
#include <map>
#include <memory>
#include <stack>
#include <stdexcept>
#include <string_view>
#include <utility>

using Variables = std::map<char, double>;

struct Expression {
    virtual ~Expression() = default;
    virtual double interpreter(const Variables& vars) const = 0;
};
using Node = std::unique_ptr<Expression>;

struct VarExpression final : Expression {
    explicit VarExpression(char name) : key(name) {}
    double interpreter(const Variables& vars) const override { return vars.at(key); }
    char key;
};

struct SymbolExpression : Expression {
    SymbolExpression(Node a, Node b) : left(std::move(a)), right(std::move(b)) {}
    Node left, right;
};

struct AddExpression final : SymbolExpression {
    using SymbolExpression::SymbolExpression;
    double interpreter(const Variables& vars) const override {
        return left->interpreter(vars) + right->interpreter(vars);
    }
};

struct SubExpression final : SymbolExpression {
    using SymbolExpression::SymbolExpression;
    double interpreter(const Variables& vars) const override {
        return left->interpreter(vars) - right->interpreter(vars);
    }
};

struct MulExpression final : SymbolExpression {
    using SymbolExpression::SymbolExpression;
    double interpreter(const Variables& vars) const override {
        return left->interpreter(vars) * right->interpreter(vars);
    }
};

int priority(char op) {
    if (op == '*') return 2;
    if (op == '+' || op == '-') return 1;
    throw std::invalid_argument("invalid operator");
}

Node analyse(std::string_view text) {
    std::stack<Node> values;
    std::stack<char> ops;
    auto reduce = [&] {
        auto rhs = std::move(values.top());
        values.pop();
        auto lhs = std::move(values.top());
        values.pop();
        switch (ops.top()) {
            case '+': values.push(std::make_unique<AddExpression>(std::move(lhs), std::move(rhs))); break;
            case '-': values.push(std::make_unique<SubExpression>(std::move(lhs), std::move(rhs))); break;
            case '*': values.push(std::make_unique<MulExpression>(std::move(lhs), std::move(rhs))); break;
            default: throw std::logic_error("invalid operator in stack");
        }
        ops.pop();
    };
    bool needVariable = true;
    for (char c : text) {
        if (needVariable) {
            if (c < 'a' || c > 'z') throw std::invalid_argument("expected variable");
            values.push(std::make_unique<VarExpression>(c));
        } else {
            const int rank = priority(c);
            // 相同优先级的二元运算从左向右结合。
            while (!ops.empty() && priority(ops.top()) >= rank) reduce();
            ops.push(c);
        }
        needVariable = !needVariable;
    }
    if (needVariable) throw std::invalid_argument("missing variable");
    while (!ops.empty()) reduce();
    return std::move(values.top());
}

int main() {
    Variables vars{{'a', 5}, {'b', 2}, {'c', 1}, {'d', 6}};
    const auto tree = analyse("a+b*c-d");
    const auto result = tree->interpreter(vars);
    std::cout << result << '\n';
    vars['c'] = 3;
    if (result != 1 || tree->interpreter(vars) != 5 ||
        analyse("d-b-c")->interpreter(vars) != 1) return 1;
    for (auto invalid : {"", "a/", "ab", "+a", "a+", "a**c"}) {
        try { analyse(invalid); return 1; }
        catch (const std::invalid_argument&) {}
    }
}
