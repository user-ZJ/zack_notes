#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

struct Meal {
    std::string mainDish;
    std::string drink;

    std::string describe() const { return mainDish + " + " + drink; }
};

class MealBuilder {
public:
    virtual ~MealBuilder() = default;
    virtual void addMain() = 0;
    virtual void addDrink() = 0;

    Meal finish() {
        if (meal.mainDish.empty() || meal.drink.empty()) {
            throw std::logic_error("incomplete meal");
        }
        // 交付当前套餐，同时清空建造者，下一单从头开始。
        return std::exchange(meal, Meal{});
    }

protected:
    Meal meal;
};

struct BurgerBuilder final : MealBuilder {
    void addMain() override { meal.mainDish = "Burger"; }
    void addDrink() override { meal.drink = "Cola"; }
};

struct WrapBuilder final : MealBuilder {
    void addMain() override { meal.mainDish = "Wrap"; }
    void addDrink() override { meal.drink = "Juice"; }
};

// 这个函数承担 Director 的职责。
Meal prepare(MealBuilder& builder) {
    builder.addMain();
    builder.addDrink();
    return builder.finish();
}

int main() {
    BurgerBuilder burger;
    WrapBuilder wrap;
    const auto a = prepare(burger);
    const auto b = prepare(wrap);
    if (a.describe() != "Burger + Cola" || b.describe() != "Wrap + Juice") return 1;
    std::cout << a.describe() << '\n' << b.describe() << '\n';

    burger.addMain();  // 新订单没有选饮料，不应复用上一单的可乐。
    try {
        burger.finish();
        return 1;
    } catch (const std::logic_error& error) {
        std::cout << error.what() << '\n';
    }
}
