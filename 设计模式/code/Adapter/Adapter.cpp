#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>

struct IAdaptee {
    virtual ~IAdaptee() = default;
    virtual int getData() const = 0;
    virtual void invoke(int data) = 0;
};

// 遗留接口把读取数据、写出数据分成两个步骤。
class OldClass : public IAdaptee {
    int data_;
    std::ostream& output_;

public:
    OldClass(int data, std::ostream& output) : data_(data), output_(output) {}
    int getData() const override { return data_; }
    void invoke(int data) override { output_ << "value=" << data << '\n'; }
};

struct ITarget {
    virtual ~ITarget() = default;
    virtual void process() = 0;
};

// 对象适配器：可以替换为任何实现 IAdaptee 的对象。
class Adapter final : public ITarget {
    std::unique_ptr<IAdaptee> source_;

public:
    explicit Adapter(std::unique_ptr<IAdaptee> source) : source_(std::move(source)) {
        if (!source_) throw std::invalid_argument("missing adaptee");
    }

    void process() override { source_->invoke(source_->getData()); }
};

// 类适配器：私有继承复用一个固定的遗留类型。
class ClassAdapter final : public ITarget, private OldClass {
public:
    ClassAdapter(int data, std::ostream& output) : OldClass(data, output) {}
    void process() override { invoke(getData()); }
};

void run(ITarget& target) { target.process(); }

int main() {
    std::ostringstream output;
    Adapter byObject(std::make_unique<OldClass>(42, output));
    ClassAdapter byInheritance(7, output);
    run(byObject);
    run(byInheritance);
    std::cout << output.str();
    return output.str() == "value=42\nvalue=7\n" ? 0 : 1;
}
