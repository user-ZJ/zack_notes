#include <iostream>

// 客户端需要摄氏温度，旧设备返回十分之一华氏度。
class Temperature {
public:
    virtual ~Temperature() = default;
    virtual double celsius() const = 0;
};

class LegacySensor {
public:
    explicit LegacySensor(int raw) : raw_(raw) {}
    int readTenthsF() const { return raw_; }

private:
    int raw_;
};

class SensorAdapter final : public Temperature {
public:
    explicit SensorAdapter(const LegacySensor& sensor) : sensor_(sensor) {}
    explicit SensorAdapter(const LegacySensor&&) = delete;

    double celsius() const override {
        return (sensor_.readTenthsF() / 10.0 - 32.0) * 5.0 / 9.0;
    }

private:
    const LegacySensor& sensor_;  // 设备归调用方所有
};

bool shouldCool(const Temperature& sensor) {
    return sensor.celsius() >= 25.0;
}

int main() {
    LegacySensor warm(770);
    LegacySensor cold(320);
    SensorAdapter room(warm);
    SensorAdapter ice(cold);

    if (room.celsius() != 25.0 || !shouldCool(room)) return 1;
    if (ice.celsius() != 0.0 || shouldCool(ice)) return 1;
    std::cout << room.celsius() << " C -> " << (shouldCool(room) ? "on" : "off") << '\n';
    std::cout << ice.celsius() << " C -> " << (shouldCool(ice) ? "on" : "off") << '\n';
}
