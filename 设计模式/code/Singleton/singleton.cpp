#include <iostream>

class Singleton {
    explicit Singleton(int data) : m_data(data) {}
    ~Singleton() = default;
    int m_data;

public:
    Singleton(const Singleton&) = delete;
    Singleton& operator=(const Singleton&) = delete;

    static Singleton& getSingleton() {
        static Singleton instance{100};
        return instance;
    }

    int data() const { return m_data; }
};

int main() {
    Singleton& s1 = Singleton::getSingleton();
    Singleton& s2 = Singleton::getSingleton();
    if (&s1 != &s2 || s1.data() != 100) return 1;
    std::cout << "Same instance, data = " << s1.data() << '\n';
}
