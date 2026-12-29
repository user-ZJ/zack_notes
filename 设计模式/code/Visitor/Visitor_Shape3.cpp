#include <string>
#include <iostream>
#include <memory>

using namespace std;

template<typename Derived>
class Shape {
    string name_;
    public:
    Shape(const string& name) : name_(name) {}
    const string& name() const { return name_; }

    template < typename Visitor>
    void accept(Visitor& v) {
        v.visit(static_cast<Derived&>(*this));
    }
};

class Circle : public Shape<Circle> {
    public:
    using Shape::Shape;
};

class Triangle : public Shape<Triangle> {
    public:
    using Shape::Shape;
};

//===========================

class DrawingVisitor {
    public:
    void visit(Circle& c) {
        cout << "Draw : " << c.name() << " circle" << endl;
    }
    void visit(Triangle& d) {
        cout << "Draw : " << d.name() << " triangle" << endl;
    }
};

class ZoomingVisitor {
    public:
    void visit(Circle& c) {
        cout << "Zoom : " << c.name() << " circle" << endl;
    }
    void visit(Triangle& d) {
        cout << "Zoom : " << d.name() << " triangle" << endl;
    }
};

int main() {

    // 两种 Shape 特化没有共同基类，分别使用具体类型。异构容器见下一个版本。
    Circle c("pie");
    Triangle t("hill");

    DrawingVisitor dv;
    c.accept(dv);
    t.accept(dv);

    ZoomingVisitor zv;
    c.accept(zv);
    t.accept(zv);
}
