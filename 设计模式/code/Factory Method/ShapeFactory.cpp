#include "ShapeFactory.h"

int main() {
    Client client;
    client.process(LineFactory{});
    client.process(RectangleFactory{});
    client.process(CircleFactory{});
}
