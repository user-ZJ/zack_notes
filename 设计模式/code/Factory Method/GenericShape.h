#pragma once
#include <iostream>

struct Shape
{
  virtual ~Shape() = default;

  virtual void draw() = 0;

};

struct Line : Shape
{
  Line(int x, int y)
  {
    std::cout<< "Line(" << x << ", " << y << ")"<<std::endl;
  }

  void draw() override
  {
    std::cout << "draw the line" << std::endl;
  }

};

struct Rectangle : Shape
{
  Rectangle(int x, int y, int h, int w)
  {
    std::cout<< "Rectangle(" << x << ", " << y << ", " << h << ", " << w << ")"<<std::endl;
  }
  void draw() override
  {
    std::cout << "draw the rectangle" << std::endl;
  }
};

struct Circle : Shape
{
  void draw() override
  {
    std::cout << "draw the circle" << std::endl;
  }
};
