#pragma once
#include <iostream>

struct Shape
{
  virtual ~Shape() {}

  virtual void draw() = 0;

};

//*************************

struct Line : Shape
{

  void draw() override
  {
    std::cout << "draw the line" << std::endl;
  }

};

struct Rectangle : Shape
{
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
