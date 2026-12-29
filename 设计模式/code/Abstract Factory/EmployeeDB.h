#pragma once

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct EmployeeDO {
    std::string name;
    bool active;
};

// 用内存中的样本模拟两套驱动。一次查询涉及的三个对象必须属于同一套驱动。
enum class Driver { MySQL, Oracle };

struct IDBConnection {
    virtual ~IDBConnection() = default;
    virtual Driver driver() const = 0;
    virtual std::vector<EmployeeDO> rows() const = 0;
};

struct IDBCommand {
    virtual ~IDBCommand() = default;
    virtual Driver driver() const = 0;
    virtual std::vector<EmployeeDO> selectActive(const IDBConnection& connection) const = 0;
};

struct IDataReader {
    virtual ~IDataReader() = default;
    virtual std::vector<std::string> readNames(const IDBConnection& connection,
                                               const IDBCommand& command) const = 0;
};

struct SqlConnection final : IDBConnection {
    Driver driver() const override { return Driver::MySQL; }
    std::vector<EmployeeDO> rows() const override {
        return {{"Alice", true}, {"Bob", false}};
    }
};

struct OracleConnection final : IDBConnection {
    Driver driver() const override { return Driver::Oracle; }
    std::vector<EmployeeDO> rows() const override {
        return {{"Carol", false}, {"David", true}};
    }
};

template<Driver D>
struct Command final : IDBCommand {
    Driver driver() const override { return D; }

    std::vector<EmployeeDO> selectActive(const IDBConnection& connection) const override {
        if (connection.driver() != D) throw std::invalid_argument("connection/command mismatch");
        std::vector<EmployeeDO> result;
        for (const auto& employee : connection.rows()) {
            if (employee.active) result.push_back(employee);
        }
        return result;
    }
};

template<Driver D>
struct DataReader final : IDataReader {
    std::vector<std::string> readNames(const IDBConnection& connection,
                                       const IDBCommand& command) const override {
        if (command.driver() != D) throw std::invalid_argument("command/reader mismatch");
        std::vector<std::string> names;
        for (const auto& employee : command.selectActive(connection)) {
            names.push_back(employee.name);
        }
        return names;
    }
};

using SqlCommand = Command<Driver::MySQL>;
using OracleCommand = Command<Driver::Oracle>;
using SqlDataReader = DataReader<Driver::MySQL>;
using OracleDataReader = DataReader<Driver::Oracle>;

inline void checkNames(const std::vector<std::string>& names, const std::string& expected) {
    if (names != std::vector<std::string>{expected}) throw std::logic_error("unexpected rows");
    std::cout << "Active employee: " << names.front() << '\n';
}
