// src/utils/logging/logger.hpp
#ifndef ARCH_EXPLORE_LOGGER_HPP
#define ARCH_EXPLORE_LOGGER_HPP

#include <string>
#include <mutex>
#include <fstream>
#include <memory>
#include "arch_explore/logging.hpp"

namespace arch_explore::utils {

class Logger {
public:
    static Logger& instance() noexcept;

    void configure(const LoggerConfig& config);
    void log(LogLevel level, const char* file, int line,
             const std::string& message);

private:
    Logger();
    ~Logger() noexcept;

    // Disable copying
    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

    // Implementation
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace arch_explore::utils

#endif // ARCH_EXPLORE_LOGGER_HPP