// include/arch_explore/logging.hpp
#ifndef ARCH_EXPLORE_LOGGING_HPP
#define ARCH_EXPLORE_LOGGING_HPP

#include <string>

namespace arch_explore {

// Log levels
enum class LogLevel {
    TRACE,
    DEBUG,
    INFO,
    WARN,
    ERROR,
    FATAL
};

// Logger configuration
struct LoggerConfig {
    LogLevel console_level = LogLevel::INFO;
    LogLevel file_level = LogLevel::DEBUG;
    std::string log_file = "simulation.log";
    bool enable_colors = true;
};

// Initialize logging system
void init_logging(const LoggerConfig& config = LoggerConfig());

// Log a message (internal use - use macros below)
void log_message(LogLevel level, const char* file, int line,
                 const std::string& message);

// Logging macros
#define LOG_TRACE(msg) arch_explore::log_message(arch_explore::LogLevel::TRACE, __FILE__, __LINE__, msg)
#define LOG_DEBUG(msg) arch_explore::log_message(arch_explore::LogLevel::DEBUG, __FILE__, __LINE__, msg)
#define LOG_INFO(msg)  arch_explore::log_message(arch_explore::LogLevel::INFO, __FILE__, __LINE__, msg)
#define LOG_WARN(msg)  arch_explore::log_message(arch_explore::LogLevel::WARN, __FILE__, __LINE__, msg)
#define LOG_ERROR(msg) arch_explore::log_message(arch_explore::LogLevel::ERROR, __FILE__, __LINE__, msg)
#define LOG_FATAL(msg) arch_explore::log_message(arch_explore::LogLevel::FATAL, __FILE__, __LINE__, msg)

} // namespace arch_explore

#endif // ARCH_EXPLORE_LOGGING_HPP