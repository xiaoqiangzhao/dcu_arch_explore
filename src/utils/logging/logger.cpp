// src/utils/logging/logger.cpp
#include "logger.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <sstream>

namespace arch_explore::utils {

// PImpl pattern implementation
class Logger::Impl {
public:
    Impl() : config_() {}

    void configure(const LoggerConfig& config) {
        std::lock_guard<std::mutex> lock(mutex_);
        config_ = config;

        // Reopen file if needed
        if (config_.log_file != current_file_) {
            if (file_stream_.is_open()) {
                file_stream_.close();
            }
            file_stream_.open(config_.log_file, std::ios::app);
            current_file_ = config_.log_file;
        }
    }

    void log(LogLevel level, const char* file, int line,
             const std::string& message) {
        std::lock_guard<std::mutex> lock(mutex_);

        auto now = std::chrono::system_clock::now();
        auto time = std::chrono::system_clock::to_time_t(now);

        std::stringstream ss;
        ss << std::put_time(std::localtime(&time), "[%Y-%m-%d %H:%M:%S]");

        // Add level
        ss << "[" << level_to_string(level) << "]";

        // Add file and line
        ss << "[" << file << ":" << line << "] ";

        // Add message
        ss << message << std::endl;

        std::string log_entry = ss.str();

        // Console output
        if (should_log_to_console(level)) {
            if (config_.enable_colors) {
                std::cout << with_color(level, log_entry);
            } else {
                std::cout << log_entry;
            }
        }

        // File output
        if (should_log_to_file(level) && file_stream_.is_open()) {
            file_stream_ << log_entry;
            file_stream_.flush();
        }
    }

private:
    bool should_log_to_console(LogLevel level) const {
        return static_cast<int>(level) >= static_cast<int>(config_.console_level);
    }

    bool should_log_to_file(LogLevel level) const {
        return static_cast<int>(level) >= static_cast<int>(config_.file_level);
    }

    std::string level_to_string(LogLevel level) const {
        switch (level) {
            case LogLevel::TRACE: return "TRACE";
            case LogLevel::DEBUG: return "DEBUG";
            case LogLevel::INFO:  return "INFO";
            case LogLevel::WARN:  return "WARN";
            case LogLevel::ERROR: return "ERROR";
            case LogLevel::FATAL: return "FATAL";
            default: return "UNKNOWN";
        }
    }

    std::string with_color(LogLevel level, const std::string& text) const {
        switch (level) {
            case LogLevel::TRACE: return "\033[37m" + text + "\033[0m"; // White
            case LogLevel::DEBUG: return "\033[36m" + text + "\033[0m"; // Cyan
            case LogLevel::INFO:  return "\033[32m" + text + "\033[0m"; // Green
            case LogLevel::WARN:  return "\033[33m" + text + "\033[0m"; // Yellow
            case LogLevel::ERROR: return "\033[31m" + text + "\033[0m"; // Red
            case LogLevel::FATAL: return "\033[35m" + text + "\033[0m"; // Magenta
            default: return text;
        }
    }

    LoggerConfig config_;
    std::ofstream file_stream_;
    std::string current_file_;
    std::mutex mutex_;
};

// Logger singleton implementation
Logger::Logger() : impl_(std::make_unique<Impl>()) {}
Logger::~Logger() = default;

Logger& Logger::instance() {
    static Logger instance;
    return instance;
}

void Logger::configure(const LoggerConfig& config) {
    impl_->configure(config);
}

void Logger::log(LogLevel level, const char* file, int line,
                 const std::string& message) {
    impl_->log(level, file, line, message);
}

} // namespace arch_explore::utils