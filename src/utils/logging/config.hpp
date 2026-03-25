// src/utils/logging/config.hpp
#ifndef ARCH_EXPLORE_LOGGING_CONFIG_HPP
#define ARCH_EXPLORE_LOGGING_CONFIG_HPP

#include <string>

namespace arch_explore::utils {

struct LogSinkConfig {
    bool enabled = true;
    std::string pattern = "[%Y-%m-%d %H:%M:%S][%l][%f:%n] %v";
};

struct FileSinkConfig : LogSinkConfig {
    std::string filename = "simulation.log";
    size_t max_size = 1048576; // 1MB
    size_t max_files = 5;
};

struct ConsoleSinkConfig : LogSinkConfig {
    bool use_colors = true;
};

} // namespace arch_explore::utils

#endif // ARCH_EXPLORE_LOGGING_CONFIG_HPP