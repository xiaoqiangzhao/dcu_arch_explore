// Create src/utils/logging/public_interface.cpp
#include "logger.hpp"
#include "arch_explore/logging.hpp"

namespace arch_explore {

void init_logging(const LoggerConfig& config) {
    utils::Logger::instance().configure(config);
}

void log_message(LogLevel level, const char* file, int line,
                 const std::string& message) {
    utils::Logger::instance().log(level, file, line, message);
}

} // namespace arch_explore