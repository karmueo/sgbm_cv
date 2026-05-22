#pragma once

#include "sgbm_app/options.hpp"

#include <ostream>
#include <vector>

namespace sgbm_app {

void printTimingStats(const std::vector<double>& milliseconds, std::ostream& output);

class StereoBatchProcessor {
public:
    int run(const Options& options, std::ostream& output) const;
};

}  // namespace sgbm_app
