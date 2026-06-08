/**
 * @file pipeline.hpp
 * @brief OpenCL stereo batch feasibility pipeline.
 */

#pragma once

#include "sgbm_app/stereo_sgbm_opencl/options.hpp"

#include <iosfwd>

namespace sgbm_app {

/**
 * @brief Batch processor that uses an OpenCL SGBM-like matcher.
 */
class OpenClBatchProcessor {
public:
    /**
     * @brief Run the OpenCL feasibility batch pipeline.
     * @param options Parsed OpenCL application options.
     * @param output Progress and summary stream.
     * @return Process exit status.
     */
    int run(const OpenClOptions& options, std::ostream& output) const;
};

}  // namespace sgbm_app
