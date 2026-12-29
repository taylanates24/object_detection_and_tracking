// What a YAML text without quotes means.
#pragma once

#include <string>

#include "yaml_value.h"

// Throws std::invalid_argument if the text looks like a number but is none that fits.
Value plain_scalar(const std::string& text);
