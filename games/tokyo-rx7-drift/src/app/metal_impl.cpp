// Single translation unit defining Apple metal-cpp private implementations.
// All metal-cpp headers are included via SYSTEM include paths so strict project warnings stay clean.
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>
