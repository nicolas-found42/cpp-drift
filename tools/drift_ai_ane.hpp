// Core ML rollout actor for the Metal simulator. No checkpoint is embedded in the graph.
#pragma once

#import <CoreML/CoreML.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstring>

namespace drift::gpu {

struct AneActor {
    MLModel* model{nil};
    MLDictionaryFeatureProvider* inputs{nil};
    id<MTLBuffer> observations{nil}, logits{nil};
    unsigned interval{};
    bool checked{};

    bool init(id<MTLDevice> device, unsigned every) {
        if (@available(macOS 15.0, *)) {
            NSError* error = nil;
            NSURL* source = [NSBundle.mainBundle.executableURL.URLByDeletingLastPathComponent
                URLByAppendingPathComponent:@"rollout.mlpackage" isDirectory:YES];
            NSURL* url = [MLModel compileModelAtURL:source error:&error];
            if (!url) return fail(error);
            MLModelConfiguration* config = [MLModelConfiguration new];
            config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            __block unsigned preferred = 0;
            [MLComputePlan loadContentsOfURL:url configuration:config
                completionHandler:^(MLComputePlan* plan, NSError* problem) {
                    if (!problem) {
                        for (MLModelStructureProgramOperation* op in
                             plan.modelStructure.program.functions[@"main"].block.operations) {
                            if (![op.operatorName hasSuffix:@"matmul"]) continue;
                            auto usage = [plan computeDeviceUsageForMLProgramOperation:op];
                            if ([usage.preferredComputeDevice isKindOfClass:MLNeuralEngineComputeDevice.class])
                                ++preferred;
                        }
                    }
                    dispatch_semaphore_signal(done);
                }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            if (preferred == 3) model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
            [NSFileManager.defaultManager removeItemAtURL:url error:nil];
            if (!model) return fail(error);
            observations = [device newBufferWithLength:2048 * 256 * 2 options:MTLResourceStorageModeShared];
            logits = [device newBufferWithLength:2048 * 16 * 4 options:MTLResourceStorageModeShared];
            if (!observations || !logits) return fail(nil);
            NSMutableDictionary* arrays = [NSMutableDictionary dictionary];
            // Validate the packaged program before aliasing the Metal input buffer.
            NSDictionary* shapes = @{
                @"obs": @[@2048, @256], @"w1": @[@384, @256], @"b1": @[@384],
                @"w2": @[@256, @384], @"b2": @[@256], @"w3": @[@16, @256]
            };
            for (NSString* key in shapes) {
                auto spec = model.modelDescription.inputDescriptionsByName[key].multiArrayConstraint;
                auto shape = spec.shape;
                if (spec.dataType != MLMultiArrayDataTypeFloat16 || ![shape isEqualToArray:shapes[key]]) {
                    std::fprintf(stderr, "Core ML input mismatch for %s\n", key.UTF8String);
                    return false;
                }
                MLMultiArray* a = [key isEqualToString:@"obs"]
                    ? [[MLMultiArray alloc] initWithDataPointer:observations.contents shape:shape
                        dataType:MLMultiArrayDataTypeFloat16 strides:@[@256, @1] deallocator:nil error:&error]
                    : [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&error];
                if (!a) return fail(error);
                arrays[key] = a;
            }
            inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:arrays error:&error];
            if (!inputs) return fail(error);
            interval = every;
            std::printf("Core ML CPU+NE plan prefers Neural Engine for 3/3 actor matmuls, every %u rollout step(s)\n", every);
            return true;
        }
        return fail(nil);
    }

    void pack(NSString* name, id<MTLBuffer> weights) {
        MLMultiArray* a = [inputs featureValueForName:name].multiArrayValue;
        const auto* src = static_cast<const float*>(weights.contents);
        const auto n = static_cast<std::size_t>(a.count);
        [a getMutableBytesWithHandler:^(void* bytes, NSInteger, NSArray<NSNumber*>*) {
            auto* dst = static_cast<_Float16*>(bytes);
            for (std::size_t i = 0; i < n; ++i) dst[i] = static_cast<_Float16>(src[i]);
        }];
    }

    bool predict() {
        @autoreleasepool {
            NSError* error = nil;
            auto out = [model predictionFromFeatures:inputs error:&error];
            MLMultiArray* y = [out featureValueForName:@"logits"].multiArrayValue;
            if (!y || y.dataType != MLMultiArrayDataTypeFloat32 ||
                ![y.shape isEqualToArray:@[@2048, @16]] || ![y.strides isEqualToArray:@[@16, @1]])
                return fail(error);
            void* dst = logits.contents;
            [y getBytesWithHandler:^(const void* bytes, NSInteger) {
                std::memcpy(dst, bytes, 2048 * 16 * sizeof(float));
            }];
            return true;
        }
    }

    static bool fail(NSError* error) {
        std::fprintf(stderr, "Core ML actor failed: %s\n",
                     error ? error.localizedDescription.UTF8String : "expected macOS 15+ and ANE matmul placement");
        return false;
    }
};

}  // namespace drift::gpu
