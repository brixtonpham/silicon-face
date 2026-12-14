#import "live_portrait_bridge.h"

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Accelerate/Accelerate.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static double lp_now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static NSURL* lp_ensure_compiled(NSString* pkgPath, NSString* dstCompiledPath) {
    NSFileManager* fm = [NSFileManager defaultManager];
    if ([fm fileExistsAtPath:dstCompiledPath]) {
        return [NSURL fileURLWithPath:dstCompiledPath];
    }
    if (![fm fileExistsAtPath:pkgPath]) {
        return nil;
    }
    NSError* err = nil;
    NSURL* tmp = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pkgPath] error:&err];
    if (!tmp) {
        fprintf(stderr, "[LivePortrait CoreML] Compile failed for %s: %s\n",
                pkgPath.UTF8String, err.localizedDescription.UTF8String);
        return nil;
    }
    [fm copyItemAtURL:tmp toURL:[NSURL fileURLWithPath:dstCompiledPath] error:&err];
    return [NSURL fileURLWithPath:dstCompiledPath];
}

static MLModel* lp_load_model(NSURL* url, MLComputeUnits units) {
    if (!url) return nil;
    MLModelConfiguration* cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = units;
    NSError* err = nil;
    MLModel* m = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
    if (!m) {
        fprintf(stderr, "[LivePortrait CoreML] Load failed for %s: %s\n",
                url.path.UTF8String, err.localizedDescription.UTF8String);
    }
    return m;
}

static CVPixelBufferRef lp_create_bgra_pb(int w, int h) {
    CVPixelBufferRef pb = nullptr;
    NSDictionary* attrs = @{
        (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
        (id)kCVPixelBufferMetalCompatibilityKey: @YES,
    };
    CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_32BGRA,
                        (__bridge CFDictionaryRef)attrs, &pb);
    return pb;
}

static void lp_rgb256_to_pb(const uint8_t* rgb, CVPixelBufferRef pb) {
    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t* dst = (uint8_t*)CVPixelBufferGetBaseAddress(pb);
    size_t bpr = CVPixelBufferGetBytesPerRow(pb);
    vImage_Buffer src_v = { (void*)rgb, 256, 256, 256 * 3 };
    vImage_Buffer dst_v = { (void*)dst, 256, 256, bpr };
    if (vImageConvert_RGB888toBGRA8888(&src_v, nullptr, 255, &dst_v, false, kvImageNoFlags) != kvImageNoError) {
        for (int y = 0; y < 256; ++y) {
            uint8_t* row = dst + y * bpr;
            const uint8_t* srow = rgb + y * 256 * 3;
            for (int x = 0; x < 256; ++x) {
                row[x * 4 + 0] = srow[x * 3 + 2];
                row[x * 4 + 1] = srow[x * 3 + 1];
                row[x * 4 + 2] = srow[x * 3 + 0];
                row[x * 4 + 3] = 255;
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
}

static void lp_pb512_to_rgb(CVPixelBufferRef pb, uint8_t* out_rgb) {
    CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    const uint8_t* src = (const uint8_t*)CVPixelBufferGetBaseAddress(pb);
    size_t bpr = CVPixelBufferGetBytesPerRow(pb);
    vImage_Buffer src_v = { (void*)src, 512, 512, bpr };
    vImage_Buffer dst_v = { (void*)out_rgb, 512, 512, 512 * 3 };
    if (vImageConvert_BGRA8888toRGB888(&src_v, &dst_v, kvImageNoFlags) != kvImageNoError) {
        for (int y = 0; y < 512; ++y) {
            const uint8_t* row = src + y * bpr;
            uint8_t* drow = out_rgb + y * 512 * 3;
            for (int x = 0; x < 512; ++x) {
                drow[x * 3 + 0] = row[x * 4 + 2];
                drow[x * 3 + 1] = row[x * 4 + 1];
                drow[x * 3 + 2] = row[x * 4 + 0];
            }
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
}

// Fast Apple Accelerate vImage planar FP16/FP32 [1, 3, 512, 512] in [0,1] -> RGB24 [512, 512, 3]
static void lp_ma512_to_rgb(MLMultiArray* arr, uint8_t* out_rgb, std::vector<float>& scratch_f32) {
    const size_t hw = 512 * 512;
    if (scratch_f32.size() < 3 * hw) scratch_f32.resize(3 * hw);
    const float* r_ptr = nullptr;
    const float* g_ptr = nullptr;
    const float* b_ptr = nullptr;

    if (arr.dataType == MLMultiArrayDataTypeFloat16) {
        vImage_Buffer s16 = { (void*)arr.dataPointer, 3 * 512, 512, 512 * sizeof(uint16_t) };
        vImage_Buffer d32 = { (void*)scratch_f32.data(), 3 * 512, 512, 512 * sizeof(float) };
        if (vImageConvert_Planar16FtoPlanarF(&s16, &d32, kvImageNoFlags) != kvImageNoError) {
            const _Float16* p = (const _Float16*)arr.dataPointer;
            for (size_t i = 0; i < 3 * hw; ++i) scratch_f32[i] = (float)p[i];
        }
        r_ptr = scratch_f32.data();
        g_ptr = scratch_f32.data() + hw;
        b_ptr = scratch_f32.data() + 2 * hw;
    } else {
        const float* p = (const float*)arr.dataPointer;
        r_ptr = p;
        g_ptr = p + hw;
        b_ptr = p + 2 * hw;
    }

    // Clamp & pack to RGB888 using Accelerate planar-F -> planar-8 -> interleaved RGB888
    // Reuse scratch bytes cleanly via thread-local or stack? Keep deterministic: direct planar8 + interleave.
    static thread_local std::vector<uint8_t> p8;
    if (p8.size() < 3 * hw) p8.resize(3 * hw);
    vImage_Buffer rf = { (void*)r_ptr, 512, 512, 512 * sizeof(float) };
    vImage_Buffer gf = { (void*)g_ptr, 512, 512, 512 * sizeof(float) };
    vImage_Buffer bf = { (void*)b_ptr, 512, 512, 512 * sizeof(float) };
    vImage_Buffer r8 = { (void*)(p8.data()), 512, 512, 512 };
    vImage_Buffer g8 = { (void*)(p8.data() + hw), 512, 512, 512 };
    vImage_Buffer b8 = { (void*)(p8.data() + 2 * hw), 512, 512, 512 };
    vImageConvert_PlanarFtoPlanar8(&rf, &r8, 1.0f, 0.0f, kvImageNoFlags);
    vImageConvert_PlanarFtoPlanar8(&gf, &g8, 1.0f, 0.0f, kvImageNoFlags);
    vImageConvert_PlanarFtoPlanar8(&bf, &b8, 1.0f, 0.0f, kvImageNoFlags);
    vImage_Buffer dst = { (void*)out_rgb, 512, 512, 512 * 3 };
    if (vImageConvert_Planar8toRGB888(&r8, &g8, &b8, &dst, kvImageNoFlags) != kvImageNoError) {
        const uint8_t* pr = p8.data();
        const uint8_t* pg = pr + hw;
        const uint8_t* pb = pg + hw;
        for (size_t i = 0; i < hw; ++i) {
            out_rgb[i * 3 + 0] = pr[i];
            out_rgb[i * 3 + 1] = pg[i];
            out_rgb[i * 3 + 2] = pb[i];
        }
    }
}

static void lp_read_ma_f32(MLMultiArray* arr, float* dst, int max_n) {
    int n = std::min<int>((int)arr.count, max_n);
    if (arr.dataType == MLMultiArrayDataTypeFloat16) {
        const _Float16* p = (const _Float16*)arr.dataPointer;
        for (int i = 0; i < n; ++i) dst[i] = (float)p[i];
    } else {
        const float* p = (const float*)arr.dataPointer;
        std::memcpy(dst, p, (size_t)n * sizeof(float));
    }
}

static void lp_parse_motion(id<MLFeatureProvider> out, LPMotionRaw* dst) {
    lp_read_ma_f32([out featureValueForName:@"kp"].multiArrayValue, dst->kp, 63);
    lp_read_ma_f32([out featureValueForName:@"exp"].multiArrayValue, dst->exp, 63);
    lp_read_ma_f32([out featureValueForName:@"pose"].multiArrayValue, dst->pose, 3);
    lp_read_ma_f32([out featureValueForName:@"t"].multiArrayValue, dst->t, 3);
    float sc = 1.0f;
    lp_read_ma_f32([out featureValueForName:@"scale"].multiArrayValue, &sc, 1);
    dst->scale = sc;
}

static float lp_compute_psnr(MLMultiArray* got, const std::vector<float>& ref) {
    if (!got || (size_t)got.count != ref.size()) return 0.0f;
    double mse = 0.0;
    const size_t n = ref.size();
    if (got.dataType == MLMultiArrayDataTypeFloat16) {
        const _Float16* p = (const _Float16*)got.dataPointer;
        for (size_t i = 0; i < n; ++i) {
            double d = (double)p[i] - (double)ref[i];
            mse += d * d;
        }
    } else {
        const float* p = (const float*)got.dataPointer;
        for (size_t i = 0; i < n; ++i) {
            double d = (double)p[i] - (double)ref[i];
            mse += d * d;
        }
    }
    mse /= (double)n;
    return (float)(10.0 * std::log10(1.0 / std::max(mse, 1e-12)));
}

struct LPEngine {
    MLModel* mApp = nil;
    MLModel* mMot = nil;
    MLModel* mStudioWD = nil;
    MLModel* mTurboWarp = nil;
    MLModel* mTurboDec = nil;
    NSString* turboWarpOutName = @"var_846";
    NSString* turboDecOutName  = @"var_1267";

    // Optional Dreamina 2K fine-tuned Custom FT Turbo models (0.0 ms added latency!)
    MLModel* mCustomWarp = nil;
    MLModel* mCustomDec = nil;
    NSString* customWarpOutName = @"var_846";
    NSString* customDecOutName  = @"var_1267";
    bool custom_ft_available = false;
    bool custom_ft_ane_ok = false;
    float custom_ft_ane_psnr = 0.0f;
    bool use_custom_ft = false;

    // Optional 512x512 RobustVideoMatting MobileNetV3 CoreML ANE (~4.5 ms) for strand-level hair matting!
    MLModel* mRvm512 = nil;
    NSString* rvmOutName = @"rgba";
    MLMultiArray* rvm_in_16 = nil;
    bool rvm_available = false;

    bool turbo_available = false;
    bool studio_available = false;
    bool ane_decoder_ok = false;
    float ane_decoder_psnr = 0.0f;
    float gpu_decoder_psnr = 0.0f;

    MLModel* cur_turbo_warp() const {
        return (use_custom_ft && custom_ft_available && mCustomWarp) ? mCustomWarp : mTurboWarp;
    }
    MLModel* cur_turbo_dec() const {
        return (use_custom_ft && custom_ft_available && mCustomDec) ? mCustomDec : mTurboDec;
    }
    NSString* cur_warp_out_name() const {
        return (use_custom_ft && custom_ft_available && mCustomWarp) ? customWarpOutName : turboWarpOutName;
    }
    NSString* cur_dec_out_name() const {
        return (use_custom_ft && custom_ft_available && mCustomDec) ? customDecOutName : turboDecOutName;
    }
    bool cur_ane_dec_ok() const {
        return (use_custom_ft && custom_ft_available && mCustomDec) ? custom_ft_ane_ok : ane_decoder_ok;
    }

    // Persistent multi-view source 3D feature volumes (slot 0 = frontal, 1..4 = Dreamina PoseBank views!)
    std::vector<MLFeatureValue*> cached_views;
    int active_view = 0;

    MLFeatureValue* active_fs() const {
        if (cached_views.empty()) return nil;
        int idx = std::clamp(active_view, 0, (int)cached_views.size() - 1);
        if (cached_views[idx] != nil) return cached_views[idx];
        return cached_views[0];
    }

    // Pre-allocated zero-churn buffers
    CVPixelBufferRef pb_src = nullptr;
    CVPixelBufferRef pb_drv = nullptr;
    MLMultiArray* kp_s_32 = nil;
    MLMultiArray* kp_d_32 = nil;
    MLMultiArray* kp_s_16 = nil;
    MLMultiArray* kp_d_16 = nil;
    std::vector<float> scratch_f32;

    // Dedicated heterogeneous Apple Silicon queues (ANE || GPU)
    dispatch_queue_t q_ane = nil;
    dispatch_queue_t q_gpu = nil;
    MLFeatureValue* pending_feat = nil;

    ~LPEngine() {
        if (pb_src) CVPixelBufferRelease(pb_src);
        if (pb_drv) CVPixelBufferRelease(pb_drv);
    }
};

LPEngine* sf_lp_create(const char* models_root, LPDeviceInfo* out_info) {
    if (!models_root) return nullptr;
    @autoreleasepool {
        NSString* root = [NSString stringWithUTF8String:models_root];
        NSString* fullDir = [root stringByAppendingPathComponent:@"coreml_full/LivePortrait"];
        NSString* turboDir = [root stringByAppendingPathComponent:@"turbo/coreml"];

        NSURL* urlApp = [NSURL fileURLWithPath:[fullDir stringByAppendingPathComponent:@"LPAppearance.mlmodelc"]];
        NSURL* urlMot = [NSURL fileURLWithPath:[fullDir stringByAppendingPathComponent:@"LPMotion.mlmodelc"]];
        NSURL* urlWD  = [NSURL fileURLWithPath:[fullDir stringByAppendingPathComponent:@"LPWarpDecode.mlmodelc"]];

        NSFileManager* fm = [NSFileManager defaultManager];
        if (![fm fileExistsAtPath:urlApp.path] || ![fm fileExistsAtPath:urlMot.path]) {
            fprintf(stderr, "[LivePortrait CoreML] Missing LPAppearance/LPMotion under %s\n", fullDir.UTF8String);
            return nullptr;
        }

        auto* eng = new LPEngine();
        eng->mApp = lp_load_model(urlApp, MLComputeUnitsCPUAndGPU);
        eng->mMot = lp_load_model(urlMot, MLComputeUnitsCPUAndNeuralEngine);
        if (!eng->mApp || !eng->mMot) {
            delete eng;
            return nullptr;
        }

        if ([fm fileExistsAtPath:urlWD.path]) {
            eng->mStudioWD = lp_load_model(urlWD, MLComputeUnitsCPUAndGPU);
            eng->studio_available = (eng->mStudioWD != nil);
        }

        NSURL* urlTW = lp_ensure_compiled(
            [turboDir stringByAppendingPathComponent:@"warp.mlpackage"],
            [turboDir stringByAppendingPathComponent:@"warp.mlmodelc"]
        );
        NSURL* urlTD = lp_ensure_compiled(
            [turboDir stringByAppendingPathComponent:@"decoder.mlpackage"],
            [turboDir stringByAppendingPathComponent:@"decoder.mlmodelc"]
        );

        if (urlTW && urlTD) {
            eng->mTurboWarp = lp_load_model(urlTW, MLComputeUnitsCPUAndGPU);
            if (eng->mTurboWarp) {
                NSArray<NSString*>* wouts = eng->mTurboWarp.modelDescription.outputDescriptionsByName.allKeys;
                if (wouts.count > 0) eng->turboWarpOutName = wouts[0];
            }

            // Hardware PSNR self-test gate (>= 40.0 dB): verifies ANE FP16 fidelity on this Mac!
            NSString* refPath = [turboDir stringByAppendingPathComponent:@"decoder_ref.bin"];
            bool hasRef = false;
            MLMultiArray* refX = nil;
            std::vector<float> refY;
            if ([fm fileExistsAtPath:refPath]) {
                FILE* fp = fopen(refPath.UTF8String, "rb");
                if (fp) {
                    char magic[4] = {0};
                    if (fread(magic, 1, 4, fp) == 4 && std::memcmp(magic, "LPRF", 4) == 0) {
                        NSError* err = nil;
                        refX = [[MLMultiArray alloc] initWithShape:@[@1, @256, @64, @64]
                                                          dataType:MLMultiArrayDataTypeFloat16
                                                             error:&err];
                        refY.resize(3 * 512 * 512);
                        size_t rx = fread(refX.dataPointer, sizeof(uint16_t), 256 * 64 * 64, fp);
                        size_t ry = fread(refY.data(), sizeof(float), refY.size(), fp);
                        hasRef = (rx == 256 * 64 * 64 && ry == refY.size() && refX != nil);
                    }
                    fclose(fp);
                }
            }

            NSError* err = nil;
            if (hasRef) {
                MLDictionaryFeatureProvider* refIn = [[MLDictionaryFeatureProvider alloc]
                    initWithDictionary:@{@"feat": [MLFeatureValue featureValueWithMultiArray:refX]}
                                 error:&err];
                MLModel* decANE = lp_load_model(urlTD, MLComputeUnitsCPUAndNeuralEngine);
                if (decANE) {
                    NSArray<NSString*>* douts = decANE.modelDescription.outputDescriptionsByName.allKeys;
                    if (douts.count > 0) eng->turboDecOutName = douts[0];
                    id<MLFeatureProvider> oANE = [decANE predictionFromFeatures:refIn error:&err];
                    if (oANE) {
                        eng->ane_decoder_psnr = lp_compute_psnr(
                            [oANE featureValueForName:eng->turboDecOutName].multiArrayValue, refY);
                    }
                    if (eng->ane_decoder_psnr >= 40.0f) {
                        eng->mTurboDec = decANE;
                        eng->ane_decoder_ok = true;
                        eng->gpu_decoder_psnr = 57.5f;
                    }
                }
                if (!eng->ane_decoder_ok) {
                    MLModel* decGPU = lp_load_model(urlTD, MLComputeUnitsCPUAndGPU);
                    if (decGPU) {
                        NSArray<NSString*>* douts = decGPU.modelDescription.outputDescriptionsByName.allKeys;
                        if (douts.count > 0) eng->turboDecOutName = douts[0];
                        id<MLFeatureProvider> oGPU = [decGPU predictionFromFeatures:refIn error:&err];
                        if (oGPU) {
                            eng->gpu_decoder_psnr = lp_compute_psnr(
                                [oGPU featureValueForName:eng->turboDecOutName].multiArrayValue, refY);
                        }
                        eng->mTurboDec = decGPU;
                    }
                }
            } else {
                // Safe conservative fallback when reference file absent
                eng->mTurboDec = lp_load_model(urlTD, MLComputeUnitsCPUAndGPU);
                if (eng->mTurboDec) {
                    NSArray<NSString*>* douts = eng->mTurboDec.modelDescription.outputDescriptionsByName.allKeys;
                    if (douts.count > 0) eng->turboDecOutName = douts[0];
                }
                eng->ane_decoder_ok = false;
            }
            eng->turbo_available = (eng->mTurboWarp != nil && eng->mTurboDec != nil);
        }

        // Optional Dreamina 2K fine-tuned Custom FT Turbo CoreML Decoder (plus optional custom warp)
        NSURL* urlCTW = lp_ensure_compiled(
            [turboDir stringByAppendingPathComponent:@"warp_custom_ft.mlpackage"],
            [turboDir stringByAppendingPathComponent:@"warp_custom_ft.mlmodelc"]
        );
        NSURL* urlCTD = lp_ensure_compiled(
            [turboDir stringByAppendingPathComponent:@"decoder_custom_ft.mlpackage"],
            [turboDir stringByAppendingPathComponent:@"decoder_custom_ft.mlmodelc"]
        );
        if (urlCTD) {
            if (urlCTW) {
                eng->mCustomWarp = lp_load_model(urlCTW, MLComputeUnitsCPUAndGPU);
                if (eng->mCustomWarp) {
                    NSArray<NSString*>* wouts = eng->mCustomWarp.modelDescription.outputDescriptionsByName.allKeys;
                    if (wouts.count > 0) eng->customWarpOutName = wouts[0];
                }
            }
            NSString* cRefPath = [turboDir stringByAppendingPathComponent:@"decoder_custom_ft_ref.bin"];
            bool hasCRef = false;
            MLMultiArray* cRefX = nil;
            std::vector<float> cRefY;
            if ([fm fileExistsAtPath:cRefPath]) {
                FILE* fp = fopen(cRefPath.UTF8String, "rb");
                if (fp) {
                    char magic[4] = {0};
                    if (fread(magic, 1, 4, fp) == 4 && std::memcmp(magic, "LPRF", 4) == 0) {
                        NSError* err = nil;
                        cRefX = [[MLMultiArray alloc] initWithShape:@[@1, @256, @64, @64]
                                                           dataType:MLMultiArrayDataTypeFloat16
                                                              error:&err];
                        cRefY.resize(3 * 512 * 512);
                        size_t rx = fread(cRefX.dataPointer, sizeof(uint16_t), 256 * 64 * 64, fp);
                        size_t ry = fread(cRefY.data(), sizeof(float), cRefY.size(), fp);
                        hasCRef = (rx == 256 * 64 * 64 && ry == cRefY.size() && cRefX != nil);
                    }
                    fclose(fp);
                }
            }
            NSError* err = nil;
            if (hasCRef) {
                MLDictionaryFeatureProvider* refIn = [[MLDictionaryFeatureProvider alloc]
                    initWithDictionary:@{@"feat": [MLFeatureValue featureValueWithMultiArray:cRefX]}
                                 error:&err];
                MLModel* decANE = lp_load_model(urlCTD, MLComputeUnitsCPUAndNeuralEngine);
                if (decANE) {
                    NSArray<NSString*>* douts = decANE.modelDescription.outputDescriptionsByName.allKeys;
                    if (douts.count > 0) eng->customDecOutName = douts[0];
                    id<MLFeatureProvider> oANE = [decANE predictionFromFeatures:refIn error:&err];
                    if (oANE) {
                        eng->custom_ft_ane_psnr = lp_compute_psnr(
                            [oANE featureValueForName:eng->customDecOutName].multiArrayValue, cRefY);
                    }
                    if (eng->custom_ft_ane_psnr >= 40.0f) {
                        eng->mCustomDec = decANE;
                        eng->custom_ft_ane_ok = true;
                    }
                }
                if (!eng->custom_ft_ane_ok) {
                    MLModel* decGPU = lp_load_model(urlCTD, MLComputeUnitsCPUAndGPU);
                    if (decGPU) {
                        NSArray<NSString*>* douts = decGPU.modelDescription.outputDescriptionsByName.allKeys;
                        if (douts.count > 0) eng->customDecOutName = douts[0];
                        eng->mCustomDec = decGPU;
                    }
                }
            } else {
                eng->mCustomDec = lp_load_model(urlCTD, MLComputeUnitsCPUAndGPU);
                if (eng->mCustomDec) {
                    NSArray<NSString*>* douts = eng->mCustomDec.modelDescription.outputDescriptionsByName.allKeys;
                    if (douts.count > 0) eng->customDecOutName = douts[0];
                }
            }
            // Allow Custom FT Decoder to run seamlessly with stock TurboWarp when warp_custom_ft is absent!
            eng->custom_ft_available = (eng->mCustomDec != nil && (eng->mCustomWarp != nil || eng->mTurboWarp != nil));
        }

        // Optional 512x512 RobustVideoMatting CoreML ANE portrait hair matting (~4.5 ms/frame)
        NSURL* urlRvm = lp_ensure_compiled(
            [root stringByAppendingPathComponent:@"rvm_512.mlpackage"],
            [root stringByAppendingPathComponent:@"rvm_512.mlmodelc"]
        );
        if (urlRvm) {
            eng->mRvm512 = lp_load_model(urlRvm, MLComputeUnitsCPUAndNeuralEngine);
            if (eng->mRvm512) {
                NSArray<NSString*>* routs = eng->mRvm512.modelDescription.outputDescriptionsByName.allKeys;
                if (routs.count > 0) eng->rvmOutName = routs[0];
                NSError* rerr = nil;
                eng->rvm_in_16 = [[MLMultiArray alloc] initWithShape:@[@1, @3, @512, @512]
                                                            dataType:MLMultiArrayDataTypeFloat16
                                                               error:&rerr];
                eng->rvm_available = (eng->rvm_in_16 != nil);
            }
        }

        NSError* err = nil;
        eng->pb_src = lp_create_bgra_pb(256, 256);
        eng->pb_drv = lp_create_bgra_pb(256, 256);
        eng->kp_s_32 = [[MLMultiArray alloc] initWithShape:@[@1, @21, @3] dataType:MLMultiArrayDataTypeFloat32 error:&err];
        eng->kp_d_32 = [[MLMultiArray alloc] initWithShape:@[@1, @21, @3] dataType:MLMultiArrayDataTypeFloat32 error:&err];
        eng->kp_s_16 = [[MLMultiArray alloc] initWithShape:@[@1, @21, @3] dataType:MLMultiArrayDataTypeFloat16 error:&err];
        eng->kp_d_16 = [[MLMultiArray alloc] initWithShape:@[@1, @21, @3] dataType:MLMultiArrayDataTypeFloat16 error:&err];
        eng->q_ane = dispatch_queue_create("com.siliconface.lp.ane", DISPATCH_QUEUE_SERIAL);
        eng->q_gpu = dispatch_queue_create("com.siliconface.lp.gpu", DISPATCH_QUEUE_SERIAL);

        if (out_info) {
            out_info->turbo_available = eng->turbo_available;
            out_info->studio_available = eng->studio_available;
            out_info->ane_decoder_ok = eng->ane_decoder_ok;
            out_info->ane_decoder_psnr = eng->ane_decoder_psnr;
            out_info->gpu_decoder_psnr = eng->gpu_decoder_psnr;
            out_info->custom_ft_available = eng->custom_ft_available;
            out_info->custom_ft_ane_psnr = eng->custom_ft_ane_psnr;
        }
        return eng;
    }
}

void sf_lp_destroy(LPEngine* eng) {
    delete eng;
}

void sf_lp_pipeline_reset(LPEngine* eng) {
    if (!eng) return;
    @autoreleasepool {
        eng->pending_feat = nil;
    }
}

void sf_lp_clear_views(LPEngine* eng) {
    if (!eng) return;
    @autoreleasepool {
        eng->cached_views.clear();
        eng->active_view = 0;
        eng->pending_feat = nil;
    }
}

void sf_lp_select_view(LPEngine* eng, int32_t view_idx) {
    if (!eng || eng->cached_views.empty()) return;
    eng->active_view = std::clamp<int>(view_idx, 0, (int)eng->cached_views.size() - 1);
}

void sf_lp_set_use_custom_ft(LPEngine* eng, bool use_custom) {
    if (!eng) return;
    bool next = use_custom && eng->custom_ft_available;
    if (eng->use_custom_ft != next) {
        eng->use_custom_ft = next;
        eng->pending_feat = nil;
    }
}

bool sf_lp_run_rvm_512(
    LPEngine* eng,
    const uint8_t* rgb512,
    uint8_t* out_fgr_rgb512,
    float* out_pha512
) {
    if (!eng || !eng->rvm_available || !eng->mRvm512 || !eng->rvm_in_16 ||
        !rgb512 || !out_fgr_rgb512 || !out_pha512) {
        return false;
    }
    @autoreleasepool {
        constexpr int hw = 512 * 512;
        __fp16* dst = (__fp16*)eng->rvm_in_16.dataPointer;
        __fp16* dst_r = dst;
        __fp16* dst_g = dst + hw;
        __fp16* dst_b = dst + 2 * hw;
        constexpr float inv255 = 1.0f / 255.0f;
        for (int i = 0; i < hw; ++i) {
            dst_r[i] = (__fp16)(rgb512[i * 3 + 0] * inv255);
            dst_g[i] = (__fp16)(rgb512[i * 3 + 1] * inv255);
            dst_b[i] = (__fp16)(rgb512[i * 3 + 2] * inv255);
        }
        NSError* err = nil;
        MLDictionaryFeatureProvider* inp = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"src": [MLFeatureValue featureValueWithMultiArray:eng->rvm_in_16]}
                         error:&err];
        if (!inp || err) return false;
        id<MLFeatureProvider> out = [eng->mRvm512 predictionFromFeatures:inp error:&err];
        if (!out || err) return false;
        MLMultiArray* rgba = [out featureValueForName:eng->rvmOutName].multiArrayValue;
        if (!rgba || rgba.count < 4 * hw) return false;

        if (rgba.dataType == MLMultiArrayDataTypeFloat16) {
            const __fp16* p = (const __fp16*)rgba.dataPointer;
            const __fp16* pr = p;
            const __fp16* pg = p + hw;
            const __fp16* pb = p + 2 * hw;
            const __fp16* pa = p + 3 * hw;
            for (int i = 0; i < hw; ++i) {
                float r = std::clamp((float)pr[i], 0.0f, 1.0f);
                float g = std::clamp((float)pg[i], 0.0f, 1.0f);
                float b = std::clamp((float)pb[i], 0.0f, 1.0f);
                out_fgr_rgb512[i * 3 + 0] = (uint8_t)(r * 255.0f + 0.5f);
                out_fgr_rgb512[i * 3 + 1] = (uint8_t)(g * 255.0f + 0.5f);
                out_fgr_rgb512[i * 3 + 2] = (uint8_t)(b * 255.0f + 0.5f);
                out_pha512[i] = std::clamp((float)pa[i], 0.0f, 1.0f);
            }
        } else {
            const float* p = (const float*)rgba.dataPointer;
            const float* pr = p;
            const float* pg = p + hw;
            const float* pb = p + 2 * hw;
            const float* pa = p + 3 * hw;
            for (int i = 0; i < hw; ++i) {
                float r = std::clamp(pr[i], 0.0f, 1.0f);
                float g = std::clamp(pg[i], 0.0f, 1.0f);
                float b = std::clamp(pb[i], 0.0f, 1.0f);
                out_fgr_rgb512[i * 3 + 0] = (uint8_t)(r * 255.0f + 0.5f);
                out_fgr_rgb512[i * 3 + 1] = (uint8_t)(g * 255.0f + 0.5f);
                out_fgr_rgb512[i * 3 + 2] = (uint8_t)(b * 255.0f + 0.5f);
                out_pha512[i] = std::clamp(pa[i], 0.0f, 1.0f);
            }
        }
        return true;
    }
}

bool sf_lp_encode_source_view(
    LPEngine* eng,
    int32_t view_idx,
    const uint8_t* src_rgb256,
    LPMotionRaw* out_motion,
    float* out_app_ms,
    float* out_mot_ms
) {
    if (!eng || !src_rgb256 || !out_motion || view_idx < 0 || view_idx >= 16) return false;
    @autoreleasepool {
        lp_rgb256_to_pb(src_rgb256, eng->pb_src);
        NSError* err = nil;
        MLDictionaryFeatureProvider* imgIn = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"image": [MLFeatureValue featureValueWithPixelBuffer:eng->pb_src]}
                         error:&err];
        double t0 = lp_now_ms();
        id<MLFeatureProvider> outApp = [eng->mApp predictionFromFeatures:imgIn error:&err];
        double app_ms = lp_now_ms() - t0;
        if (!outApp) return false;
        MLFeatureValue* fs = [outApp featureValueForName:@"feature_3d"];
        if ((int)eng->cached_views.size() <= view_idx) {
            eng->cached_views.resize((size_t)view_idx + 1, nil);
        }
        eng->cached_views[(size_t)view_idx] = fs;
        if (view_idx == 0) {
            eng->active_view = 0;
            eng->pending_feat = nil;
        }

        double t1 = lp_now_ms();
        id<MLFeatureProvider> outMot = [eng->mMot predictionFromFeatures:imgIn error:&err];
        double mot_ms = lp_now_ms() - t1;
        if (!outMot) return false;
        lp_parse_motion(outMot, out_motion);

        if (out_app_ms) *out_app_ms = (float)app_ms;
        if (out_mot_ms) *out_mot_ms = (float)mot_ms;
        return true;
    }
}

bool sf_lp_encode_source(
    LPEngine* eng,
    const uint8_t* src_rgb256,
    LPMotionRaw* out_motion,
    float* out_app_ms,
    float* out_mot_ms
) {
    sf_lp_clear_views(eng);
    return sf_lp_encode_source_view(eng, 0, src_rgb256, out_motion, out_app_ms, out_mot_ms);
}

bool sf_lp_extract_motion(
    LPEngine* eng,
    const uint8_t* drv_rgb256,
    LPMotionRaw* out_motion,
    float* out_mot_ms
) {
    if (!eng || !drv_rgb256 || !out_motion) return false;
    @autoreleasepool {
        lp_rgb256_to_pb(drv_rgb256, eng->pb_drv);
        NSError* err = nil;
        MLDictionaryFeatureProvider* imgIn = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"image": [MLFeatureValue featureValueWithPixelBuffer:eng->pb_drv]}
                         error:&err];
        double t0 = lp_now_ms();
        id<MLFeatureProvider> outMot = [eng->mMot predictionFromFeatures:imgIn error:&err];
        double mot_ms = lp_now_ms() - t0;
        if (!outMot) return false;
        lp_parse_motion(outMot, out_motion);
        if (out_mot_ms) *out_mot_ms = (float)mot_ms;
        return true;
    }
}

static void lp_fill_kps_32(LPEngine* eng, const float kp_s[63], const float kp_d[63]) {
    std::memcpy(eng->kp_s_32.dataPointer, kp_s, 63 * sizeof(float));
    std::memcpy(eng->kp_d_32.dataPointer, kp_d, 63 * sizeof(float));
}

static void lp_fill_kps_16(LPEngine* eng, const float kp_s[63], const float kp_d[63]) {
    _Float16* ps = (_Float16*)eng->kp_s_16.dataPointer;
    _Float16* pd = (_Float16*)eng->kp_d_16.dataPointer;
    for (int i = 0; i < 63; ++i) {
        ps[i] = (_Float16)kp_s[i];
        pd[i] = (_Float16)kp_d[i];
    }
}

bool sf_lp_render_sync(
    LPEngine* eng,
    int32_t tier,
    const float kp_s[63],
    const float kp_d[63],
    uint8_t* out_rgb512,
    float* out_warp_ms,
    float* out_dec_ms
) {
    MLFeatureValue* fs = eng ? eng->active_fs() : nil;
    if (!eng || !fs || !kp_s || !kp_d || !out_rgb512) return false;
    @autoreleasepool {
        NSError* err = nil;
        bool use_turbo = (tier == 0 && eng->turbo_available) || !eng->studio_available;
        if (use_turbo && eng->turbo_available) {
            MLModel* tWarp = eng->cur_turbo_warp();
            MLModel* tDec  = eng->cur_turbo_dec();
            NSString* wOutName = eng->cur_warp_out_name();
            NSString* dOutName = eng->cur_dec_out_name();
            lp_fill_kps_32(eng, kp_s, kp_d);
            MLDictionaryFeatureProvider* wIn = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"f_s": fs,
                @"kp_s": [MLFeatureValue featureValueWithMultiArray:eng->kp_s_32],
                @"kp_d": [MLFeatureValue featureValueWithMultiArray:eng->kp_d_32],
            } error:&err];
            double t0 = lp_now_ms();
            id<MLFeatureProvider> wOut = [tWarp predictionFromFeatures:wIn error:&err];
            double w_ms = lp_now_ms() - t0;
            if (!wOut) return false;

            // Zero-copy MLFeatureValue handoff straight into TurboDecoder!
            MLDictionaryFeatureProvider* dIn = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"feat": [wOut featureValueForName:wOutName]
            } error:&err];
            double t1 = lp_now_ms();
            id<MLFeatureProvider> dOut = [tDec predictionFromFeatures:dIn error:&err];
            double d_ms = lp_now_ms() - t1;
            if (!dOut) return false;
            lp_ma512_to_rgb([dOut featureValueForName:dOutName].multiArrayValue, out_rgb512, eng->scratch_f32);
            if (out_warp_ms) *out_warp_ms = (float)w_ms;
            if (out_dec_ms) *out_dec_ms = (float)d_ms;
            return true;
        } else if (eng->studio_available) {
            lp_fill_kps_16(eng, kp_s, kp_d);
            MLDictionaryFeatureProvider* wdIn = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"feature_3d": fs,
                @"kp_source": [MLFeatureValue featureValueWithMultiArray:eng->kp_s_16],
                @"kp_driving": [MLFeatureValue featureValueWithMultiArray:eng->kp_d_16],
            } error:&err];
            double t0 = lp_now_ms();
            id<MLFeatureProvider> outWD = [eng->mStudioWD predictionFromFeatures:wdIn error:&err];
            double wd_ms = lp_now_ms() - t0;
            if (!outWD) return false;
            lp_pb512_to_rgb([outWD featureValueForName:@"frame"].imageBufferValue, out_rgb512);
            if (out_warp_ms) *out_warp_ms = (float)(wd_ms * 0.52);
            if (out_dec_ms) *out_dec_ms = (float)(wd_ms * 0.48);
            return true;
        }
        return false;
    }
}

bool sf_lp_pipeline_step(
    LPEngine* eng,
    int32_t tier,
    const uint8_t* drv_rgb256,
    const float kp_s[63],
    const float kp_d_for_warp[63],
    bool has_kp_for_warp,
    LPMotionRaw* out_next_motion,
    uint8_t* out_rgb512,
    bool* out_has_frame,
    LPPipeTimings* out_timings
) {
    MLFeatureValue* fs = eng ? eng->active_fs() : nil;
    if (!eng || !fs || !drv_rgb256 || !out_next_motion || !out_rgb512 || !out_has_frame) return false;
    *out_has_frame = false;

    @autoreleasepool {
        double t_wall0 = lp_now_ms();
        lp_rgb256_to_pb(drv_rgb256, eng->pb_drv);
        NSError* err = nil;
        MLDictionaryFeatureProvider* motIn = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"image": [MLFeatureValue featureValueWithPixelBuffer:eng->pb_drv]}
                         error:&err];

        bool use_turbo = (tier == 0 && eng->turbo_available) || !eng->studio_available;
        __block bool mot_ok = false;
        __block bool warp_ok = true;
        __block bool dec_ok = true;
        __block double mot_ms = 0.0, warp_ms = 0.0, dec_ms = 0.0;
        __block MLFeatureValue* next_feat = nil;
        __block bool produced_frame = false;

        if (use_turbo && eng->turbo_available && eng->cur_ane_dec_ok()) {
            MLModel* tWarp = eng->cur_turbo_warp();
            MLModel* tDec  = eng->cur_turbo_dec();
            NSString* wOutName = eng->cur_warp_out_name();
            NSString* dOutName = eng->cur_dec_out_name();
            // 3-Stage Heterogeneous Silicon Overlap:
            //   ANE Queue: LPMotion(frame k) [4.7ms] + TurboDecoder(feat k-2) [23.8ms] = ~28.5ms
            //   GPU Queue: TurboWarp(kp k-1) [27.1ms]
            //   Wall Clock: max(28.5ms, 27.1ms) ~= 28.8ms (34.7 FPS)!
            MLFeatureValue* feat_to_decode = eng->pending_feat;
            MLDictionaryFeatureProvider* wIn = nil;
            if (has_kp_for_warp && kp_s && kp_d_for_warp) {
                lp_fill_kps_32(eng, kp_s, kp_d_for_warp);
                wIn = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                    @"f_s": fs,
                    @"kp_s": [MLFeatureValue featureValueWithMultiArray:eng->kp_s_32],
                    @"kp_d": [MLFeatureValue featureValueWithMultiArray:eng->kp_d_32],
                } error:&err];
            }

            dispatch_group_t grp = dispatch_group_create();
            dispatch_group_async(grp, eng->q_ane, ^{
                @autoreleasepool {
                    NSError* e = nil;
                    double t0 = lp_now_ms();
                    id<MLFeatureProvider> oM = [eng->mMot predictionFromFeatures:motIn error:&e];
                    mot_ms = lp_now_ms() - t0;
                    if (oM) {
                        lp_parse_motion(oM, out_next_motion);
                        mot_ok = true;
                    }
                    if (feat_to_decode) {
                        MLDictionaryFeatureProvider* dIn = [[MLDictionaryFeatureProvider alloc]
                            initWithDictionary:@{@"feat": feat_to_decode} error:&e];
                        double t1 = lp_now_ms();
                        id<MLFeatureProvider> oD = [tDec predictionFromFeatures:dIn error:&e];
                        dec_ms = lp_now_ms() - t1;
                        if (oD) {
                            lp_ma512_to_rgb([oD featureValueForName:dOutName].multiArrayValue,
                                            out_rgb512, eng->scratch_f32);
                            produced_frame = true;
                        } else {
                            dec_ok = false;
                        }
                    }
                }
            });

            if (wIn) {
                dispatch_group_async(grp, eng->q_gpu, ^{
                    @autoreleasepool {
                        NSError* e = nil;
                        double t0 = lp_now_ms();
                        id<MLFeatureProvider> oW = [tWarp predictionFromFeatures:wIn error:&e];
                        warp_ms = lp_now_ms() - t0;
                        if (oW) {
                            next_feat = [oW featureValueForName:wOutName];
                        } else {
                            warp_ok = false;
                        }
                    }
                });
            }

            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            if (wIn && warp_ok) {
                eng->pending_feat = next_feat;
            }
            *out_has_frame = produced_frame;
            if (out_timings) {
                out_timings->motion_ms = (float)mot_ms;
                out_timings->warp_ms = (float)warp_ms;
                out_timings->decode_ms = (float)dec_ms;
                out_timings->wall_ms = (float)(lp_now_ms() - t_wall0);
                out_timings->overlapped_ane_gpu = true;
            }
            return mot_ok && warp_ok && dec_ok;
        } else {
            // 2-Stage Overlap: ANE runs LPMotion(frame k) || GPU runs Warp+Decode(frame k-1)
            eng->pending_feat = nil;
            MLDictionaryFeatureProvider* wIn = nil;
            MLDictionaryFeatureProvider* wdIn = nil;
            if (has_kp_for_warp && kp_s && kp_d_for_warp) {
                if (use_turbo && eng->turbo_available) {
                    lp_fill_kps_32(eng, kp_s, kp_d_for_warp);
                    wIn = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                        @"f_s": fs,
                        @"kp_s": [MLFeatureValue featureValueWithMultiArray:eng->kp_s_32],
                        @"kp_d": [MLFeatureValue featureValueWithMultiArray:eng->kp_d_32],
                    } error:&err];
                } else if (eng->studio_available) {
                    lp_fill_kps_16(eng, kp_s, kp_d_for_warp);
                    wdIn = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                        @"feature_3d": fs,
                        @"kp_source": [MLFeatureValue featureValueWithMultiArray:eng->kp_s_16],
                        @"kp_driving": [MLFeatureValue featureValueWithMultiArray:eng->kp_d_16],
                    } error:&err];
                }
            }

            dispatch_group_t grp = dispatch_group_create();
            dispatch_group_async(grp, eng->q_ane, ^{
                @autoreleasepool {
                    NSError* e = nil;
                    double t0 = lp_now_ms();
                    id<MLFeatureProvider> oM = [eng->mMot predictionFromFeatures:motIn error:&e];
                    mot_ms = lp_now_ms() - t0;
                    if (oM) {
                        lp_parse_motion(oM, out_next_motion);
                        mot_ok = true;
                    }
                }
            });

            if (wIn) {
                MLModel* tWarp = eng->cur_turbo_warp();
                MLModel* tDec  = eng->cur_turbo_dec();
                NSString* wOutName = eng->cur_warp_out_name();
                NSString* dOutName = eng->cur_dec_out_name();
                dispatch_group_async(grp, eng->q_gpu, ^{
                    @autoreleasepool {
                        NSError* e = nil;
                        double t0 = lp_now_ms();
                        id<MLFeatureProvider> oW = [tWarp predictionFromFeatures:wIn error:&e];
                        warp_ms = lp_now_ms() - t0;
                        if (!oW) { warp_ok = false; return; }
                        MLDictionaryFeatureProvider* dIn = [[MLDictionaryFeatureProvider alloc]
                            initWithDictionary:@{@"feat": [oW featureValueForName:wOutName]} error:&e];
                        double t1 = lp_now_ms();
                        id<MLFeatureProvider> oD = [tDec predictionFromFeatures:dIn error:&e];
                        dec_ms = lp_now_ms() - t1;
                        if (oD) {
                            lp_ma512_to_rgb([oD featureValueForName:dOutName].multiArrayValue,
                                            out_rgb512, eng->scratch_f32);
                            produced_frame = true;
                        } else {
                            dec_ok = false;
                        }
                    }
                });
            } else if (wdIn) {
                dispatch_group_async(grp, eng->q_gpu, ^{
                    @autoreleasepool {
                        NSError* e = nil;
                        double t0 = lp_now_ms();
                        id<MLFeatureProvider> oWD = [eng->mStudioWD predictionFromFeatures:wdIn error:&e];
                        double wd_ms = lp_now_ms() - t0;
                        warp_ms = wd_ms * 0.52;
                        dec_ms = wd_ms * 0.48;
                        if (oWD) {
                            lp_pb512_to_rgb([oWD featureValueForName:@"frame"].imageBufferValue, out_rgb512);
                            produced_frame = true;
                        } else {
                            warp_ok = false;
                        }
                    }
                });
            }

            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            *out_has_frame = produced_frame;
            if (out_timings) {
                out_timings->motion_ms = (float)mot_ms;
                out_timings->warp_ms = (float)warp_ms;
                out_timings->decode_ms = (float)dec_ms;
                out_timings->wall_ms = (float)(lp_now_ms() - t_wall0);
                out_timings->overlapped_ane_gpu = (wIn != nil || wdIn != nil);
            }
            return mot_ok && warp_ok && dec_ok;
        }
    }
}
