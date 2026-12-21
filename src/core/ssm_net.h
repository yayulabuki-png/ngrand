#pragma once
#include "ssm_kernels.h"
#include "ssm_model.h"

namespace pssm {

enum class Kernel { Scalar, AVX2FMA3 };

const char* kernelName(Kernel k);

// The complete Piano-SSM network (4 diagonal complex SSM layers + selected output head) running at the
// model's native sample rate. One instance holds the recurrent state of ONE shared network: all 88 keys
// feed a single 88-channel input vector, exactly like the original model.
// All memory is allocated in init(); run()/beginFrame() never allocate.
class SsmNet {
public:
    bool init(const Model* model, Kernel kernel);
    void reset();  // zero all recurrent state (reference/training-compatible initial condition)
    void resetToZeroInputSteadyState();  // initialise to the fixed point for an all-zero MIDI input
    float zeroInputOutput(int head) const noexcept;

    // Latch the 88-channel input for the next frame (zero-order hold over frameSamples audio samples)
    // and precompute the frame-constant projection of layer 0.
    void beginFrame(const float* u88);

    // Append the current frame's B*u+b projection for a contiguous sample run.
    // Adjacent MIDI frames can then share one bounded kernel invocation.
    void appendFrameSamples(int destinationOffset, int numSamples);

    // Produce n raw model output samples (before de-normalisation) for head `head`.
    void run(int n, int head, float* out);
    // Same network operation as run(), with sample-aligned layer-0 input projections
    // previously written by appendFrameSamples(). n must not exceed kMaxChunk.
    void runBuffered(int n, int head, float* out);

    Kernel kernel() const { return kernel_; }
    const Model* model() const { return model_; }
    // Output rows of layer l (row stride = dOutPad) from the most recent run().
    const float* layerOut(int l) const { return H_[l].get(); }

private:
    void runInternal(int n, int head, float* out, bool useFrameInputSequence);

    const Model* model_ = nullptr;
    Kernel kernel_ = Kernel::Scalar;
    AlignedArray<float> xre_[kMaxLayers], xim_[kMaxLayers];
    AlignedArray<double> xreD_[kMaxLayers], ximD_[kMaxLayers];
    AlignedArray<float> scrBuRe_, scrBuIm_, Xre_, Xim_, S_;
    AlignedArray<float> H_[kMaxLayers];
    AlignedArray<float> bu0Re_, bu0Im_, u_;
    AlignedArray<float> bu0SequenceRe_, bu0SequenceIm_; // [kMaxChunk][stateSize]
    alignas(32) float idleFeatures_[24] = {};
};

}  // namespace pssm
