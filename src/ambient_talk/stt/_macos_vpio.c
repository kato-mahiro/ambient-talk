/*
 * Minimal lock-free macOS CoreAudio VoiceProcessingIO duplex bridge.
 *
 * Runs Apple's native kAudioUnitSubType_VoiceProcessingIO (hardware-assisted AEC + AGC)
 * in full-duplex mono float32 mode so TTS playback on Bus 0 serves as the exact acoustic
 * reference subtracted from microphone capture on Bus 1.
 *
 * All real-time AudioUnit callbacks touch only lock-free SPSC ring buffers (zero Python
 * GIL interaction, zero heap allocation inside callbacks).
 */

#include <AudioToolbox/AudioToolbox.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define RING_CAP 262144  /* ~5.46s at 48 kHz (must be power of 2) */
#define RING_MASK (RING_CAP - 1)
#define MAX_CALLBACK_FRAMES 8192

typedef struct {
    float data[RING_CAP];
    _Atomic uint32_t head;
    _Atomic uint32_t tail;
} RingBuf;

static uint32_t ring_write(RingBuf *r, const float *src, uint32_t count) {
    uint32_t head = atomic_load_explicit(&r->head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&r->tail, memory_order_acquire);
    uint32_t free_space = RING_CAP - (head - tail);
    if (count > free_space) {
        count = free_space;
    }
    for (uint32_t i = 0; i < count; i++) {
        r->data[(head + i) & RING_MASK] = src[i];
    }
    atomic_store_explicit(&r->head, head + count, memory_order_release);
    return count;
}

static uint32_t ring_read(RingBuf *r, float *dst, uint32_t count) {
    uint32_t tail = atomic_load_explicit(&r->tail, memory_order_relaxed);
    uint32_t head = atomic_load_explicit(&r->head, memory_order_acquire);
    uint32_t avail = head - tail;
    if (count > avail) {
        count = avail;
    }
    for (uint32_t i = 0; i < count; i++) {
        dst[i] = r->data[(tail + i) & RING_MASK];
    }
    atomic_store_explicit(&r->tail, tail + count, memory_order_release);
    return count;
}

static uint32_t ring_available(const RingBuf *r) {
    uint32_t head = atomic_load_explicit(&r->head, memory_order_acquire);
    uint32_t tail = atomic_load_explicit(&r->tail, memory_order_acquire);
    return head - tail;
}

typedef struct {
    AudioComponentInstance unit;
    double sample_rate;
    RingBuf mic_ring;
    RingBuf spk_ring;
    _Atomic int clear_spk;
    _Atomic int clear_mic;
    _Atomic uint64_t mic_callbacks;
    _Atomic uint64_t spk_callbacks;
    float input_scratch[MAX_CALLBACK_FRAMES];
    int running;
} VpioContext;

static OSStatus render_callback(
    void *inRefCon,
    AudioUnitRenderActionFlags *ioActionFlags,
    const AudioTimeStamp *inTimeStamp,
    UInt32 inBusNumber,
    UInt32 inNumberFrames,
    AudioBufferList *ioData
) {
    (void)ioActionFlags;
    (void)inTimeStamp;
    (void)inBusNumber;
    VpioContext *ctx = (VpioContext *)inRefCon;
    atomic_fetch_add_explicit(&ctx->spk_callbacks, 1, memory_order_relaxed);

    if (atomic_exchange_explicit(&ctx->clear_spk, 0, memory_order_acq_rel)) {
        uint32_t head = atomic_load_explicit(&ctx->spk_ring.head, memory_order_acquire);
        atomic_store_explicit(&ctx->spk_ring.tail, head, memory_order_release);
    }

    if (ioData->mNumberBuffers == 0) {
        return noErr;
    }
    float *out = (float *)ioData->mBuffers[0].mData;
    uint32_t got = ring_read(&ctx->spk_ring, out, inNumberFrames);
    if (got < inNumberFrames) {
        memset(out + got, 0, (inNumberFrames - got) * sizeof(float));
    }
    for (UInt32 b = 1; b < ioData->mNumberBuffers; b++) {
        memcpy(ioData->mBuffers[b].mData, out, inNumberFrames * sizeof(float));
    }
    return noErr;
}

static OSStatus input_callback(
    void *inRefCon,
    AudioUnitRenderActionFlags *ioActionFlags,
    const AudioTimeStamp *inTimeStamp,
    UInt32 inBusNumber,
    UInt32 inNumberFrames,
    AudioBufferList *ioData
) {
    (void)ioData;
    VpioContext *ctx = (VpioContext *)inRefCon;
    atomic_fetch_add_explicit(&ctx->mic_callbacks, 1, memory_order_relaxed);

    if (atomic_exchange_explicit(&ctx->clear_mic, 0, memory_order_acq_rel)) {
        uint32_t tail = atomic_load_explicit(&ctx->mic_ring.tail, memory_order_acquire);
        atomic_store_explicit(&ctx->mic_ring.head, tail, memory_order_release);
    }

    if (inNumberFrames == 0 || inNumberFrames > MAX_CALLBACK_FRAMES) {
        return noErr;
    }

    AudioBufferList abl;
    abl.mNumberBuffers = 1;
    abl.mBuffers[0].mNumberChannels = 1;
    abl.mBuffers[0].mDataByteSize = inNumberFrames * sizeof(float);
    abl.mBuffers[0].mData = ctx->input_scratch;

    OSStatus err = AudioUnitRender(
        ctx->unit, ioActionFlags, inTimeStamp, inBusNumber, inNumberFrames, &abl
    );
    if (err == noErr) {
        ring_write(&ctx->mic_ring, ctx->input_scratch, inNumberFrames);
    }
    return noErr;
}

VpioContext *vpio_create_and_start(double sample_rate, int *out_err) {
    if (out_err) *out_err = 0;

    AudioComponentDescription desc;
    memset(&desc, 0, sizeof(desc));
    desc.componentType = kAudioUnitType_Output;
    desc.componentSubType = kAudioUnitSubType_VoiceProcessingIO;
    desc.componentManufacturer = kAudioUnitManufacturer_Apple;

    AudioComponent comp = AudioComponentFindNext(NULL, &desc);
    if (!comp) {
        if (out_err) *out_err = -1;
        return NULL;
    }

    VpioContext *ctx = (VpioContext *)calloc(1, sizeof(VpioContext));
    if (!ctx) {
        if (out_err) *out_err = -2;
        return NULL;
    }
    ctx->sample_rate = sample_rate;

    OSStatus err = AudioComponentInstanceNew(comp, &ctx->unit);
    if (err != noErr) {
        if (out_err) *out_err = (int)err;
        free(ctx);
        return NULL;
    }

    UInt32 one = 1;
    AudioUnitSetProperty(
        ctx->unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Input, 1, &one, sizeof(one)
    );
    AudioUnitSetProperty(
        ctx->unit, kAudioOutputUnitProperty_EnableIO, kAudioUnitScope_Output, 0, &one, sizeof(one)
    );

    AudioStreamBasicDescription fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.mSampleRate = sample_rate;
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mFramesPerPacket = 1;
    fmt.mChannelsPerFrame = 1;
    fmt.mBitsPerChannel = 32;
    fmt.mBytesPerFrame = 4;
    fmt.mBytesPerPacket = 4;

    err = AudioUnitSetProperty(
        ctx->unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 1, &fmt, sizeof(fmt)
    );
    if (err != noErr) {
        if (out_err) *out_err = (int)err;
        AudioComponentInstanceDispose(ctx->unit);
        free(ctx);
        return NULL;
    }

    err = AudioUnitSetProperty(
        ctx->unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &fmt, sizeof(fmt)
    );
    if (err != noErr) {
        if (out_err) *out_err = (int)err;
        AudioComponentInstanceDispose(ctx->unit);
        free(ctx);
        return NULL;
    }

    /* Enable Apple VoiceProcessing AEC and AGC */
    UInt32 zero = 0;
    AudioUnitSetProperty(
        ctx->unit,
        kAUVoiceIOProperty_BypassVoiceProcessing,
        kAudioUnitScope_Global,
        0,
        &zero,
        sizeof(zero)
    );
    AudioUnitSetProperty(
        ctx->unit,
        kAUVoiceIOProperty_VoiceProcessingEnableAGC,
        kAudioUnitScope_Global,
        0,
        &one,
        sizeof(one)
    );

    AURenderCallbackStruct in_cb = { input_callback, ctx };
    err = AudioUnitSetProperty(
        ctx->unit,
        kAudioOutputUnitProperty_SetInputCallback,
        kAudioUnitScope_Global,
        1,
        &in_cb,
        sizeof(in_cb)
    );
    if (err != noErr) {
        if (out_err) *out_err = (int)err;
        AudioComponentInstanceDispose(ctx->unit);
        free(ctx);
        return NULL;
    }

    AURenderCallbackStruct out_cb = { render_callback, ctx };
    err = AudioUnitSetProperty(
        ctx->unit,
        kAudioUnitProperty_SetRenderCallback,
        kAudioUnitScope_Input,
        0,
        &out_cb,
        sizeof(out_cb)
    );
    if (err != noErr) {
        if (out_err) *out_err = (int)err;
        AudioComponentInstanceDispose(ctx->unit);
        free(ctx);
        return NULL;
    }

    err = AudioUnitInitialize(ctx->unit);
    if (err != noErr) {
        if (out_err) *out_err = (int)err;
        AudioComponentInstanceDispose(ctx->unit);
        free(ctx);
        return NULL;
    }

    err = AudioOutputUnitStart(ctx->unit);
    if (err != noErr) {
        if (out_err) *out_err = (int)err;
        AudioUnitUninitialize(ctx->unit);
        AudioComponentInstanceDispose(ctx->unit);
        free(ctx);
        return NULL;
    }

    ctx->running = 1;
    return ctx;
}

uint32_t vpio_read_mic(VpioContext *ctx, float *dst, uint32_t max_frames) {
    if (!ctx) return 0;
    return ring_read(&ctx->mic_ring, dst, max_frames);
}

uint32_t vpio_mic_available(VpioContext *ctx) {
    if (!ctx) return 0;
    return ring_available(&ctx->mic_ring);
}

void vpio_clear_mic(VpioContext *ctx) {
    if (!ctx) return;
    atomic_store_explicit(&ctx->clear_mic, 1, memory_order_release);
}

uint32_t vpio_write_speaker(VpioContext *ctx, const float *src, uint32_t frames) {
    if (!ctx) return 0;
    return ring_write(&ctx->spk_ring, src, frames);
}

uint32_t vpio_speaker_queued(VpioContext *ctx) {
    if (!ctx) return 0;
    return ring_available(&ctx->spk_ring);
}

void vpio_clear_speaker(VpioContext *ctx) {
    if (!ctx) return;
    atomic_store_explicit(&ctx->clear_spk, 1, memory_order_release);
}

void vpio_get_stats(VpioContext *ctx, uint64_t *mic_cb, uint64_t *spk_cb) {
    if (!ctx) return;
    if (mic_cb) *mic_cb = atomic_load_explicit(&ctx->mic_callbacks, memory_order_relaxed);
    if (spk_cb) *spk_cb = atomic_load_explicit(&ctx->spk_callbacks, memory_order_relaxed);
}

void vpio_stop_and_destroy(VpioContext *ctx) {
    if (!ctx) return;
    if (ctx->running) {
        AudioOutputUnitStop(ctx->unit);
        ctx->running = 0;
    }
    AudioUnitUninitialize(ctx->unit);
    AudioComponentInstanceDispose(ctx->unit);
    free(ctx);
}
