#pragma once
// Shared Audio Bank Format (TAIGAAD1: 24 kHz Mono 4-bit IMA-ADPCM Clips + Zero-Alloc Runtime Decode)
#include <cstdint>

namespace taiga {

enum AudioClipId : uint32_t {
    CLIP_FIRE_LOOP = 0,
    CLIP_THUNDER_01,
    CLIP_RAIN_LOOP,
    CLIP_RIVER_LOOP,
    CLIP_WIND_LOOP,
    CLIP_AMB_EERIE,
    CLIP_AMB_DARK,
    CLIP_SNOW_0,
    CLIP_SNOW_1,
    CLIP_SNOW_2,
    CLIP_SNOW_3,
    CLIP_WOOD_STEP_0,
    CLIP_WOOD_STEP_1,
    CLIP_WADE_0,
    CLIP_WADE_1,
    CLIP_SPLASH_0,
    CLIP_SPLASH_1,
    CLIP_CHOP_0,
    CLIP_TREE_SNAP,
    CLIP_TREE_FALL,
    CLIP_TWIG_SNAP,
    CLIP_BEAST_THUD,
    CLIP_BEAST_RUMBLE,
    CLIP_BEAST_GROWL_0,
    CLIP_BEAST_GROWL_1,
    CLIP_BEAST_BREATH,
    CLIP_BEAST_SCREECH,
    CLIP_COUNT
};

struct AudioBankHeader {
    char magic[8];        // "TAIGAAD1"
    uint32_t sample_rate; // 24000
    uint32_t clip_count;
};

struct AudioClipEntry {
    uint32_t byte_offset; // Offset into audio_bank.bin ADPCM nibble payload
    uint32_t byte_size;   // Nibble payload size in bytes
    uint32_t num_samples; // Decoded mono sample count
    uint16_t flags;       // bit 0 = looping
    int16_t  init_pred;   // Initial ADPCM sample[0] predictor (for zero-pop loop reset)
};

} // namespace taiga
