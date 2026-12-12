#define STB_VORBIS_HEADER_ONLY
#include "third_party/stb_vorbis.c"
#define MINIAUDIO_IMPLEMENTATION
#define MA_NO_DEVICE_IO
#define MA_NO_THREADING
#include "third_party/miniaudio.h"
#undef STB_VORBIS_HEADER_ONLY
#include "third_party/stb_vorbis.c"

#include "../../app/src/main/cpp/src/audio/audio_clips.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

static constexpr int kStepTable[89] = {
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
};
static constexpr int kIndexTable[16] = {-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8};

static std::vector<uint8_t> encode_ima_adpcm(const std::vector<int16_t>& pcm, int16_t& out_init_pred) {
    out_init_pred = pcm.empty() ? 0 : pcm[0];
    int pred = out_init_pred;
    int idx = 0;
    std::vector<uint8_t> out((pcm.size() + 1) / 2, 0);
    for (size_t i = 0; i < pcm.size(); ++i) {
        int step = kStepTable[idx];
        int diff = static_cast<int>(pcm[i]) - pred;
        int nibble = 0;
        if (diff < 0) { nibble = 8; diff = -diff; }
        int delta = step >> 3;
        if (diff >= step) { nibble |= 4; diff -= step; delta += step; }
        if (diff >= (step >> 1)) { nibble |= 2; diff -= (step >> 1); delta += (step >> 1); }
        if (diff >= (step >> 2)) { nibble |= 1; delta += (step >> 2); }
        if (nibble & 8) pred -= delta; else pred += delta;
        pred = std::clamp(pred, -32768, 32767);
        idx = std::clamp(idx + kIndexTable[nibble], 0, 88);
        if ((i & 1u) == 0u) out[i >> 1] = static_cast<uint8_t>(nibble & 0xF);
        else out[i >> 1] |= static_cast<uint8_t>((nibble & 0xF) << 4);
    }
    return out;
}

int main() {
    struct Spec {
        const char* file;
        bool loop;
        float max_sec;
    };
    const Spec specs[taiga::CLIP_COUNT] = {
        {"raw/fire_loop.mp3",     true,  6.0f},
        {"raw/thunder_01.mp3",    false, 3.2f},
        {"raw/rain_loop.ogg",     true,  5.5f},
        {"raw/river_loop.ogg",    true,  5.5f},
        {"raw/wind_loop.ogg",     true,  5.5f},
        {"raw/amb_eerie.ogg",     true,  6.5f},
        {"raw/amb_dark.ogg",      true,  6.0f},
        {"raw/snow_0.ogg",        false, 0.7f},
        {"raw/snow_1.ogg",        false, 0.7f},
        {"raw/snow_2.ogg",        false, 0.7f},
        {"raw/snow_3.ogg",        false, 0.7f},
        {"raw/wood_step_0.ogg",   false, 0.7f},
        {"raw/wood_step_1.ogg",   false, 0.7f},
        {"raw/wade_0.ogg",        false, 0.9f},
        {"raw/wade_1.ogg",        false, 0.9f},
        {"raw/splash_0.ogg",      false, 1.5f},
        {"raw/splash_1.ogg",      false, 1.5f},
        {"raw/chop_0.ogg",        false, 0.9f},
        {"raw/tree_snap.ogg",     false, 1.6f},
        {"raw/tree_fall.ogg",     false, 2.2f},
        {"raw/twig_snap.ogg",     false, 1.2f},
        {"raw/beast_thud_0.wav",  false, 1.6f},
        {"raw/beast_rumble.wav",  false, 2.4f},
        {"raw/beast_growl_0.wav", false, 2.0f},
        {"raw/beast_growl_1.wav", false, 2.0f},
        {"raw/beast_breath.ogg",  false, 1.6f},
        {"raw/beast_screech.ogg", false, 1.8f},
    };

    constexpr uint32_t SR = 24000;
    std::vector<taiga::AudioClipEntry> entries(taiga::CLIP_COUNT);
    std::vector<uint8_t> payload;

    for (uint32_t i = 0; i < taiga::CLIP_COUNT; ++i) {
        ma_decoder_config cfg = ma_decoder_config_init(ma_format_f32, 1, SR);
        ma_decoder dec{};
        if (ma_decoder_init_file(specs[i].file, &cfg, &dec) != MA_SUCCESS) {
            std::fprintf(stderr, "Failed to decode %s\n", specs[i].file);
            return 1;
        }
        std::vector<float> fbuf;
        float chunk[4096];
        size_t max_samp = static_cast<size_t>(specs[i].max_sec * static_cast<float>(SR));
        for (;;) {
            ma_uint64 read_frames = 0;
            ma_decoder_read_pcm_frames(&dec, chunk, 4096, &read_frames);
            if (read_frames == 0) break;
            fbuf.insert(fbuf.end(), chunk, chunk + read_frames);
            if (fbuf.size() >= max_samp + SR) break; // Allow extra slack for trimming
        }
        ma_decoder_uninit(&dec);

        // Trim leading silence so one-shots fire instantly
        size_t start_idx = 0;
        if (!specs[i].loop) {
            while (start_idx + 128 < fbuf.size() && std::abs(fbuf[start_idx]) < 0.008f) start_idx++;
        } else if (fbuf.size() > SR / 2) {
            start_idx = SR / 8; // skip encoder padding on MP3/OGG loops
        }
        if (start_idx > 0) fbuf.erase(fbuf.begin(), fbuf.begin() + static_cast<ptrdiff_t>(start_idx));

        // Trim trailing silence or cap duration
        if (fbuf.size() > max_samp) fbuf.resize(max_samp);
        if (!specs[i].loop) {
            while (fbuf.size() > 1024 && std::abs(fbuf.back()) < 0.004f) fbuf.pop_back();
        } else if (fbuf.size() > 36000) {
            // Equal-power cosine crossfade tail into head for clickless infinite loop
            size_t xfade = std::min<size_t>(static_cast<size_t>(0.55f * SR), fbuf.size() / 4);
            size_t usable = fbuf.size() - xfade;
            for (size_t k = 0; k < xfade; ++k) {
                float t = static_cast<float>(k) / static_cast<float>(xfade);
                float a = std::sin(t * 1.5707963f);
                float b = std::cos(t * 1.5707963f);
                fbuf[k] = fbuf[k] * a + fbuf[usable + k] * b;
            }
            fbuf.resize(usable);
        }

        // Peak-normalize to -1.5 dB (~0.84) with gentle fade-out for one-shots
        float pk = 0.001f;
        for (float v : fbuf) pk = std::max(pk, std::abs(v));
        float gain = 0.84f / pk;
        if (!specs[i].loop && fbuf.size() > 512) {
            size_t fo = std::min<size_t>(512, fbuf.size() / 4);
            for (size_t k = 0; k < fo; ++k) fbuf[fbuf.size() - 1 - k] *= static_cast<float>(k) / static_cast<float>(fo);
        }

        std::vector<int16_t> pcm(fbuf.size());
        for (size_t k = 0; k < fbuf.size(); ++k) {
            pcm[k] = static_cast<int16_t>(std::clamp(fbuf[k] * gain, -1.0f, 1.0f) * 32700.0f);
        }

        int16_t init_pred = 0;
        std::vector<uint8_t> adpcm = encode_ima_adpcm(pcm, init_pred);
        entries[i].byte_offset = static_cast<uint32_t>(payload.size());
        entries[i].byte_size = static_cast<uint32_t>(adpcm.size());
        entries[i].num_samples = static_cast<uint32_t>(pcm.size());
        entries[i].flags = specs[i].loop ? 1u : 0u;
        entries[i].init_pred = init_pred;
        payload.insert(payload.end(), adpcm.begin(), adpcm.end());
        std::printf("  [%2u] %-22s samples=%6u bytes=%6u loop=%u\n",
                    i, specs[i].file + 4, entries[i].num_samples, entries[i].byte_size, entries[i].flags);
    }

    const uint32_t header_bytes = sizeof(taiga::AudioBankHeader) + static_cast<uint32_t>(entries.size() * sizeof(taiga::AudioClipEntry));
    for (auto& e : entries) e.byte_offset += header_bytes;

    FILE* out = std::fopen("../../app/src/main/assets/audio_bank.bin", "wb");
    if (!out) { std::fprintf(stderr, "Cannot open output audio_bank.bin\n"); return 2; }
    taiga::AudioBankHeader hdr{{'T','A','I','G','A','A','D','1'}, SR, taiga::CLIP_COUNT};
    std::fwrite(&hdr, sizeof(hdr), 1, out);
    std::fwrite(entries.data(), sizeof(taiga::AudioClipEntry), entries.size(), out);
    std::fwrite(payload.data(), 1, payload.size(), out);
    std::fclose(out);
    std::printf("Wrote assets/audio_bank.bin (%u bytes total)\n", header_bytes + static_cast<uint32_t>(payload.size()));
    return 0;
}
