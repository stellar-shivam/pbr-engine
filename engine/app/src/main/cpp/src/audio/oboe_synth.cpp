#include "audio/oboe_synth.hpp"
#include <SLES/OpenSLES.h>
#include <SLES/OpenSLES_Android.h>
#include <SLES/OpenSLES_AndroidConfiguration.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

namespace taiga {

namespace {
static constexpr int kStepTable[89] = {
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
};
static constexpr int kIndexTable[16] = {-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8};

struct AdpcmStream {
    uint32_t clip_id = 0;
    uint32_t sample_idx = 0;
    uint32_t num_samples = 0;
    uint32_t byte_offset = 0;
    int32_t  pred = 0;
    int32_t  idx = 0;
    float    frac = 0.0f;
    float    prev_s = 0.0f;
    float    cur_s = 0.0f;
    bool     active = false;
    bool     loop = false;

    void reset(uint32_t cid, const AudioClipEntry& e) {
        clip_id = cid;
        sample_idx = 0;
        num_samples = e.num_samples;
        byte_offset = e.byte_offset;
        pred = e.init_pred;
        idx = 0;
        frac = 0.0f;
        cur_s = static_cast<float>(pred) * (1.0f / 32768.0f);
        prev_s = cur_s;
        active = (num_samples > 0 && e.byte_size > 0);
        loop = (e.flags & 1u) != 0u;
    }

    float step_sample(const uint8_t* bank_data, float rate_mul) {
        if (!active || !bank_data || num_samples == 0) return 0.0f;
        frac += rate_mul;
        while (frac >= 1.0f) {
            frac -= 1.0f;
            prev_s = cur_s;
            sample_idx++;
            if (sample_idx >= num_samples) {
                if (loop) {
                    sample_idx = 0;
                    pred = 0; // Soft continuity preserved by cosine loop crossfade
                    idx = 0;
                } else {
                    active = false;
                    cur_s = 0.0f;
                    return 0.0f;
                }
            }
            uint8_t byte_v = bank_data[byte_offset + (sample_idx >> 1)];
            int nibble = (sample_idx & 1u) ? ((byte_v >> 4) & 0xF) : (byte_v & 0xF);
            int step = kStepTable[idx];
            int delta = step >> 3;
            if (nibble & 4) delta += step;
            if (nibble & 2) delta += step >> 1;
            if (nibble & 1) delta += step >> 2;
            if (nibble & 8) pred -= delta; else pred += delta;
            pred = std::clamp(pred, -32768, 32767);
            idx = std::clamp(idx + kIndexTable[nibble], 0, 88);
            cur_s = static_cast<float>(pred) * (1.0f / 32768.0f);
        }
        return prev_s + (cur_s - prev_s) * frac;
    }
};

struct SpatialVoice {
    AdpcmStream stream{};
    Vec3  world_pos{};
    float gain = 0.0f;
    float pitch = 1.0f;
    float rolloff = 0.024f;
    float echo_amt = 0.0f;
    float lpf_l = 0.0f;
    float lpf_r = 0.0f;
};

struct AudioCmd {
    uint32_t clip_id = 0;
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float gain = 1.0f;
    float pitch = 1.0f;
    float rolloff = 0.024f;
    float echo = 0.0f;
};
} // namespace

struct AmbientAudioSynth::Impl {
    SLObjectItf engine_obj = nullptr;
    SLEngineItf engine = nullptr;
    SLObjectItf mix_obj = nullptr;
    SLObjectItf player_obj = nullptr;
    SLPlayItf play = nullptr;
    SLAndroidSimpleBufferQueueItf bq = nullptr;

    static constexpr int FRAMES = 256; // 5.3 ms @ 48 kHz native FastMixer hardware rate
    static constexpr int MAX_VOICES = 16;
    static constexpr int CMD_RING = 64;
    static constexpr int ECHO_LEN = 9600; // 200 ms boreal valley slapback echo at 48 kHz
    bool is_paused = false;

    int16_t buffers[2][FRAMES * 2]{}; // Interleaved stereo L,R
    int cur_buf = 0;

    std::vector<uint8_t> bank_bytes;
    AudioClipEntry entries[CLIP_COUNT]{};
    bool has_bank = false;

    // Continuous atmospheric & 3D environmental loops
    AdpcmStream loop_wind_l, loop_wind_r;
    AdpcmStream loop_fire;
    AdpcmStream loop_river;
    AdpcmStream loop_rain;
    AdpcmStream loop_eerie;
    AdpcmStream loop_dark;

    SpatialVoice voices[MAX_VOICES]{};
    uint32_t next_voice = 0;

    AudioCmd cmd_ring[CMD_RING]{};
    std::atomic<uint32_t> cmd_write{0};
    std::atomic<uint32_t> cmd_read{0};

    // Canyon/forest slapback delay buffer (stereo)
    float echo_l[ECHO_LEN]{};
    float echo_r[ECHO_LEN]{};
    int echo_cursor = 0;

    // Filters & dread oscillators
    float fire_lpf_ = 0.0f, river_lpf_ = 0.0f, wind_lpf_ = 0.0f;
    uint32_t rng = 0x1234567u;
    float wind_fb = 0.0f;
    float sub_ph1 = 0.0f, sub_ph2 = 0.0f, shriek_ph = 0.0f, click_ph = 0.0f, hb_ph = 0.0f;

    // Lock-free atomic listener snapshot (seqlock-free atomic floats for 0 audio glitches)
    std::atomic<float> cam_px{0}, cam_py{10}, cam_pz{27};
    std::atomic<float> cam_rx{1}, cam_ry{0}, cam_rz{0};
    std::atomic<float> camp_px{4.6f}, camp_py{9.0f}, camp_pz{13.8f};
    std::atomic<float> riv_px{0.0f}, riv_py{4.2f}, riv_pz{-27.5f};
    std::atomic<float> wind_lvl{0.25f}, shelter_lvl{0.0f}, rain_lvl{0.0f}, night_lvl{0.0f};
    std::atomic<float> terror_lvl{0.0f}, stalk_lvl{0.0f}, scream_lvl{0.0f}, hb_lvl{0.0f};
    std::atomic<float> walkie_lvl{0.0f}, silence_lvl{0.0f};
    std::atomic<float> tower_boost{0.0f};
    float walkie_bp_ = 0.0f;

    static void spatialize(Vec3 src, Vec3 cam, Vec3 right, float rolloff,
                           float& out_gl, float& out_gr, float& out_lpf_alpha) {
        Vec3 d = src - cam;
        float dist2 = d.x * d.x + d.y * d.y + d.z * d.z;
        float dist = std::sqrt(std::max(0.01f, dist2));
        float att = 1.0f / (1.0f + dist2 * rolloff);
        float pan = std::clamp((d.x * right.x + d.z * right.z) / dist, -1.0f, 1.0f);
        // Constant-power pan + soft center cohesion
        float ang = (pan * 0.5f + 0.5f) * 1.5707963f;
        out_gl = att * std::cos(ang) * 1.15f;
        out_gr = att * std::sin(ang) * 1.15f;
        // Distance air absorption LPF coefficient (1.0=clear close, 0.16=muffled far)
        out_lpf_alpha = std::clamp(1.0f - dist * 0.022f, 0.16f, 1.0f);
    }

    void process_commands() {
        uint32_t r = cmd_read.load(std::memory_order_relaxed);
        uint32_t w = cmd_write.load(std::memory_order_acquire);
        while (r != w) {
            const AudioCmd& c = cmd_ring[r % CMD_RING];
            if (has_bank && c.clip_id < CLIP_COUNT) {
                SpatialVoice* slot = nullptr;
                for (int i = 0; i < MAX_VOICES; ++i) {
                    if (!voices[i].stream.active) { slot = &voices[i]; break; }
                }
                if (!slot) slot = &voices[(next_voice++) % MAX_VOICES];
                slot->stream.reset(c.clip_id, entries[c.clip_id]);
                slot->world_pos = {c.x, c.y, c.z};
                slot->gain = c.gain;
                slot->pitch = c.pitch;
                slot->rolloff = c.rolloff;
                slot->echo_amt = c.echo;
                slot->lpf_l = 0.0f;
                slot->lpf_r = 0.0f;
            }
            r++;
        }
        cmd_read.store(r, std::memory_order_release);
    }

    static void callback(SLAndroidSimpleBufferQueueItf bq_itf, void* ctx) {
        auto* impl = static_cast<Impl*>(ctx);
        impl->process_commands();

        int16_t* dst = impl->buffers[impl->cur_buf];
        impl->cur_buf ^= 1;

        Vec3 cam{impl->cam_px.load(std::memory_order_relaxed), impl->cam_py.load(std::memory_order_relaxed), impl->cam_pz.load(std::memory_order_relaxed)};
        Vec3 rgt{impl->cam_rx.load(std::memory_order_relaxed), impl->cam_ry.load(std::memory_order_relaxed), impl->cam_rz.load(std::memory_order_relaxed)};
        Vec3 cmp{impl->camp_px.load(std::memory_order_relaxed), impl->camp_py.load(std::memory_order_relaxed), impl->camp_pz.load(std::memory_order_relaxed)};
        Vec3 riv{impl->riv_px.load(std::memory_order_relaxed), impl->riv_py.load(std::memory_order_relaxed), impl->riv_pz.load(std::memory_order_relaxed)};

        float w_amp = impl->wind_lvl.load(std::memory_order_relaxed);
        float sh_amp = impl->shelter_lvl.load(std::memory_order_relaxed);
        float rn_amp = impl->rain_lvl.load(std::memory_order_relaxed);
        float ng_amp = impl->night_lvl.load(std::memory_order_relaxed);
        float t_amp = impl->terror_lvl.load(std::memory_order_relaxed);
        float st_amp = impl->stalk_lvl.load(std::memory_order_relaxed);
        float sc_amp = impl->scream_lvl.load(std::memory_order_relaxed);
        float hb_amp = impl->hb_lvl.load(std::memory_order_relaxed);
        float wk_amp = impl->walkie_lvl.load(std::memory_order_relaxed);
        float sl_amp = impl->silence_lvl.load(std::memory_order_relaxed);
        float tw_amp = impl->tower_boost.load(std::memory_order_relaxed);

        // Compute spatial stereo gains for campfire & river once per buffer (~21 ms block)
        float fire_gl, fire_gr, fire_a;
        spatialize(cmp, cam, rgt, 0.032f, fire_gl, fire_gr, fire_a);
        float riv_gl, riv_gr, riv_a;
        spatialize(riv, cam, rgt, 0.011f, riv_gl, riv_gr, riv_a);

        // Precompute spatial gains per active voice (soft warm LPF for snow steps)
        float v_gl[MAX_VOICES]{}, v_gr[MAX_VOICES]{}, v_a[MAX_VOICES]{};
        for (int v = 0; v < MAX_VOICES; ++v) {
            if (!impl->voices[v].stream.active) continue;
            spatialize(impl->voices[v].world_pos, cam, rgt, impl->voices[v].rolloff, v_gl[v], v_gr[v], v_a[v]);
            v_a[v] *= 0.5f;
            if (impl->voices[v].stream.clip_id >= CLIP_SNOW_0 && impl->voices[v].stream.clip_id <= CLIP_SNOW_3) {
                v_a[v] = std::min(v_a[v], 0.22f); // Warm boot compression without bright hash
            }
            v_gl[v] *= impl->voices[v].gain;
            v_gr[v] *= impl->voices[v].gain;
        }
        fire_a *= 0.5f;
        riv_a *= 0.5f;

        float duck = std::max(0.28f, (1.0f - t_amp * 0.45f) * (1.0f - sl_amp * 0.72f));
        float wind_gain = (0.16f + w_amp * 0.46f + tw_amp * 0.22f) * (1.0f - sh_amp * 0.35f);
        float eerie_gain = std::clamp(ng_amp * 0.20f + t_amp * 0.34f, 0.0f, 0.42f);
        float dark_gain = std::clamp(st_amp * 0.28f + t_amp * 0.26f, 0.0f, 0.38f);

        const uint8_t* bd = impl->has_bank ? impl->bank_bytes.data() : nullptr;
        constexpr float kTwoPi = 6.2831853f;
        constexpr float kInvSr = 1.0f / 48000.0f;

        for (int i = 0; i < FRAMES; ++i) {
            float l_mix = 0.0f, r_mix = 0.0f, echo_in_l = 0.0f, echo_in_r = 0.0f;

            if (bd) {
                // Wide stereo alpine wind (24 kHz ADPCM bank upsampled 2x via linear interp to 48 kHz)
                float wl = impl->loop_wind_l.step_sample(bd, 0.47f + w_amp * 0.07f);
                float wr = impl->loop_wind_r.step_sample(bd, 0.445f + w_amp * 0.07f);
                float w_cut = std::clamp(0.18f + w_amp * 0.55f - sh_amp * 0.14f, 0.10f, 0.75f) * 0.5f;
                impl->wind_lpf_ += (wl + wr) * 0.5f * w_cut - impl->wind_lpf_ * w_cut;
                l_mix += (wl * 0.65f + impl->wind_lpf_ * 0.35f) * wind_gain * duck;
                r_mix += (wr * 0.65f + impl->wind_lpf_ * 0.35f) * wind_gain * duck;

                // 3D Campfire with distance air-absorption LPF
                if (fire_gl + fire_gr > 0.012f) {
                    float f_raw = impl->loop_fire.step_sample(bd, 0.5f);
                    impl->fire_lpf_ += (f_raw - impl->fire_lpf_) * fire_a;
                    l_mix += impl->fire_lpf_ * fire_gl * 0.72f;
                    r_mix += impl->fire_lpf_ * fire_gr * 0.72f;
                }

                // 3D Glacial River Stream with air-absorption LPF
                if (riv_gl + riv_gr > 0.010f) {
                    float rv_raw = impl->loop_river.step_sample(bd, 0.48f);
                    impl->river_lpf_ += (rv_raw - impl->river_lpf_) * riv_a;
                    l_mix += impl->river_lpf_ * riv_gl * 0.52f * duck;
                    r_mix += impl->river_lpf_ * riv_gr * 0.52f * duck;
                }

                // Weather Rain Patter
                if (rn_amp > 0.03f) {
                    float rn = impl->loop_rain.step_sample(bd, 0.5f);
                    l_mix += rn * rn_amp * 0.44f * duck;
                    r_mix += rn * rn_amp * 0.44f * duck;
                }

                // Night & Forest Eerie Atmos Beds
                if (eerie_gain > 0.015f) {
                    float ee = impl->loop_eerie.step_sample(bd, 0.475f);
                    l_mix += ee * eerie_gain;
                    r_mix += ee * eerie_gain * 0.92f;
                }
                if (dark_gain > 0.015f) {
                    float dk = impl->loop_dark.step_sample(bd, 0.5f);
                    l_mix += dk * dark_gain * 0.90f;
                    r_mix += dk * dark_gain;
                }

                // Active 3D One-Shot Foley Voices (0.5x step rate for 24 kHz bank @ 48 kHz output)
                for (int v = 0; v < MAX_VOICES; ++v) {
                    SpatialVoice& vc = impl->voices[v];
                    if (!vc.stream.active) continue;
                    float s = vc.stream.step_sample(bd, vc.pitch * 0.5f);
                    vc.lpf_l += (s - vc.lpf_l) * v_a[v];
                    float sl = vc.lpf_l * v_gl[v];
                    float sr = vc.lpf_l * v_gr[v];
                    l_mix += sl;
                    r_mix += sr;
                    if (vc.echo_amt > 0.01f) {
                        echo_in_l += sr * vc.echo_amt; // Cross-feed valley reflection!
                        echo_in_r += sl * vc.echo_amt;
                    }
                }
            } else {
                // Graceful wind fallback if no bank loaded
                impl->rng = impl->rng * 1664525u + 1013904223u;
                float white = static_cast<float>(static_cast<int32_t>(impl->rng >> 16) - 32768) / 32768.0f;
                impl->wind_fb += (white - impl->wind_fb) * 0.035f;
                l_mix += impl->wind_fb * wind_gain * 0.35f;
                r_mix += impl->wind_fb * wind_gain * 0.35f;
            }

            // Procedural Tension Layer: Sub-bass Dread + Stalking Jaw Clicks + Heartbeat Thump!
            impl->rng = impl->rng * 1664525u + 1013904223u;
            float wn = static_cast<float>(static_cast<int32_t>(impl->rng >> 16) - 32768) / 32768.0f;
            impl->sub_ph1 += 41.0f * kTwoPi * kInvSr; if (impl->sub_ph1 > kTwoPi) impl->sub_ph1 -= kTwoPi;
            impl->sub_ph2 += 43.7f * kTwoPi * kInvSr; if (impl->sub_ph2 > kTwoPi) impl->sub_ph2 -= kTwoPi;
            float dread_sub = (std::sin(impl->sub_ph1) + 0.7f * std::sin(impl->sub_ph2)) * (0.22f * t_amp);

            // Lub-dub heartbeat pulse (62 -> 130 BPM scaling with Wendigo terror)
            float bpm_hz = 1.05f + hb_amp * 1.15f;
            impl->hb_ph += bpm_hz * kInvSr; if (impl->hb_ph >= 1.0f) impl->hb_ph -= 1.0f;
            float beat1 = (impl->hb_ph < 0.09f) ? std::sin(impl->hb_ph / 0.09f * 3.14159f) * std::sin(impl->sub_ph1 * 1.35f) : 0.0f;
            float beat2 = (impl->hb_ph > 0.16f && impl->hb_ph < 0.24f) ? std::sin((impl->hb_ph - 0.16f) / 0.08f * 3.14159f) * std::sin(impl->sub_ph1 * 1.2f) * 0.72f : 0.0f;
            float heartbeat = (beat1 + beat2) * (0.34f * hb_amp);

            impl->click_ph += (5.8f + t_amp * 4.8f) * kInvSr; if (impl->click_ph > 1.0f) impl->click_ph -= 1.0f;
            float click_burst = (impl->click_ph < 0.015f) ? wn * (0.22f * st_amp) : 0.0f;

            float fm = std::sin(impl->sub_ph1 * 3.1f) * 85.0f;
            impl->shriek_ph += (410.0f + fm + sc_amp * 240.0f) * kTwoPi * kInvSr; if (impl->shriek_ph > kTwoPi) impl->shriek_ph -= kTwoPi;
            float shriek = (std::sin(impl->shriek_ph) + 0.45f * wn * std::sin(impl->shriek_ph * 1.9f)) * (0.32f * sc_amp);

            // Walkie-Talkie RF Crackle & Aurora/Proximity Static
            float wk_hp = wn - impl->walkie_bp_;
            impl->walkie_bp_ += wk_hp * 0.28f;
            float walkie_crackle = (wk_amp > 0.02f) ? (wk_hp * (0.04f + wk_amp * 0.14f) * (0.6f + 0.4f * std::sin(impl->sub_ph2 * 7.5f))) : 0.0f;

            // 200 ms Valley Slapback Feedback Delay
            int ec = impl->echo_cursor;
            float el = impl->echo_l[ec];
            float er = impl->echo_r[ec];
            impl->echo_l[ec] = std::tanh(echo_in_l + el * 0.34f);
            impl->echo_r[ec] = std::tanh(echo_in_r + er * 0.34f);
            impl->echo_cursor = (ec + 1) % ECHO_LEN;

            float out_l = std::tanh(l_mix + el * 0.28f + dread_sub + heartbeat + click_burst + shriek + walkie_crackle);
            float out_r = std::tanh(r_mix + er * 0.28f + dread_sub + heartbeat + click_burst * 0.92f + shriek + walkie_crackle * 0.9f);
            dst[i * 2 + 0] = static_cast<int16_t>(std::clamp(out_l, -0.96f, 0.96f) * 32000.0f);
            dst[i * 2 + 1] = static_cast<int16_t>(std::clamp(out_r, -0.96f, 0.96f) * 32000.0f);
        }
        (*bq_itf)->Enqueue(bq_itf, dst, FRAMES * 2 * sizeof(int16_t));
    }
};

bool AmbientAudioSynth::init(AAssetManager* mgr) {
    if (impl_) return true;
    impl_ = new Impl();
    if (mgr) {
        if (AAsset* a = AAssetManager_open(mgr, "audio_bank.bin", AASSET_MODE_BUFFER)) {
            off_t sz = AAsset_getLength(a);
            if (sz > static_cast<off_t>(sizeof(AudioBankHeader))) {
                impl_->bank_bytes.resize(static_cast<size_t>(sz));
                AAsset_read(a, impl_->bank_bytes.data(), static_cast<size_t>(sz));
                const auto* hdr = reinterpret_cast<const AudioBankHeader*>(impl_->bank_bytes.data());
                if (std::memcmp(hdr->magic, "TAIGAAD1", 8) == 0 && hdr->clip_count == CLIP_COUNT) {
                    std::memcpy(impl_->entries, impl_->bank_bytes.data() + sizeof(AudioBankHeader),
                                sizeof(AudioClipEntry) * CLIP_COUNT);
                    impl_->has_bank = true;
                    impl_->loop_wind_l.reset(CLIP_WIND_LOOP, impl_->entries[CLIP_WIND_LOOP]);
                    impl_->loop_wind_r.reset(CLIP_WIND_LOOP, impl_->entries[CLIP_WIND_LOOP]);
                    impl_->loop_wind_r.sample_idx = impl_->entries[CLIP_WIND_LOOP].num_samples / 2;
                    impl_->loop_fire.reset(CLIP_FIRE_LOOP, impl_->entries[CLIP_FIRE_LOOP]);
                    impl_->loop_river.reset(CLIP_RIVER_LOOP, impl_->entries[CLIP_RIVER_LOOP]);
                    impl_->loop_rain.reset(CLIP_RAIN_LOOP, impl_->entries[CLIP_RAIN_LOOP]);
                    impl_->loop_eerie.reset(CLIP_AMB_EERIE, impl_->entries[CLIP_AMB_EERIE]);
                    impl_->loop_dark.reset(CLIP_AMB_DARK, impl_->entries[CLIP_AMB_DARK]);
                }
            }
            AAsset_close(a);
        }
    }

    if (slCreateEngine(&impl_->engine_obj, 0, nullptr, 0, nullptr, nullptr) != SL_RESULT_SUCCESS) return false;
    (*impl_->engine_obj)->Realize(impl_->engine_obj, SL_BOOLEAN_FALSE);
    (*impl_->engine_obj)->GetInterface(impl_->engine_obj, SL_IID_ENGINE, &impl_->engine);
    (*impl_->engine)->CreateOutputMix(impl_->engine, &impl_->mix_obj, 0, nullptr, nullptr);
    (*impl_->mix_obj)->Realize(impl_->mix_obj, SL_BOOLEAN_FALSE);

    SLDataLocator_AndroidSimpleBufferQueue loc_buf{SL_DATALOCATOR_ANDROIDSIMPLEBUFFERQUEUE, 2};
    SLDataFormat_PCM fmt{
        SL_DATAFORMAT_PCM, 2, SL_SAMPLINGRATE_48, SL_PCMSAMPLEFORMAT_FIXED_16,
        SL_PCMSAMPLEFORMAT_FIXED_16, SL_SPEAKER_FRONT_LEFT | SL_SPEAKER_FRONT_RIGHT, SL_BYTEORDER_LITTLEENDIAN
    };
    SLDataSource src{&loc_buf, &fmt};
    SLDataLocator_OutputMix loc_mix{SL_DATALOCATOR_OUTPUTMIX, impl_->mix_obj};
    SLDataSink sink{&loc_mix, nullptr};
    const SLInterfaceID ids[2] = {SL_IID_BUFFERQUEUE, SL_IID_ANDROIDCONFIGURATION};
    const SLboolean req[2] = {SL_BOOLEAN_TRUE, SL_BOOLEAN_FALSE};

    if ((*impl_->engine)->CreateAudioPlayer(impl_->engine, &impl_->player_obj, &src, &sink, 2, ids, req) != SL_RESULT_SUCCESS) return false;
    SLAndroidConfigurationItf cfg_itf = nullptr;
    if ((*impl_->player_obj)->GetInterface(impl_->player_obj, SL_IID_ANDROIDCONFIGURATION, &cfg_itf) == SL_RESULT_SUCCESS && cfg_itf) {
        SLuint32 perf_mode = SL_ANDROID_PERFORMANCE_LATENCY;
        (*cfg_itf)->SetConfiguration(cfg_itf, SL_ANDROID_KEY_PERFORMANCE_MODE, &perf_mode, sizeof(perf_mode));
        SLint32 stream_type = SL_ANDROID_STREAM_MEDIA;
        (*cfg_itf)->SetConfiguration(cfg_itf, SL_ANDROID_KEY_STREAM_TYPE, &stream_type, sizeof(stream_type));
    }
    (*impl_->player_obj)->Realize(impl_->player_obj, SL_BOOLEAN_FALSE);
    (*impl_->player_obj)->GetInterface(impl_->player_obj, SL_IID_PLAY, &impl_->play);
    (*impl_->player_obj)->GetInterface(impl_->player_obj, SL_IID_BUFFERQUEUE, &impl_->bq);
    (*impl_->bq)->RegisterCallback(impl_->bq, Impl::callback, impl_);
    (*impl_->play)->SetPlayState(impl_->play, SL_PLAYSTATE_PLAYING);
    Impl::callback(impl_->bq, impl_);
    Impl::callback(impl_->bq, impl_);
    return true;
}

void AmbientAudioSynth::shutdown() {
    if (!impl_) return;
    if (impl_->play) (*impl_->play)->SetPlayState(impl_->play, SL_PLAYSTATE_STOPPED);
    if (impl_->player_obj) (*impl_->player_obj)->Destroy(impl_->player_obj);
    if (impl_->mix_obj) (*impl_->mix_obj)->Destroy(impl_->mix_obj);
    if (impl_->engine_obj) (*impl_->engine_obj)->Destroy(impl_->engine_obj);
    delete impl_;
    impl_ = nullptr;
}

void AmbientAudioSynth::set_paused(bool paused) {
    if (!impl_ || !impl_->play || impl_->is_paused == paused) return;
    impl_->is_paused = paused;
    (*impl_->play)->SetPlayState(impl_->play, paused ? SL_PLAYSTATE_PAUSED : SL_PLAYSTATE_PLAYING);
}

void AmbientAudioSynth::set_listener(const AudioListenerState& st) {
    if (!impl_) return;
    impl_->cam_px.store(st.cam_pos.x, std::memory_order_relaxed);
    impl_->cam_py.store(st.cam_pos.y, std::memory_order_relaxed);
    impl_->cam_pz.store(st.cam_pos.z, std::memory_order_relaxed);
    impl_->cam_rx.store(st.cam_right.x, std::memory_order_relaxed);
    impl_->cam_ry.store(st.cam_right.y, std::memory_order_relaxed);
    impl_->cam_rz.store(st.cam_right.z, std::memory_order_relaxed);
    impl_->camp_px.store(st.camp_pos.x, std::memory_order_relaxed);
    impl_->camp_py.store(st.camp_pos.y, std::memory_order_relaxed);
    impl_->camp_pz.store(st.camp_pos.z, std::memory_order_relaxed);
    impl_->riv_px.store(st.river_pos.x, std::memory_order_relaxed);
    impl_->riv_py.store(st.river_pos.y, std::memory_order_relaxed);
    impl_->riv_pz.store(st.river_pos.z, std::memory_order_relaxed);
    impl_->wind_lvl.store(st.wind_intensity, std::memory_order_relaxed);
    impl_->shelter_lvl.store(st.wind_shelter, std::memory_order_relaxed);
    impl_->rain_lvl.store(st.rain_lvl, std::memory_order_relaxed);
    impl_->night_lvl.store(st.night_lvl, std::memory_order_relaxed);
    impl_->terror_lvl.store(st.terror_level, std::memory_order_relaxed);
    impl_->stalk_lvl.store(st.stalk_pulse, std::memory_order_relaxed);
    impl_->scream_lvl.store(st.scream_pulse, std::memory_order_relaxed);
    impl_->hb_lvl.store(st.heartbeat_lvl, std::memory_order_relaxed);
    impl_->walkie_lvl.store(st.walkie_static, std::memory_order_relaxed);
    impl_->silence_lvl.store(st.forest_silence, std::memory_order_relaxed);
    impl_->tower_boost.store(st.on_tower ? 1.0f : 0.0f, std::memory_order_relaxed);
}

void AmbientAudioSynth::set_state(float wind_intensity, float /*campfire_prox*/,
                                  float terror_level, float stalk_pulse, float scream_pulse) {
    if (!impl_) return;
    impl_->wind_lvl.store(wind_intensity, std::memory_order_relaxed);
    impl_->terror_lvl.store(terror_level, std::memory_order_relaxed);
    impl_->stalk_lvl.store(stalk_pulse, std::memory_order_relaxed);
    impl_->scream_lvl.store(scream_pulse, std::memory_order_relaxed);
}

void AmbientAudioSynth::play_3d(AudioClipId id, Vec3 world_pos, float gain, float pitch, bool echo, float rolloff) {
    if (!impl_ || !impl_->has_bank) return;
    uint32_t w = impl_->cmd_write.load(std::memory_order_relaxed);
    uint32_t r = impl_->cmd_read.load(std::memory_order_acquire);
    if (w - r >= Impl::CMD_RING - 1) return;
    AudioCmd& cmd = impl_->cmd_ring[w % Impl::CMD_RING];
    cmd.clip_id = static_cast<uint32_t>(id);
    cmd.x = world_pos.x; cmd.y = world_pos.y; cmd.z = world_pos.z;
    cmd.gain = gain; cmd.pitch = pitch; cmd.rolloff = rolloff; cmd.echo = echo ? 0.55f : 0.0f;
    impl_->cmd_write.store(w + 1, std::memory_order_release);
}

} // namespace taiga
