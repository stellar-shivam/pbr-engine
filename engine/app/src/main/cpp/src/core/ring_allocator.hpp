#pragma once
// Triple-Buffered Unsynchronized GPU Ring Buffer (Zero Driver Stalls on GE8320!)
#include <GLES3/gl3.h>
#include <cstdint>
#include <cstring>

namespace taiga {

class RingBufferPool {
public:
    void init(GLenum target, uint32_t byte_capacity_per_slot) {
        target_ = target;
        cap_ = byte_capacity_per_slot;
        glGenBuffers(3, buffers_);
        for (int i = 0; i < 3; ++i) {
            glBindBuffer(target_, buffers_[i]);
            glBufferData(target_, cap_, nullptr, GL_STREAM_DRAW);
        }
        glBindBuffer(target_, 0);
    }

    void destroy() {
        glDeleteBuffers(3, buffers_);
        for (int i = 0; i < 3; ++i) buffers_[i] = 0;
    }

    GLuint upload_frame(uint32_t frame_idx, const void* src_data, uint32_t bytes) {
        uint32_t slot = frame_idx % 3u;
        GLuint buf = buffers_[slot];
        if (bytes == 0 || bytes > cap_) return buf;
        glBindBuffer(target_, buf);
        void* dst = glMapBufferRange(
            target_, 0, bytes,
            GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
        if (dst) {
            std::memcpy(dst, src_data, bytes);
            glUnmapBuffer(target_);
        } else {
            glBufferSubData(target_, 0, bytes, src_data);
        }
        glBindBuffer(target_, 0);
        return buf;
    }

    GLuint current(uint32_t frame_idx) const { return buffers_[frame_idx % 3u]; }

private:
    GLenum target_ = GL_ARRAY_BUFFER;
    uint32_t cap_ = 0;
    GLuint buffers_[3] = {0, 0, 0};
};

} // namespace taiga
