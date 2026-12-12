#pragma once
// Persistent Background Worker Pool for Async 16m Cell Streaming & CASCADED_3D Updates
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace taiga {

class WorkerPool {
public:
    explicit WorkerPool(uint32_t thread_count = 1);
    ~WorkerPool();

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    void enqueue(std::function<void()> task);
    void drain_main_callbacks(uint32_t max_callbacks);
    void enqueue_main_callback(std::function<void()> cb);

private:
    std::vector<std::thread> workers_;
    std::queue<std::function<void()>> jobs_;
    std::queue<std::function<void()>> main_callbacks_;
    std::mutex job_mtx_;
    std::mutex cb_mtx_;
    std::condition_variable cv_;
    bool stop_ = false;
};

} // namespace taiga
