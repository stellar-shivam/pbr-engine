#include "core/worker_pool.hpp"

namespace taiga {

WorkerPool::WorkerPool(uint32_t thread_count) {
    if (thread_count == 0) thread_count = 1;
    workers_.reserve(thread_count);
    for (uint32_t i = 0; i < thread_count; ++i) {
        workers_.emplace_back([this]() {
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(job_mtx_);
                    cv_.wait(lock, [this]() { return stop_ || !jobs_.empty(); });
                    if (stop_ && jobs_.empty()) return;
                    task = std::move(jobs_.front());
                    jobs_.pop();
                }
                if (task) task();
            }
        });
    }
}

WorkerPool::~WorkerPool() {
    {
        std::lock_guard<std::mutex> lock(job_mtx_);
        stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
}

void WorkerPool::enqueue(std::function<void()> task) {
    {
        std::lock_guard<std::mutex> lock(job_mtx_);
        jobs_.push(std::move(task));
    }
    cv_.notify_one();
}

void WorkerPool::enqueue_main_callback(std::function<void()> cb) {
    std::lock_guard<std::mutex> lock(cb_mtx_);
    main_callbacks_.push(std::move(cb));
}

void WorkerPool::drain_main_callbacks(uint32_t max_callbacks) {
    uint32_t done = 0;
    while (done < max_callbacks) {
        std::function<void()> cb;
        {
            std::lock_guard<std::mutex> lock(cb_mtx_);
            if (main_callbacks_.empty()) break;
            cb = std::move(main_callbacks_.front());
            main_callbacks_.pop();
        }
        if (cb) cb();
        ++done;
    }
}

} // namespace taiga
