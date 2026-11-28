// row_worker_pool.hpp
#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class RowWorkerPool {
public:
    explicit RowWorkerPool(int participantCount);
    ~RowWorkerPool();

    RowWorkerPool(const RowWorkerPool&) = delete;
    RowWorkerPool& operator=(const RowWorkerPool&) = delete;

    void runRows(int rowCount, std::function<void(int, int)> task);

private:
    void runParticipant(const std::function<void(int, int)>& task,
                        int rowCount, int participantId) const;
    void workerLoop(int workerId);

    const int participantCount_;
    const int workerCount_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable workReady_;
    std::condition_variable workDone_;
    std::function<void(int, int)> task_;
    int rowCount_ = 0;
    int generation_ = 0;
    int completedWorkers_ = 0;
    bool stopping_ = false;
};