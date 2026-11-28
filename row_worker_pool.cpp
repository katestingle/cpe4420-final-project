// row_worker_pool.cpp
#include "row_worker_pool.hpp"
#include <algorithm>

RowWorkerPool::RowWorkerPool(int participantCount)
    : participantCount_(participantCount),
      workerCount_(participantCount - 1) {
    workers_.reserve(workerCount_);
    for (int workerId = 0; workerId < workerCount_; ++workerId) {
        workers_.emplace_back(&RowWorkerPool::workerLoop, this, workerId);
    }
}

// Define the destructor, runRows, runParticipant, and workerLoop
// here in the same way, retaining their current bodies.
RowWorkerPool::~RowWorkerPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        ++generation_;
    }
    workReady_.notify_all();
    for (std::thread& worker : workers_) {
        worker.join();
    }
}

void RowWorkerPool::runRows(int rowCount, std::function<void(int, int)> task) {
    if (workerCount_ == 0) {
        task(0, rowCount);
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        task_ = task;
        rowCount_ = rowCount;
        completedWorkers_ = 0;
        ++generation_;
    }
    workReady_.notify_all();

    // The main thread handles the final segment while the workers run.
    runParticipant(task, rowCount, workerCount_);

    std::unique_lock<std::mutex> lock(mutex_);
    workDone_.wait(lock, [this] { return completedWorkers_ == workerCount_; });
}

void RowWorkerPool::runParticipant(const std::function<void(int, int)>& task, int rowCount,
                    int participantId) const {
    const int rowsPerParticipant =
        (rowCount + participantCount_ - 1) / participantCount_;
    const int firstRow = participantId * rowsPerParticipant;
    const int lastRow = std::min(rowCount, firstRow + rowsPerParticipant);
    if (firstRow < lastRow) task(firstRow, lastRow);
}

void RowWorkerPool::workerLoop(int workerId) {
    int seenGeneration = 0;
    while (true) {
        std::function<void(int, int)> task;
        int rowCount = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            workReady_.wait(lock, [this, seenGeneration] {
                return stopping_ || generation_ != seenGeneration;
            });
            if (stopping_) return;

            seenGeneration = generation_;
            task = task_;
            rowCount = rowCount_;
        }

        runParticipant(task, rowCount, workerId);

        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (++completedWorkers_ == workerCount_) workDone_.notify_one();
        }
    }
}