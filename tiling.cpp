#include <algorithm>
#include <cstdlib>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>

#include "tiling.hpp"
#include "row_worker_pool.hpp"

std::uint64_t checksum(const cv::Mat& image) {
    if (image.type() != CV_8UC1) {
        throw std::invalid_argument("checksum expects a CV_8UC1 image");
    }

    std::uint64_t hash = 14695981039346656037ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;

    for (int y = 0; y < image.rows; ++y) {
        const std::uint8_t* row = image.ptr<std::uint8_t>(y);
        for (int x = 0; x < image.cols; ++x) {
            hash ^= row[x];
            hash *= prime;
        }
    }

    return hash;
}

void accumulateError(const cv::Mat& test, const cv::Mat& reference,
                    cv::Mat& diff, ErrorStats& stats) {
    cv::absdiff(test, reference, diff);
    double frameMax = 0.0;
    cv::minMaxLoc(diff, nullptr, &frameMax);
    stats.maxDiff = std::max(stats.maxDiff, static_cast<int>(frameMax));
    stats.sumAbsDiff += cv::sum(diff)[0];
    stats.differingPixels += static_cast<uint64_t>(cv::countNonZero(diff));
    stats.pixels += static_cast<uint64_t>(diff.total());
}

void ensureGrayRingWidth(int width) {
    for (cv::Mat& row : grayRing) {
        if (row.rows != 1 || row.cols != width || row.type() != CV_8UC1) {
            row.create(1, width, CV_8UC1);
        }
    }
}

// Tile width counts output pixels; each tile reads a two-pixel horizontal halo.
int tileWidth;

void processSegment(const cv::Mat& frame, cv::Mat& sobelOutput,
                    int firstOutputRow, int lastOutputRow) {
    const int outputWidth = frame.cols - 2;
    ensureGrayRingWidth(std::min(tileWidth, outputWidth) + 2);
    for (int left = 0; left < outputWidth; ) {
        const int count = std::min(tileWidth, outputWidth - left);
        const int inputWidth = count + 2;
        for (int sourceY = firstOutputRow; sourceY < lastOutputRow + 2; ++sourceY) {
            const uchar* src = frame.ptr<uchar>(sourceY) + 3 * left;
            uchar* gray = grayRing[sourceY % 3].ptr<uchar>(0);
            for (int x = 0; x < inputWidth; ++x) {
                const int i = 3 * x;
                gray[x] = static_cast<uchar>(
                    (kRedWeight * src[i + 2] + kGreenWeight * src[i + 1] +
                     kBlueWeight * src[i] + kGrayRounding) >> kGrayShift);
            }
            if (sourceY < firstOutputRow + 2) continue;
            const uchar* top = grayRing[(sourceY - 2) % 3].ptr<uchar>(0);
            const uchar* middle = grayRing[(sourceY - 1) % 3].ptr<uchar>(0);
            const uchar* bottom = grayRing[sourceY % 3].ptr<uchar>(0);
            uchar* dst = sobelOutput.ptr<uchar>(sourceY - 2) + left;
            for (int x = 1; x <= count; ++x) {
                const int gx = (top[x + 1] - top[x - 1]) +
                    2 * (middle[x + 1] - middle[x - 1]) +
                    (bottom[x + 1] - bottom[x - 1]);
                const int gy = (bottom[x - 1] + 2 * bottom[x] + bottom[x + 1]) -
                    (top[x - 1] + 2 * top[x] + top[x + 1]);
                dst[x - 1] = static_cast<uchar>(
                    std::min(255, std::abs(gx) + std::abs(gy)));
            }
        }
        left += count;
    }
}

int main(int argc, char** argv) {
    // Check number of arguments
    if (argc < 4) {
        std::cout << "Usage: " << argv[0]
                  << " <thread_count> <video_path> <iterations> [ - | display ] [tile_width]\n";
        return 1;
    }

    int threadCount = 0;
    try {
        threadCount = std::stoi(argv[1]);
    } catch (const std::exception&) {
        std::cout << "Invalid number of threads: " << argv[1] << "\n";
        return 1;
    }
    if (threadCount <= 0) {
        std::cout << "Invalid number of threads: " << threadCount << "\n";
        return 1;
    }

    const std::string defaultPath = "../../bbb_sunflower_2160p_60fps_normal.mp4";
    const std::string videoPath = argc > 2 ? argv[2] : defaultPath;

    const int iterations = argc > 3 ? std::stoi(argv[3]) : 1;

    // No output mode or "-" runs headless; "display" opens a window.
    const bool display = (argc > 4) && std::string(argv[4]) == "display";

    tileWidth = 256;
    if (argc > 5) {
        try {
            const std::string text(argv[5]);
            std::size_t parsed = 0;
            tileWidth = std::stoi(text, &parsed);
            if (parsed != text.size() || tileWidth <= 0) {
                throw std::invalid_argument("tile width");
            }
        }
        catch (const std::exception &) {
            std::cerr << "Tile width must be a positive integer: " << argv[5] << "\n";
            return 1;
        }
    }

    cv::VideoCapture video(videoPath);
    if (!video.isOpened()) {
        std::cout << "Could not open video: " << videoPath << "\n";
        return 1;
    }

    // Set single frame and read it
    auto frameTimeStart = std::chrono::steady_clock::now();
    video.set(cv::CAP_PROP_POS_FRAMES, 21120);
    auto frameTimeEnd = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::milli> frameTime = frameTimeEnd - frameTimeStart;
    
    cv::Mat frame;
    video.read(frame);
    const int rows = frame.rows;
    const int cols = frame.cols;
    cv::Mat sobelOutput(rows - 2, cols - 2, CV_8UC1);

    // Timing variables
    using namespace std::chrono;
    steady_clock::time_point startTime, endTime;
    double totalTime = 0.0;

    // Multhreading variables & objects
    RowWorkerPool workers(threadCount);
    cv::Mat refSobel, diff;
    ErrorStats errorStats;
    uint64_t refPixels = 0;

    for (int i = 0; i < iterations; ++i) {
        if (frame.empty()) break;

        startTime = std::chrono::steady_clock::now();
        workers.runRows(rows - 2, [&](int firstRow, int lastRow) {
            processSegment(frame, sobelOutput, firstRow, lastRow);
        });
        endTime = std::chrono::steady_clock::now();
        totalTime += std::chrono::duration<double, std::milli>(endTime - startTime).count();

    }

    if (display) {
        cv::namedWindow("Output", cv::WINDOW_NORMAL);
        cv::imshow("Output", sobelOutput);
        cv::waitKey(1);
    }

    // Single-threaded reference and error (outside all timed sections)
    cv::Mat gray_fixed(rows, cols, CV_8UC1);
    refSobel.create(rows - 2, cols - 2, CV_8UC1);
    
    // --- Fixed-point grayscale (Q8) using Mat::at<> ---
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const cv::Vec3b& p = frame.at<cv::Vec3b>(y, x);
            int v = (kRedWeight * p[2] + kGreenWeight * p[1] + kBlueWeight * p[0]
                 + kGrayRounding) >> kGrayShift; // Q8 -> 8-bit
            gray_fixed.at<uchar>(y, x) = static_cast<uchar>(v);
        }
    }
    
    // --- Approximate Sobel magnitude: |gx| + |gy| using Mat::at<> ---
    for (int y = 1; y < rows - 1; ++y) {
        for (int x = 1; x < cols - 1; ++x) {
            int top_left  = gray_fixed.at<uchar>(y - 1, x - 1);
            int top_mid   = gray_fixed.at<uchar>(y - 1, x);
            int top_right = gray_fixed.at<uchar>(y - 1, x + 1);

            int mid_left  = gray_fixed.at<uchar>(y, x - 1);
            int mid_right = gray_fixed.at<uchar>(y, x + 1);

            int bot_left  = gray_fixed.at<uchar>(y + 1, x - 1);
            int bot_mid   = gray_fixed.at<uchar>(y + 1, x);
            int bot_right = gray_fixed.at<uchar>(y + 1, x + 1);

            int gx = (top_right - top_left) +
                            2 * (mid_right - mid_left) +
                            (bot_right - bot_left);
            int gy = (bot_left + 2 * bot_mid + bot_right) -
                            (top_left + 2 * top_mid + top_right);

            int mag = std::abs(gx) + std::abs(gy); // approximate magnitude
            if (mag > 255) mag = 255;
            refSobel.at<uchar>(y - 1, x - 1) = static_cast<uchar>(mag);
        }
    }
    
    refPixels = refSobel.total();

    accumulateError(sobelOutput, refSobel, diff, errorStats);

    // Output statistics
    if (iterations > 1) {
        const double meanError = errorStats.pixels
            ? errorStats.sumAbsDiff / errorStats.pixels : 0.0;
        const bool checksumMatch = checksum(sobelOutput) == checksum(refSobel);
        const double time = totalTime / iterations;

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Configuration: tiling_" << threadCount << "T\n";
        std::cout << "Tile width: " << tileWidth << " output pixels\n";
        std::cout << "Thread count: " << threadCount << "\n";
        std::cout << "Iterations: " << iterations << "\n";
        std::cout << "Time to seek to frame 21120: " << frameTime.count() << " ms\n";
        std::cout << "Average time per frame: " << time << " ms\n";
        std::cout << "Multithreaded Loop Checksum: " << checksum(sobelOutput) << "\n";
        std::cout << "Scalar Reference Checksum: " << checksum(refSobel) << "\n";
        std::cout << "Checksums Match: " << (checksumMatch ? "Yes" : "No") << "\n";

        std::cout << std::setprecision(6);
        std::cout << "Mean absolute error: " << meanError << "\n";
        std::cout << "Max difference: " << errorStats.maxDiff << "\n";
        std::cout << "Differing pixels: " << errorStats.differingPixels
                  << " / " << refPixels << "\n";
    }

    video.release();
    cv::destroyAllWindows();
    return 0;
}
