#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <condition_variable>
#include <cstdint>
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

#include "combined_opts.hpp"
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

int tileWidth = 4096;

void processSegment(const cv::Mat& frame, cv::Mat& sobelOutput,
                int firstOutputRow, int lastOutputRow) {
    const int outputWidth = frame.cols - 2;
    ensureGrayRingWidth(std::min(tileWidth, outputWidth) + 2);

    // OpenCV stores the pixels as interleaved BGR bytes.
    const uint8x8_t blueWeight = vdup_n_u8(kBlueWeight);
    const uint8x8_t greenWeight = vdup_n_u8(kGreenWeight);
    const uint8x8_t redWeight = vdup_n_u8(kRedWeight);

    // Each strip includes one input pixel on either side of its output.
    for (int left = 0; left < outputWidth; ) {
        const int count = std::min(tileWidth, outputWidth - left);
        const int width = count + 2;
    // Sobel output y needs grayscale input rows y, y + 1, and y + 2.
    for (int sourceY = firstOutputRow; sourceY < lastOutputRow + 2; ++sourceY) {
        const uchar* src = frame.ptr<uchar>(sourceY) + 3 * left;
        uchar* gray = grayRing[sourceY % 3].ptr<uchar>(0);
        
        int x = 0;
        for (; x + 16 <= width; x += 16) {
            // Load 16 BGR pixels and separate them into three vectors.
            const uint8x16x3_t bgr = vld3q_u8(src + 3 * x);

            // Calculate the first 8 grayscale pixels using 16-bit sums.
            uint16x8_t low = vmull_u8(vget_low_u8(bgr.val[0]), blueWeight);
            low = vmlal_u8(low, vget_low_u8(bgr.val[1]), greenWeight);
            low = vmlal_u8(low, vget_low_u8(bgr.val[2]), redWeight);

            // Calculate the remaining 8 pixels.
            uint16x8_t high = vmull_u8(vget_high_u8(bgr.val[0]), blueWeight);
            high = vmlal_u8(high, vget_high_u8(bgr.val[1]), greenWeight);
            high = vmlal_u8(high, vget_high_u8(bgr.val[2]), redWeight);

            // Round, shift right by 8, and narrow back to 8-bit pixels.
            const uint8x8_t grayLow = vrshrn_n_u16(low, kGrayShift);
            const uint8x8_t grayHigh = vrshrn_n_u16(high, kGrayShift);
            vst1q_u8(gray + x, vcombine_u8(grayLow, grayHigh));
        }

        // Handle any pixels left over when width is not a multiple of 16.
        for (; x < width; ++x) {
            const int i = 3 * x;
            gray[x] = static_cast<uchar>(
                (kRedWeight * src[i + 2] +
                kGreenWeight * src[i + 1] +
                kBlueWeight * src[i] +
                kGrayRounding) >> kGrayShift);
        }

        // Once three consecutive grayscale rows exist, produce the
        // Sobel row whose top input is sourceY - 2.
        if (sourceY < firstOutputRow + 2) {
            continue;
        }

        const uchar* top = grayRing[(sourceY - 2) % 3].ptr<uchar>(0);
        const uchar* middle = grayRing[(sourceY - 1) % 3].ptr<uchar>(0);
        const uchar* bottom = grayRing[sourceY % 3].ptr<uchar>(0);
        uchar* dst = sobelOutput.ptr<uchar>(sourceY - 2) + left;

        x = 1;
        for (; x + 16 < width; x += 16) {
            uint8x16_t top_left  = vld1q_u8(top + x - 1);
            uint8x16_t top_center = vld1q_u8(top + x);
            uint8x16_t top_right = vld1q_u8(top + x + 1);
            int16x8_t top_diff_low = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(top_right), vget_low_u8(top_left)));
            int16x8_t top_diff_high = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(top_right), vget_high_u8(top_left)));
            uint16x8_t top_sum_low = vaddl_u8(vget_low_u8(top_left), vget_low_u8(top_right));
            top_sum_low = vaddq_u16(top_sum_low, vshll_n_u8(vget_low_u8(top_center), 1));
            uint16x8_t top_sum_high = vaddl_u8(vget_high_u8(top_left), vget_high_u8(top_right));
            top_sum_high = vaddq_u16(top_sum_high, vshll_n_u8(vget_high_u8(top_center), 1));

            uint8x16_t middle_left  = vld1q_u8(middle + x - 1);
            uint8x16_t middle_right = vld1q_u8(middle + x + 1);
            int16x8_t middle_diff_low = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(middle_right), vget_low_u8(middle_left)));
            int16x8_t middle_diff_high = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(middle_right), vget_high_u8(middle_left)));

            uint8x16_t bottom_left  = vld1q_u8(bottom + x - 1);
            uint8x16_t bottom_center = vld1q_u8(bottom + x);
            uint8x16_t bottom_right = vld1q_u8(bottom + x + 1);
            int16x8_t bottom_diff_low = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(bottom_right), vget_low_u8(bottom_left)));
            int16x8_t bottom_diff_high = vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(bottom_right), vget_high_u8(bottom_left)));
            uint16x8_t bottom_sum_low = vaddl_u8(vget_low_u8(bottom_left), vget_low_u8(bottom_right));
            bottom_sum_low = vaddq_u16(bottom_sum_low, vshll_n_u8(vget_low_u8(bottom_center), 1));
            uint16x8_t bottom_sum_high = vaddl_u8(vget_high_u8(bottom_left), vget_high_u8(bottom_right));
            bottom_sum_high = vaddq_u16(bottom_sum_high, vshll_n_u8(vget_high_u8(bottom_center), 1));

            int16x8_t gx_low = vaddq_s16(vaddq_s16(top_diff_low, vshlq_n_s16(middle_diff_low, 1)), bottom_diff_low);
            int16x8_t gx_high = vaddq_s16(vaddq_s16(top_diff_high, vshlq_n_s16(middle_diff_high, 1)), bottom_diff_high);

            int16x8_t gy_low = vreinterpretq_s16_u16(vsubq_u16(bottom_sum_low, top_sum_low));
            int16x8_t gy_high = vreinterpretq_s16_u16(vsubq_u16(bottom_sum_high, top_sum_high));

            int16x8_t mag_low = vaddq_s16(vabsq_s16(gx_low), vabsq_s16(gy_low));
            int16x8_t mag_high = vaddq_s16(vabsq_s16(gx_high), vabsq_s16(gy_high));

            uint8x8_t result_low = vqmovun_s16(mag_low);
            uint8x8_t result_high = vqmovun_s16(mag_high);
            
            uint8x16_t result = vcombine_u8(result_low, result_high); // Clamp each lane to 0–255
            vst1q_u8(dst + x - 1, result);
        }

        // scalar loop
        for (; x < width - 1; ++x) {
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
                  << " [thread_count] [video_path] [iterations] [ - | display ]\n";
        return 1;
    }

    if (const char* value = std::getenv("TILING_WIDTH")) {
        try {
            std::string text(value);
            std::size_t parsed = 0;
            tileWidth = std::stoi(text, &parsed);
            if (parsed != text.size() || tileWidth <= 0) throw std::invalid_argument("tile width");
        } catch (const std::exception&) {
            std::cerr << "TILING_WIDTH must be a positive integer\n";
            return 1;
        }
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

    // Output mode: no arg = window, "-" = headless with no files, otherwise display window
    const bool display = (argc > 4) && std::string(argv[4]) == "display";

    cv::VideoCapture video(videoPath);
    if (!video.isOpened()) {
        std::cout << "Could not open video: " << videoPath << "\n";
        return 1;
    }

    // Set single frame and read it
    // Time this section
    auto frameTimeStart = std::chrono::steady_clock::now();
    video.set(cv::CAP_PROP_POS_FRAMES, 21120);
    auto frameTimeEnd = std::chrono::steady_clock::now();
    std::chrono::duration<double, std::milli> frameTime = frameTimeEnd - frameTimeStart;
    
    cv::Mat frame;
    video.read(frame);
    if (frame.empty() || frame.rows < 3 || frame.cols < 3 || frame.type() != CV_8UC3) {
        std::cerr << "Could not read a valid BGR frame at index 21120\n";
        return 1;
    }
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
        std::cout << "Configuration: combinedOpts_" << threadCount << "T\n";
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
