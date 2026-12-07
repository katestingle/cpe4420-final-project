#include <array>
#include <cstdint>
#include <thread>
#include <arm_neon.h>
#include <opencv2/opencv.hpp>

constexpr int kGrayShift = 8;
constexpr int kRedWeight = 54;    // round(0.2126 * 256)
constexpr int kGreenWeight = 183; // round(0.7152 * 256)
constexpr int kBlueWeight = 18;   // round(0.0722 * 256)
constexpr int kGrayRounding = 1 << (kGrayShift - 1);

struct ErrorStats {
    double sumAbsDiff = 0.0;
    uint64_t pixels = 0;
    uint64_t differingPixels = 0;
    int maxDiff = 0;
};

// processSegment is called concurrently, so the ring must not be shared
// between workers.  Each thread gets one reusable three-row ring.

thread_local std::array<cv::Mat, 3> grayRing;

void ensureGrayRingWidth(int width);

void processSegment(const cv::Mat& frame, cv::Mat& sobelOutput,
                int firstOutputRow, int lastOutputRow);

void accumulateError(const cv::Mat& test, const cv::Mat& reference,
                    cv::Mat& diff, ErrorStats& stats);