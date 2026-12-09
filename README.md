# cpe4420-final-project

Build Instructions:
1. Clone the repository to desired location
2. Add a build directory and navigate to it
```sh
mkdir -p build
cd build
cmake ..
cmake --build .
```

3. Run cmake + make to get the 4 executeables:
```sh
cmake .. 
make 
```
4 executeables will be built:
- baseline
- neon
- tiling
- combined

Where everything is:
- The reference code: baseline.hpp/cpp
- The final code: 
    combined_opts.hpp/cpp + row_worker_pool.hpp/cpp
    - Run the most optimized non-baseline version:
    ```sh
    ./combined 2 ../../bbb_sunflower_2160p_60fps_normal.mp4 3000 -
    ```
    baseline.hpp/cpp
    - Run the most optimized version(which happens to be a baseline):
    ```sh
    ./baseline 4 ../../bbb_sunflower_2160p_60fps_normal.mp4 3000 -
    ```
- Code needed to evaluate the two architectural changes: 
    - tiling.cpp/hpp + row_worker.cpp/hpp
    - neon.cpp/hpp + row_worker.cpp/hpp
- Build and run instructions: README.md(top of this file)
- Correctness test: Printed when 'iterations' > 1 for any of the executeables
- Raw timing and perf stat output: 
```sh
perf state ./<executeable_name> <participants> <video_path> <iteration> [display|-] [tile_width(if applicable)]
```