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
5 executeables will be built:
- baseline
- final
- neon
- tiling
- combined

Where everything is:
- The reference code: baseline.hpp/cpp
- The final code: 
    combined_opts.hpp/cpp + row_worker_pool.hpp/cpp
    - Run the most optimized non-baseline version:
    ```sh
    ./combined 4 ../../bbb_sunflower_2160p_60fps_normal.mp4
    ```
    baseline.hpp/cpp
    - Run the most optimized version(which happens to be a baseline):
    ```sh
    ./baseline 4 ../../bbb_sunflower_2160p_60fps_normal.mp4
    ```
- Code needed to evaluate the two architectural changes: 
    - tiling.cpp/hpp + row_worker.cpp/hpp (used old versions with 3000 iternations as parameters)
    - neon.cpp/hpp + row_worker.cpp/hpp (used old versions with 3000 iternations as parameters)
- Build and run instructions: README.md(top of this file)
- Correctness test: Printed when 'iterations' > 1 for any of the executeables(in older versions)
- Raw timing and perf stat output: 
```sh
perf stat ./<executeable_name> <participants> <video_path> 