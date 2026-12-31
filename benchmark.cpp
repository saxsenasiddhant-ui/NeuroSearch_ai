// Usage: ./bench            (10000 vectors, 16 dims)
//        ./bench 10000 768  (vectors, dims)
#define main server_main   // main.cpp ka server main() rename, taaki classes reuse ho sakein
#include "main.cpp"
#undef main
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    int N   = argc > 1 ? std::atoi(argv[1]) : 10000;
    int D   = argc > 2 ? std::atoi(argv[2]) : 16;
    int Q   = 500, K = 10, EF = 50;   // EF = 50, app jaisa hi

    // Synthetic clustered data (fixed seed, har run same data)
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::normal_distribution<float> noise(0.0f, 0.2f);
    std::vector<std::vector<float>> centers(50, std::vector<float>(D));
    for (auto& c : centers) for (auto& x : c) x = uni(rng);
    auto sample = [&]() {
        std::vector<float> v = centers[rng() % centers.size()];
        for (auto& x : v) x += noise(rng);
        return v;
    };

    DistFn dist = cosine;
    BruteForce bf;
    HNSW hnsw(16, 200);

    printf("Building index: %d vectors, %d dims (wait karo)...\n", N, D);
    fflush(stdout);
    for (int i = 1; i <= N; i++) {
        VectorItem v{i, "", "", sample()};
        bf.insert(v);
        hnsw.insert(v, dist);
    }

    std::vector<std::vector<float>> queries;
    for (int i = 0; i < Q; i++) queries.push_back(sample());

    using clk = std::chrono::high_resolution_clock;
    std::vector<std::vector<std::pair<float,int>>> exact, approx;

    auto t0 = clk::now();
    for (auto& q : queries) exact.push_back(bf.knn(q, K, dist));
    auto t1 = clk::now();
    for (auto& q : queries) approx.push_back(hnsw.knn(q, K, EF, dist));
    auto t2 = clk::now();

    int hit = 0;
    for (int i = 0; i < Q; i++) {
        std::set<int> truth;
        for (auto& p : exact[i]) truth.insert(p.second);
        for (auto& p : approx[i]) hit += (int)truth.count(p.second);
    }

    double bfMs   = std::chrono::duration<double, std::milli>(t1 - t0).count() / Q;
    double hnswMs = std::chrono::duration<double, std::milli>(t2 - t1).count() / Q;

    printf("Brute Force : %.3f ms/query\n", bfMs);
    printf("HNSW        : %.3f ms/query\n", hnswMs);
    printf("Speedup     : %.1fx\n", bfMs / hnswMs);
    printf("Recall@10   : %.1f%%\n", 100.0 * hit / (Q * K));
    return 0;
}
