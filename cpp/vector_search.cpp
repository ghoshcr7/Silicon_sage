// vector_search.cpp
// Fast cosine-similarity top-K search implemented in plain C++ (no external
// dependencies).  Compiled into a shared library and called from Python via
// ctypes.  This is the "hot loop" of the RAG retriever: given a query embedding
// and a matrix of chunk embeddings, it finds the K best matches.

#include "vector_search.h"

#include <algorithm>  // std::partial_sort, std::min
#include <cmath>      // std::sqrt
#include <vector>     // std::vector

// Compute cosine similarity for every row of `matrix` against `query`, then
// select the top `k` scoring rows.  Results are written into caller-provided
// out_indices / out_scores buffers.
void cosine_topk(float* matrix, float* query, int n_vectors, int dim, int k,
                 int* out_indices, float* out_scores) {
    // Pre-compute the L2 norm of the query vector once (shared by all rows).
    double query_norm = 0.0;
    for (int d = 0; d < dim; ++d) {
        query_norm += static_cast<double>(query[d]) * query[d];
    }
    query_norm = std::sqrt(query_norm);
    if (query_norm == 0.0) query_norm = 1e-8;  // avoid divide-by-zero

    // Score every vector: dot(query, row) / (||query|| * ||row||).
    // We keep (score, index) pairs so we can sort by score afterwards.
    std::vector<std::pair<float, int>> scored;
    scored.reserve(n_vectors);

    for (int i = 0; i < n_vectors; ++i) {
        const float* row = matrix + static_cast<size_t>(i) * dim;
        double dot = 0.0;
        double row_norm = 0.0;
        for (int d = 0; d < dim; ++d) {
            dot += static_cast<double>(query[d]) * row[d];
            row_norm += static_cast<double>(row[d]) * row[d];
        }
        row_norm = std::sqrt(row_norm);
        if (row_norm == 0.0) row_norm = 1e-8;
        float score = static_cast<float>(dot / (query_norm * row_norm));
        scored.emplace_back(score, i);
    }

    // Clamp k to the number of available vectors.
    int top = std::min(k, n_vectors);

    // Partially sort so the highest scores come first (descending order).
    std::partial_sort(
        scored.begin(), scored.begin() + top, scored.end(),
        [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first;
        });

    // Copy the winners into the output buffers.
    for (int i = 0; i < top; ++i) {
        out_scores[i] = scored[i].first;
        out_indices[i] = scored[i].second;
    }
    // If k > n_vectors, pad the remaining slots with sentinel values.
    for (int i = top; i < k; ++i) {
        out_scores[i] = -1.0f;
        out_indices[i] = -1;
    }
}
