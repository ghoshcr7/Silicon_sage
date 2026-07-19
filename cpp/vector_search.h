// vector_search.h
// Public C interface for the fast cosine-similarity top-K search routine.
//
// This header is intentionally minimal so it can be consumed from Python via
// ctypes.  The single exported function computes the cosine similarity between
// one query vector and a matrix of embedding vectors, then returns the indices
// and scores of the K most similar rows.
//
// extern "C" disables C++ name mangling so ctypes can locate the symbol by its
// plain C name ("cosine_topk") inside the compiled shared library.

#ifndef VECTOR_SEARCH_H
#define VECTOR_SEARCH_H

#ifdef __cplusplus
extern "C" {
#endif

// Compute the top-K most cosine-similar vectors to `query`.
//
// Parameters:
//   matrix       - pointer to n_vectors * dim floats (row-major embeddings)
//   query        - pointer to `dim` floats (the query embedding)
//   n_vectors    - number of rows (embedding vectors) in `matrix`
//   dim          - dimensionality of each vector
//   k            - number of top results requested
//   out_indices  - caller-allocated int[k], filled with the best row indices
//   out_scores   - caller-allocated float[k], filled with the matching scores
void cosine_topk(float* matrix, float* query, int n_vectors, int dim, int k,
                 int* out_indices, float* out_scores);

#ifdef __cplusplus
}
#endif

#endif  // VECTOR_SEARCH_H
