#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <algorithm>
#include <queue>
#include <list>
#include <tuple>

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

#ifdef ParallelProvider_IntelTBB
#include <tbb/parallel_for.h>
#else
#include <omp.h>
#endif

static inline float snndpc_l2_distance(const float* a, const float* b, int d) {
	float sum = 0.0f;
	int u = 0;
#if defined(__AVX2__)
	if (d >= 8) {
		__m256 acc0 = _mm256_setzero_ps();
		if (d >= 32) {
			__m256 acc1 = _mm256_setzero_ps();
			__m256 acc2 = _mm256_setzero_ps();
			__m256 acc3 = _mm256_setzero_ps();
			for (; u + 32 <= d; u += 32) {
				__m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + u), _mm256_loadu_ps(b + u));
				__m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + u + 8), _mm256_loadu_ps(b + u + 8));
				__m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + u + 16), _mm256_loadu_ps(b + u + 16));
				__m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(a + u + 24), _mm256_loadu_ps(b + u + 24));
#if defined(__FMA__)
				acc0 = _mm256_fmadd_ps(d0, d0, acc0);
				acc1 = _mm256_fmadd_ps(d1, d1, acc1);
				acc2 = _mm256_fmadd_ps(d2, d2, acc2);
				acc3 = _mm256_fmadd_ps(d3, d3, acc3);
#else
				acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(d0, d0));
				acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(d1, d1));
				acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(d2, d2));
				acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(d3, d3));
#endif
			}
			acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
		}
		for (; u + 8 <= d; u += 8) {
			__m256 diff = _mm256_sub_ps(_mm256_loadu_ps(a + u), _mm256_loadu_ps(b + u));
#if defined(__FMA__)
			acc0 = _mm256_fmadd_ps(diff, diff, acc0);
#else
			acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(diff, diff));
#endif
		}
		__m128 lo = _mm256_castps256_ps128(acc0);
		__m128 hi = _mm256_extractf128_ps(acc0, 1);
		__m128 v = _mm_add_ps(lo, hi);
		v = _mm_add_ps(v, _mm_movehl_ps(v, v));
		v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
		sum = _mm_cvtss_f32(v);
	}
#elif defined(__SSE2__)
	if (d >= 4) {
		__m128 acc0 = _mm_setzero_ps();
		if (d >= 16) {
			__m128 acc1 = _mm_setzero_ps();
			__m128 acc2 = _mm_setzero_ps();
			__m128 acc3 = _mm_setzero_ps();
			for (; u + 16 <= d; u += 16) {
				__m128 d0 = _mm_sub_ps(_mm_loadu_ps(a + u), _mm_loadu_ps(b + u));
				__m128 d1 = _mm_sub_ps(_mm_loadu_ps(a + u + 4), _mm_loadu_ps(b + u + 4));
				__m128 d2 = _mm_sub_ps(_mm_loadu_ps(a + u + 8), _mm_loadu_ps(b + u + 8));
				__m128 d3 = _mm_sub_ps(_mm_loadu_ps(a + u + 12), _mm_loadu_ps(b + u + 12));
				acc0 = _mm_add_ps(acc0, _mm_mul_ps(d0, d0));
				acc1 = _mm_add_ps(acc1, _mm_mul_ps(d1, d1));
				acc2 = _mm_add_ps(acc2, _mm_mul_ps(d2, d2));
				acc3 = _mm_add_ps(acc3, _mm_mul_ps(d3, d3));
			}
			acc0 = _mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3));
		}
		for (; u + 4 <= d; u += 4) {
			__m128 diff = _mm_sub_ps(_mm_loadu_ps(a + u), _mm_loadu_ps(b + u));
			acc0 = _mm_add_ps(acc0, _mm_mul_ps(diff, diff));
		}
		__m128 v = _mm_add_ps(acc0, _mm_movehl_ps(acc0, acc0));
		v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
		sum = _mm_cvtss_f32(v);
	}
#else
	if (d >= 4) {
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (; u + 4 <= d; u += 4) {
			float d0 = a[u] - b[u];
			float d1 = a[u + 1] - b[u + 1];
			float d2 = a[u + 2] - b[u + 2];
			float d3 = a[u + 3] - b[u + 3];
			s0 += d0 * d0;
			s1 += d1 * d1;
			s2 += d2 * d2;
			s3 += d3 * d3;
		}
		sum = (s0 + s1) + (s2 + s3);
	}
#endif
	for (; u < d; u++) {
		const float diff = a[u] - b[u];
		sum += diff * diff;
	}
	return std::sqrt(sum);
}

auto SNNDPC(int k, int n, int d, int nc, float* data) {
	const int unassigned = -1;
	const float infinity = std::numeric_limits<float>::infinity();

	// Compute distance
	// --------------------------------------------------------------------------------

	const auto distance = new float[n * n];
	for (int i = 0; i < n; i++) {
		distance[i * n + i] = 0.0f;
		const float* row_i = data + static_cast<size_t>(i) * d;
		for (int j = 0; j < i; j++) {
			const float dist = snndpc_l2_distance(row_i, data + static_cast<size_t>(j) * d, d);
			distance[i * n + j] = dist;
			distance[j * n + i] = dist;
		}
	}

	// Compute neighbor
	// --------------------------------------------------------------------------------

	const auto indexDistanceAsc = new int[n * n];
	const auto indexNeighbor = new int[n * k];
#ifdef ParallelProvider_IntelTBB
	tbb::parallel_for(0, n, [&](int i) {
#else // @formatter:off
	#pragma omp parallel for
	for (int i = 0; i < n; i++) {
#endif // @formatter:on
		std::iota(indexDistanceAsc + i * n, indexDistanceAsc + i * n + n, 0);
		std::sort(indexDistanceAsc + i * n, indexDistanceAsc + i * n + n, [&](int a, int b) { return distance[i * n + a] < distance[i * n + b]; });
		std::copy(indexDistanceAsc + i * n, indexDistanceAsc + i * n + k, indexNeighbor + i * k);
		std::sort(indexNeighbor + i * k, indexNeighbor + (i + 1) * k); // For set_intersection()
#ifdef ParallelProvider_IntelTBB
	});
#else // @formatter:off
	}
#endif // @formatter:on

	// Compute shared neighbor
	// --------------------------------------------------------------------------------

	const auto indexSharedNeighbor = new int[n * n * k];
	const auto numSharedNeighbor = new int[n * n];
#ifdef ParallelProvider_IntelTBB
	tbb::parallel_for(0, n, [&](int i) {
#else // @formatter:off
		#pragma omp parallel for
	for (int i = 0; i < n; i++) {
#endif // @formatter:on
		numSharedNeighbor[i * n + i] = 0;
		for (int j = 0; j < i; j++) {
			numSharedNeighbor[j * n + i] = numSharedNeighbor[i * n + j] = std::set_intersection(
				indexNeighbor + i * k, indexNeighbor + (i + 1) * k,
				indexNeighbor + j * k, indexNeighbor + (j + 1) * k,
				indexSharedNeighbor + i * n * k + j * k
			) - (indexSharedNeighbor + i * n * k + j * k);
			std::copy(
				indexSharedNeighbor + i * n * k + j * k,
				indexSharedNeighbor + i * n * k + j * k + numSharedNeighbor[i * n + j],
				indexSharedNeighbor + j * n * k + i * k
			);
		}
#ifdef ParallelProvider_IntelTBB
	});
#else // @formatter:off
	}
#endif // @formatter:on

	// Compute similarity
	// --------------------------------------------------------------------------------

	const auto similarity = new float[n * n];
	std::fill(similarity, similarity + n * n, 0.0f);
	for (int i = 0; i < n; i++) {
		const float* dist_i = distance + static_cast<size_t>(i) * n;
		for (int j = 0; j < i; j++) {
			const int sharedCount = numSharedNeighbor[i * n + j];
			if (sharedCount < 2) continue;
			const auto first = indexSharedNeighbor + static_cast<size_t>(i) * n * k + static_cast<size_t>(j) * k;
			const auto last = first + sharedCount;
			if (std::binary_search(first, last, i) && std::binary_search(first, last, j)) {
				const float* dist_j = distance + static_cast<size_t>(j) * n;
				float sum = 0.0f;
				for (int u = 0; u < sharedCount; u++) {
					const int shared = first[u];
					sum += dist_i[shared] + dist_j[shared];
				}
				const float cnt = static_cast<float>(sharedCount);
				similarity[j * n + i] = similarity[i * n + j] = (cnt * cnt) / sum;
			}
		}
	}
	delete[] indexSharedNeighbor;

	// Compute ρ
	// --------------------------------------------------------------------------------

	const auto rho = new float[n];
	const auto similarityDesc = new float[n];
	for (int i = 0; i < n; i++) {
		std::copy(similarity + i * n, similarity + (i + 1) * n, similarityDesc);
		std::partial_sort(similarityDesc, similarityDesc + k, similarityDesc + n, std::greater<>());
		rho[i] = std::accumulate(similarityDesc, similarityDesc + k, 0);
	}
	delete[] similarity;
	delete[] similarityDesc;

	// Compute δ
	// --------------------------------------------------------------------------------

	const auto delta = new float[n];
	const auto distanceNeighborSum = new float[n];
	const auto indexRhoDesc = new int[n];
	std::fill(delta, delta + n, infinity);
	std::fill(distanceNeighborSum, distanceNeighborSum + n, 0);
	for (int i = 0; i < n; i++)
		for (int j = 0; j < k; j++)
			distanceNeighborSum[i] += distance[i * n + indexNeighbor[i * k + j]];
	std::iota(indexRhoDesc, indexRhoDesc + n, 0);
	std::sort(indexRhoDesc, indexRhoDesc + n, [&](int a, int b) { return rho[a] > rho[b]; });
	for (int i = 1; i < n; i++) {
		const int a = indexRhoDesc[i];
		const float* dist_a = distance + static_cast<size_t>(a) * n;
		const float sum_a = distanceNeighborSum[a];
		float min_delta = infinity;
		for (int j = 0; j < i; j++) {
			const int b = indexRhoDesc[j];
			const float candidate = dist_a[b] * (sum_a + distanceNeighborSum[b]);
			if (candidate < min_delta) min_delta = candidate;
		}
		delta[a] = min_delta;
	}
	delta[indexRhoDesc[0]] = -infinity;
	delta[indexRhoDesc[0]] = *std::max_element(delta, delta + n);
	delete[] distance;
	delete[] distanceNeighborSum;
	delete[] indexRhoDesc;

	// Compute γ
	// --------------------------------------------------------------------------------

	const auto gamma = new float[n];
	for (int i = 0; i < n; i++)
		gamma[i] = rho[i] * delta[i];
	delete[] rho;
	delete[] delta;

	// Compute centroid
	// --------------------------------------------------------------------------------

	const auto indexAssignment = new int[n];
	const auto indexCentroid = new int[nc];
	const auto indexGammaDesc = new int[n];
	std::fill(indexAssignment, indexAssignment + n, unassigned);
	std::iota(indexGammaDesc, indexGammaDesc + n, 0);
	std::sort(indexGammaDesc, indexGammaDesc + n, [&](int a, int b) { return gamma[a] > gamma[b]; });
	std::copy(indexGammaDesc, indexGammaDesc + nc, indexCentroid);
	std::sort(indexCentroid, indexCentroid + nc);
	for (int i = 0; i < nc; i++)
		indexAssignment[indexCentroid[i]] = i;
	delete[] gamma;
	delete[] indexGammaDesc;


	// Assign non centroid step 1
	// --------------------------------------------------------------------------------

	std::queue<int> queue;
	for (int i = 0; i < nc; i++)
		queue.push(indexCentroid[i]);
	while (!queue.empty()) {
		int a = queue.front();
		queue.pop();
		for (int i = 0; i < k; i++) {
			int b = indexNeighbor[a * k + i];
			if (indexAssignment[b] == unassigned && numSharedNeighbor[a * n + b] * 2 >= k) {
				indexAssignment[b] = indexAssignment[a];
				queue.push(b);
			}
		}
	}
	delete[] indexNeighbor;
	delete[] numSharedNeighbor;

	// Assign non centroid step 2
	// --------------------------------------------------------------------------------

	std::list<int> indexUnassigned;
	for (int i = 0; i < n; i++)
		if (indexAssignment[i] == unassigned)
			indexUnassigned.push_back(i);

	int numUnassigned = indexUnassigned.size();
	const auto numNeighborAssignment = new int[numUnassigned * nc];
	while (numUnassigned) {
		std::fill(numNeighborAssignment, numNeighborAssignment + numUnassigned * nc, 0);
		int i = 0;
		for (const auto& a : indexUnassigned) {
			for (int j = 0; j < k; j++) {
				int b = indexDistanceAsc[a * n + j];
				if (indexAssignment[b] != unassigned)
					++numNeighborAssignment[i * nc + indexAssignment[b]];
			}
			i++;
		}
		if (int most = *std::max_element(numNeighborAssignment, numNeighborAssignment + numUnassigned * nc)) {
			auto it = indexUnassigned.begin();
			for (int j = 0; j < numUnassigned; j++) {
				const auto first = numNeighborAssignment + j * nc;
				const auto last = numNeighborAssignment + (j + 1) * nc;
				const auto current = std::find(first, last, most); // In MATLAB, if multiple hits, the last will be used
				if (current == last) ++it;
				else {
					indexAssignment[*it] = current - first;
					it = indexUnassigned.erase(it);
				}
			}
			numUnassigned = indexUnassigned.size();
		} else k++;
	}
	delete[] indexDistanceAsc;
	delete[] numNeighborAssignment;

	// Return
	// --------------------------------------------------------------------------------

	return std::tuple{indexCentroid, indexAssignment};
}