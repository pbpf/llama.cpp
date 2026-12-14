#if defined(__AVX2__)
static inline __m256i unpack_q4q5_K_scales_avx2(const void * block) {
    // The first 16 bytes consist of d, dmin, and the 12 packed scale bytes.
    const __m128i packed = _mm_loadu_si128((const __m128i *) block);
    const __m128i nibble_order = _mm_setr_epi8(4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m128i upper_order = _mm_setr_epi8(-1, -1, -1, -1, 4, 5, 6, 7, -1, -1, -1, -1, 8, 9, 10, 11);

    __m128i lower = _mm_shuffle_epi8(packed, nibble_order);
    lower = _mm_blend_epi16(lower, _mm_srli_epi16(lower, 4), 0xc0);
    lower = _mm_and_si128(lower, _mm_setr_epi32(0x3f3f3f3f, 0x0f0f0f0f, 0x3f3f3f3f, 0x0f0f0f0f));
    const __m128i upper = _mm_and_si128(_mm_srli_epi16(_mm_shuffle_epi8(packed, upper_order), 2), _mm_set1_epi8(0x30));
    return _mm256_cvtepu8_epi16(_mm_or_si128(lower, upper));
}
#endif

