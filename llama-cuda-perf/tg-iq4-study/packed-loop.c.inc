    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *) kvalues_iq4nl));
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);

    __m256 accum = _mm256_setzero_ps();
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t * qs = x[ibl].qs;
        const int8_t * q8 = y[ibl].qs;
        uint16_t sh = x[ibl].scales_h;
        __m256i sumi_lo = _mm256_setzero_si256();
        __m256i sumi_hi = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K/64; ++ib) {
            // Each 128-bit lane holds the weights of a different 32-value group.
            const __m256i packed = _mm256_loadu_si256((const __m256i *) (qs + 32*ib));
            const __m256i q4_lo = _mm256_shuffle_epi8(values, _mm256_and_si256(packed, nibble_mask));
            const __m256i q4_hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(packed, 4), nibble_mask));
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *) (q8 + 64*ib));
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *) (q8 + 64*ib + 32));
            const __m256i q8_lo = _mm256_permute2x128_si256(q8_1, q8_2, 0x20);
            const __m256i q8_hi = _mm256_permute2x128_si256(q8_1, q8_2, 0x31);
            const int ls1 = ((x[ibl].scales_l[ib] & 0xf) | ((sh << 4) & 0x30)) - 32;
            const int ls2 = ((x[ibl].scales_l[ib] >>  4) | ((sh << 2) & 0x30)) - 32;
            sh >>= 4;
            const __m256i scale = MM256_SET_M128I(_mm_set1_epi16(ls2), _mm_set1_epi16(ls1));

            sumi_lo = _mm256_add_epi32(sumi_lo, _mm256_madd_epi16(mul_add_epi8(q4_lo, q8_lo), scale));
            sumi_hi = _mm256_add_epi32(sumi_hi, _mm256_madd_epi16(mul_add_epi8(q4_hi, q8_hi), scale));
        }
        // Restore the four low and four high lanes before float conversion.
        const __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(sumi_lo), _mm256_extracti128_si256(sumi_lo, 1));
        const __m128i hi = _mm_add_epi32(_mm256_castsi256_si128(sumi_hi), _mm256_extracti128_si256(sumi_hi, 1));
        accum = _mm256_fmadd_ps(_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(x[ibl].d)*y[ibl].d),
                               _mm256_cvtepi32_ps(MM256_SET_M128I(hi, lo)), accum);
    }

    *s = hsum_float_8(accum);
