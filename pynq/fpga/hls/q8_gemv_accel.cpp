#include "q8_gemv_accel.hpp"

namespace {

inline float bits_to_float(ap_uint<32> b) {
#pragma HLS INLINE
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = static_cast<uint32_t>(b);
    return cvt.f;
}

inline ap_uint<32> float_to_bits(float f) {
#pragma HLS INLINE
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.f = f;
    return static_cast<ap_uint<32>>(cvt.u);
}

static void load_input_x(
    const ap_uint<64>* x_in,
    int s_words,
    int w_words,
    float xs0[MAX_GROUPS],
    float xs1[MAX_GROUPS],
    float xs2[MAX_GROUPS],
    float xs3[MAX_GROUPS],
    ap_uint<64> xq0[MAX_W_WORDS],
    ap_uint<64> xq1[MAX_W_WORDS],
    ap_uint<64> xq2[MAX_W_WORDS],
    ap_uint<64> xq3[MAX_W_WORDS]
) {
#pragma HLS INLINE off
LOAD_XS:
    for (int sw = 0; sw < s_words; ++sw) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=5 max=80 avg=12
        ap_uint<64> word = x_in[sw];
        float s_lo = bits_to_float(word.range(31, 0));
        float s_hi = bits_to_float(word.range(63, 32));
        int idx = sw * 2;
        xs0[idx] = s_lo;
        xs1[idx] = s_lo;
        xs2[idx] = s_lo;
        xs3[idx] = s_lo;
        if (idx + 1 < MAX_GROUPS) {
            xs0[idx + 1] = s_hi;
            xs1[idx + 1] = s_hi;
            xs2[idx + 1] = s_hi;
            xs3[idx + 1] = s_hi;
        }
    }

LOAD_XQ:
    for (int ww = 0; ww < w_words; ++ww) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=36 max=640 avg=96
        ap_uint<64> word = x_in[s_words + ww];
        xq0[ww] = word;
        xq1[ww] = word;
        xq2[ww] = word;
        xq3[ww] = word;
    }
}

template <int CH>
static void run_channel(
    const ap_uint<64>* w_ch,
    ap_uint<64>* y_ch,
    const float xs_local[MAX_GROUPS],
    const ap_uint<64> xq_local[MAX_W_WORDS],
    int s_words,
    int w_words,
    int rows_per_ch
) {
#pragma HLS INLINE off
    float row_ws[MAX_GROUPS];
#pragma HLS BIND_STORAGE variable=row_ws type=ram_2p impl=lutram

    const int row_stride = s_words + w_words;
    float y_even = 0.0f;

ROW_LOOP:
    for (int r = 0; r < rows_per_ch; ++r) {
#pragma HLS LOOP_TRIPCOUNT min=72 max=8000 avg=192
        const int base = r * row_stride;

    READ_WS:
        for (int sw = 0; sw < s_words; ++sw) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=5 max=80 avg=12
            ap_uint<64> sw_word = w_ch[base + sw];
            int idx = sw * 2;
            row_ws[idx] = bits_to_float(sw_word.range(31, 0));
            if (idx + 1 < MAX_GROUPS) {
                row_ws[idx + 1] = bits_to_float(sw_word.range(63, 32));
            }
        }

        // 4-way interleaved FP32 accumulators (each lane updated once every 16 cycles > 7-cycle fadd latency!)
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma HLS ARRAY_PARTITION variable=acc complete
        ap_int<22> grp_dot = 0;

    DOT_LOOP:
        for (int ww = 0; ww < w_words; ++ww) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=acc inter distance=16 true
#pragma HLS LOOP_TRIPCOUNT min=36 max=640 avg=96
            ap_uint<64> w_word = w_ch[base + s_words + ww];
            ap_uint<64> x_word = xq_local[ww];

            ap_int<16> p0 = ap_int<8>(w_word.range( 7,  0)) * ap_int<8>(x_word.range( 7,  0));
            ap_int<16> p1 = ap_int<8>(w_word.range(15,  8)) * ap_int<8>(x_word.range(15,  8));
            ap_int<16> p2 = ap_int<8>(w_word.range(23, 16)) * ap_int<8>(x_word.range(23, 16));
            ap_int<16> p3 = ap_int<8>(w_word.range(31, 24)) * ap_int<8>(x_word.range(31, 24));
            ap_int<16> p4 = ap_int<8>(w_word.range(39, 32)) * ap_int<8>(x_word.range(39, 32));
            ap_int<16> p5 = ap_int<8>(w_word.range(47, 40)) * ap_int<8>(x_word.range(47, 40));
            ap_int<16> p6 = ap_int<8>(w_word.range(55, 48)) * ap_int<8>(x_word.range(55, 48));
            ap_int<16> p7 = ap_int<8>(w_word.range(63, 56)) * ap_int<8>(x_word.range(63, 56));

            ap_int<19> sum8 = (ap_int<17>(p0) + ap_int<17>(p1))
                            + (ap_int<17>(p2) + ap_int<17>(p3))
                            + (ap_int<17>(p4) + ap_int<17>(p5))
                            + (ap_int<17>(p6) + ap_int<17>(p7));

            int sub = ww & 3;
            ap_int<22> next_dot = (sub == 0) ? ap_int<22>(sum8) : ap_int<22>(grp_dot + sum8);
            grp_dot = next_dot;

            if (sub == 3) {
                int g = ww >> 2;
                float term = static_cast<float>(next_dot) * (row_ws[g] * xs_local[g]);
                acc[g & 3] += term;
            }
        }

        float row_sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        if ((r & 1) == 0) {
            y_even = row_sum;
        } else {
            ap_uint<64> packed;
            packed.range(31, 0)  = float_to_bits(y_even);
            packed.range(63, 32) = float_to_bits(row_sum);
            y_ch[r >> 1] = packed;
        }
    }
}

static void compute_all_channels(
    const ap_uint<64>* w0,
    const ap_uint<64>* w1,
    const ap_uint<64>* w2,
    const ap_uint<64>* w3,
    ap_uint<64>* y0,
    ap_uint<64>* y1,
    ap_uint<64>* y2,
    ap_uint<64>* y3,
    const float xs0[MAX_GROUPS],
    const float xs1[MAX_GROUPS],
    const float xs2[MAX_GROUPS],
    const float xs3[MAX_GROUPS],
    const ap_uint<64> xq0[MAX_W_WORDS],
    const ap_uint<64> xq1[MAX_W_WORDS],
    const ap_uint<64> xq2[MAX_W_WORDS],
    const ap_uint<64> xq3[MAX_W_WORDS],
    int s_words,
    int w_words,
    int rows_per_ch
) {
#pragma HLS DATAFLOW
    run_channel<0>(w0, y0, xs0, xq0, s_words, w_words, rows_per_ch);
    run_channel<1>(w1, y1, xs1, xq1, s_words, w_words, rows_per_ch);
    run_channel<2>(w2, y2, xs2, xq2, s_words, w_words, rows_per_ch);
    run_channel<3>(w3, y3, xs3, xq3, s_words, w_words, rows_per_ch);
}

} // namespace

extern "C" {

void q8_gemv_accel(
    const ap_uint<64>* x_in,
    const ap_uint<64>* w0,
    const ap_uint<64>* w1,
    const ap_uint<64>* w2,
    const ap_uint<64>* w3,
    ap_uint<64>* y0,
    ap_uint<64>* y1,
    ap_uint<64>* y2,
    ap_uint<64>* y3,
    int n,
    int rows_per_ch
) {
#pragma HLS INTERFACE m_axi port=x_in bundle=gmem0 offset=slave depth=720   max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=w0   bundle=gmem0 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y0   bundle=gmem0 offset=slave depth=4096  max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE m_axi port=w1   bundle=gmem1 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y1   bundle=gmem1 offset=slave depth=4096  max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE m_axi port=w2   bundle=gmem2 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y2   bundle=gmem2 offset=slave depth=4096  max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE m_axi port=w3   bundle=gmem3 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y3   bundle=gmem3 offset=slave depth=4096  max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE s_axilite port=x_in        bundle=control
#pragma HLS INTERFACE s_axilite port=w0          bundle=control
#pragma HLS INTERFACE s_axilite port=w1          bundle=control
#pragma HLS INTERFACE s_axilite port=w2          bundle=control
#pragma HLS INTERFACE s_axilite port=w3          bundle=control
#pragma HLS INTERFACE s_axilite port=y0          bundle=control
#pragma HLS INTERFACE s_axilite port=y1          bundle=control
#pragma HLS INTERFACE s_axilite port=y2          bundle=control
#pragma HLS INTERFACE s_axilite port=y3          bundle=control
#pragma HLS INTERFACE s_axilite port=n           bundle=control
#pragma HLS INTERFACE s_axilite port=rows_per_ch bundle=control
#pragma HLS INTERFACE s_axilite port=return      bundle=control

    float xs0[MAX_GROUPS], xs1[MAX_GROUPS], xs2[MAX_GROUPS], xs3[MAX_GROUPS];
#pragma HLS BIND_STORAGE variable=xs0 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=xs1 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=xs2 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=xs3 type=ram_2p impl=lutram

    ap_uint<64> xq0[MAX_W_WORDS], xq1[MAX_W_WORDS], xq2[MAX_W_WORDS], xq3[MAX_W_WORDS];
#pragma HLS BIND_STORAGE variable=xq0 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xq1 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xq2 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xq3 type=ram_2p impl=bram

    const int n_groups = n >> 5;
    const int s_words  = (n_groups + 1) >> 1;
    const int w_words  = n >> 3;

    load_input_x(x_in, s_words, w_words, xs0, xs1, xs2, xs3, xq0, xq1, xq2, xq3);
    compute_all_channels(
        w0, w1, w2, w3,
        y0, y1, y2, y3,
        xs0, xs1, xs2, xs3,
        xq0, xq1, xq2, xq3,
        s_words, w_words, rows_per_ch
    );
}

} // extern "C"
