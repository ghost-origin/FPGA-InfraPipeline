#include "q8_gemv_accel.hpp"
#include <ap_fixed.h>
#include <hls_stream.h>

namespace {

// 48-bit fixed-point accumulator: 20 integer bits (±524288) + 28 fractional bits (3.7e-9 LSB > FP32 precision)
using acc_fixed_t = ap_fixed<48, 20>;

struct GrpPacket {
    ap_int<22> dot;
    float      ws;
    float      xs;
    ap_uint<1> is_last;
};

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

// Stage 1: Single flat continuous 256-beat AXI read burst across ALL rows (zero per-row bubble!)
template <int CH>
static void read_weight_stream(
    const ap_uint<64>* w_ch,
    int total_words,
    hls::stream<ap_uint<64>>& w_strm
) {
#pragma HLS INLINE off
READ_FLAT:
    for (int idx = 0; idx < total_words; ++idx) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=2952 max=328000 avg=7872
        w_strm.write(w_ch[idx]);
    }
}

// Stage 2A: Pure-integer flattened II=1 INT8 MAC engine (zero FP32, >200 MHz capable)
template <int CH>
static void int8_dot_stage(
    hls::stream<ap_uint<64>>& w_strm,
    const float xs_local[MAX_GROUPS],
    const ap_uint<64> xq_local[MAX_W_WORDS],
    int s_words,
    int w_words,
    int total_words,
    hls::stream<GrpPacket>& grp_strm
) {
#pragma HLS INLINE off
    float row_ws[MAX_GROUPS];
#pragma HLS BIND_STORAGE variable=row_ws type=ram_2p impl=lutram

    const int row_stride = s_words + w_words;
    int col = 0;
    ap_int<22> grp_dot = 0;

DOT_FLAT:
    for (int idx = 0; idx < total_words; ++idx) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=2952 max=328000 avg=7872
        ap_uint<64> word = w_strm.read();

        if (col < s_words) {
            int s_idx = col << 1;
            row_ws[s_idx] = bits_to_float(word.range(31, 0));
            if (s_idx + 1 < MAX_GROUPS) {
                row_ws[s_idx + 1] = bits_to_float(word.range(63, 32));
            }
        } else {
            int ww = col - s_words;
            ap_uint<64> x_word = xq_local[ww];

            ap_int<16> p0 = ap_int<8>(word.range( 7,  0)) * ap_int<8>(x_word.range( 7,  0));
            ap_int<16> p1 = ap_int<8>(word.range(15,  8)) * ap_int<8>(x_word.range(15,  8));
            ap_int<16> p2 = ap_int<8>(word.range(23, 16)) * ap_int<8>(x_word.range(23, 16));
            ap_int<16> p3 = ap_int<8>(word.range(31, 24)) * ap_int<8>(x_word.range(31, 24));
            ap_int<16> p4 = ap_int<8>(word.range(39, 32)) * ap_int<8>(x_word.range(39, 32));
            ap_int<16> p5 = ap_int<8>(word.range(47, 40)) * ap_int<8>(x_word.range(47, 40));
            ap_int<16> p6 = ap_int<8>(word.range(55, 48)) * ap_int<8>(x_word.range(55, 48));
            ap_int<16> p7 = ap_int<8>(word.range(63, 56)) * ap_int<8>(x_word.range(63, 56));

            ap_int<19> sum8 = (ap_int<17>(p0) + ap_int<17>(p1))
                            + (ap_int<17>(p2) + ap_int<17>(p3))
                            + (ap_int<17>(p4) + ap_int<17>(p5))
                            + (ap_int<17>(p6) + ap_int<17>(p7));

            int sub = ww & 3;
            ap_int<22> next_dot = (sub == 0) ? ap_int<22>(sum8) : ap_int<22>(grp_dot + sum8);
            grp_dot = next_dot;

            if (sub == 3) {
                int g = ww >> 2;
                GrpPacket pkt;
                pkt.dot     = next_dot;
                pkt.ws      = row_ws[g];
                pkt.xs      = xs_local[g];
                pkt.is_last = (col == row_stride - 1) ? ap_uint<1>(1) : ap_uint<1>(0);
                grp_strm.write(pkt);
            }
        }

        if (col == row_stride - 1) {
            col = 0;
        } else {
            col = col + 1;
        }
    }
}

// Stage 2B: Decoupled FP32 scaling + single-cycle 48-bit fixed-point accumulation (II=1, >137 MHz!)
template <int CH>
static void fp32_reduce_stage(
    hls::stream<GrpPacket>& grp_strm,
    int total_groups,
    hls::stream<float>& row_strm
) {
#pragma HLS INLINE off
    acc_fixed_t acc = 0;
    bool clr = true;

REDUCE_FLAT:
    for (int i = 0; i < total_groups; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=648 max=72000 avg=1728
        GrpPacket pkt = grp_strm.read();
        float term_f = static_cast<float>(pkt.dot) * (pkt.ws * pkt.xs);
        acc_fixed_t term_fx = static_cast<acc_fixed_t>(term_f);
        acc_fixed_t next_acc = clr ? term_fx : static_cast<acc_fixed_t>(acc + term_fx);
        acc = next_acc;
        clr = false;

        if (pkt.is_last) {
            row_strm.write(static_cast<float>(next_acc));
            clr = true;
        }
    }
}

// Stage 3: On-chip hardware Argmax + conditional DDR3 writeback (skips 128 KB write when argmax_only=1)
template <int CH>
static void write_and_argmax_stage(
    hls::stream<float>& row_strm,
    ap_uint<64>* y_ch,
    int rows_per_ch,
    int argmax_only,
    int& ch_best_row,
    float& ch_best_val
) {
#pragma HLS INLINE off
    float y_even = 0.0f;
    int   best_r = 0;
    float best_v = -1e30f;

WRITE_ROWS:
    for (int r = 0; r < rows_per_ch; ++r) {
#pragma HLS PIPELINE II=4
#pragma HLS LOOP_TRIPCOUNT min=72 max=8000 avg=192
        float row_sum = row_strm.read();

        if (r == 0 || row_sum > best_v) {
            best_v = row_sum;
            best_r = r;
        }

        if ((r & 1) == 0) {
            y_even = row_sum;
        } else if (argmax_only == 0) {
            ap_uint<64> packed;
            packed.range(31, 0)  = float_to_bits(y_even);
            packed.range(63, 32) = float_to_bits(row_sum);
            y_ch[r >> 1] = packed;
        }
    }
    ch_best_row = best_r;
    ch_best_val = best_v;
}

template <int CH>
static void run_channel_dataflow(
    const ap_uint<64>* w_ch,
    ap_uint<64>* y_ch,
    const float xs_local[MAX_GROUPS],
    const ap_uint<64> xq_local[MAX_W_WORDS],
    int s_words,
    int w_words,
    int rows_per_ch,
    int argmax_only,
    int& ch_best_row,
    float& ch_best_val
) {
#pragma HLS DATAFLOW
    hls::stream<ap_uint<64>> w_strm("w_strm");
#pragma HLS STREAM variable=w_strm depth=16
    hls::stream<GrpPacket> grp_strm("grp_strm");
#pragma HLS STREAM variable=grp_strm depth=8
    hls::stream<float> row_strm("row_strm");
#pragma HLS STREAM variable=row_strm depth=8

    const int total_words  = rows_per_ch * (s_words + w_words);
    const int total_groups = rows_per_ch * (w_words >> 2);

    read_weight_stream<CH>(w_ch, total_words, w_strm);
    int8_dot_stage<CH>(w_strm, xs_local, xq_local, s_words, w_words, total_words, grp_strm);
    fp32_reduce_stage<CH>(grp_strm, total_groups, row_strm);
    write_and_argmax_stage<CH>(row_strm, y_ch, rows_per_ch, argmax_only, ch_best_row, ch_best_val);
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
    int rows_per_ch,
    int argmax_only,
    int& br0, float& bv0,
    int& br1, float& bv1,
    int& br2, float& bv2,
    int& br3, float& bv3
) {
#pragma HLS DATAFLOW
    run_channel_dataflow<0>(w0, y0, xs0, xq0, s_words, w_words, rows_per_ch, argmax_only, br0, bv0);
    run_channel_dataflow<1>(w1, y1, xs1, xq1, s_words, w_words, rows_per_ch, argmax_only, br1, bv1);
    run_channel_dataflow<2>(w2, y2, xs2, xq2, s_words, w_words, rows_per_ch, argmax_only, br2, bv2);
    run_channel_dataflow<3>(w3, y3, xs3, xq3, s_words, w_words, rows_per_ch, argmax_only, br3, bv3);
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
    int rows_per_ch,
    int argmax_only,
    int* best_idx,
    float* best_val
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
#pragma HLS INTERFACE s_axilite port=argmax_only bundle=control
#pragma HLS INTERFACE s_axilite port=best_idx    bundle=control
#pragma HLS INTERFACE s_axilite port=best_val    bundle=control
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

    int   br0 = 0, br1 = 0, br2 = 0, br3 = 0;
    float bv0 = -1e30f, bv1 = -1e30f, bv2 = -1e30f, bv3 = -1e30f;

    load_input_x(x_in, s_words, w_words, xs0, xs1, xs2, xs3, xq0, xq1, xq2, xq3);
    compute_all_channels(
        w0, w1, w2, w3,
        y0, y1, y2, y3,
        xs0, xs1, xs2, xs3,
        xq0, xq1, xq2, xq3,
        s_words, w_words, rows_per_ch, argmax_only,
        br0, bv0, br1, bv1, br2, bv2, br3, bv3
    );

    // 4-way final Argmax merge across HP0..HP3
    int   g_idx = br0;
    float g_val = bv0;
    if (bv1 > g_val) { g_val = bv1; g_idx = rows_per_ch + br1; }
    if (bv2 > g_val) { g_val = bv2; g_idx = (rows_per_ch << 1) + br2; }
    if (bv3 > g_val) { g_val = bv3; g_idx = rows_per_ch * 3 + br3; }

    *best_idx = g_idx;
    *best_val = g_val;
}

} // extern "C"
