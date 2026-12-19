#include "q8_gemv_accel.hpp"
#include <ap_fixed.h>
#include <hls_stream.h>

namespace {

// 48-bit fixed-point accumulator: 20 integer bits (+/-524288) + 28 fractional bits
using acc_fixed_t = ap_fixed<48, 20>;

struct GrpPacket4 {
    ap_int<22> dot[MAX_BATCH];
    float      ws;
    float      xs[MAX_BATCH];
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

inline ap_int<16> mul8_dsp(ap_int<8> a, ap_int<8> b) {
#pragma HLS INLINE
    ap_int<16> r = a * b;
#pragma HLS BIND_OP variable=r op=mul impl=dsp
    return r;
}

inline ap_int<16> mul8_fab(ap_int<8> a, ap_int<8> b) {
#pragma HLS INLINE
    ap_int<16> r = a * b;
#pragma HLS BIND_OP variable=r op=mul impl=fabric
    return r;
}

static void load_input_x(
    const ap_uint<64>* x_in,
    int s_words,
    int w_words,
    int batch_size,
    float xs0[MAX_BATCH][MAX_GROUPS],
    float xs1[MAX_BATCH][MAX_GROUPS],
    float xs2[MAX_BATCH][MAX_GROUPS],
    float xs3[MAX_BATCH][MAX_GROUPS],
    ap_uint<64> xq0[MAX_BATCH][MAX_W_WORDS],
    ap_uint<64> xq1[MAX_BATCH][MAX_W_WORDS],
    ap_uint<64> xq2[MAX_BATCH][MAX_W_WORDS],
    ap_uint<64> xq3[MAX_BATCH][MAX_W_WORDS]
) {
#pragma HLS INLINE off
    int offset = 0;
LOAD_BATCH:
    for (int b = 0; b < batch_size; ++b) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=4
    LOAD_XS:
        for (int sw = 0; sw < s_words; ++sw) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=5 max=80 avg=12
            ap_uint<64> word = x_in[offset + sw];
            float s_lo = bits_to_float(word.range(31, 0));
            float s_hi = bits_to_float(word.range(63, 32));
            int idx = sw * 2;
            xs0[b][idx] = s_lo;
            xs1[b][idx] = s_lo;
            xs2[b][idx] = s_lo;
            xs3[b][idx] = s_lo;
            if (idx + 1 < MAX_GROUPS) {
                xs0[b][idx + 1] = s_hi;
                xs1[b][idx + 1] = s_hi;
                xs2[b][idx + 1] = s_hi;
                xs3[b][idx + 1] = s_hi;
            }
        }
    LOAD_XQ:
        for (int ww = 0; ww < w_words; ++ww) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=36 max=640 avg=96
            ap_uint<64> word = x_in[offset + s_words + ww];
            xq0[b][ww] = word;
            xq1[b][ww] = word;
            xq2[b][ww] = word;
            xq3[b][ww] = word;
        }
        offset += (s_words + w_words);
    }
}

// Stage 1: Flat continuous AXI read burst across ALL rows (reads each weight byte ONCE for B=1..4)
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
#pragma HLS LOOP_TRIPCOUNT min=2952 max=328000 avg=82944
        w_strm.write(w_ch[idx]);
    }
}

// Stage 2A: Pure-integer flattened II=1 4-batch weight-reuse INT8 MAC engine
template <int CH>
static void int8_dot_stage(
    hls::stream<ap_uint<64>>& w_strm,
    const float xs_local[MAX_BATCH][MAX_GROUPS],
    const ap_uint<64> xq_local[MAX_BATCH][MAX_W_WORDS],
    int s_words,
    int w_words,
    int total_words,
    hls::stream<GrpPacket4>& grp_strm
) {
#pragma HLS INLINE off
    float row_ws[MAX_GROUPS];
#pragma HLS BIND_STORAGE variable=row_ws type=ram_2p impl=lutram

    const int row_stride = s_words + w_words;
    int col = 0;
    ap_int<22> grp_dot[MAX_BATCH];
#pragma HLS ARRAY_PARTITION variable=grp_dot complete
    for (int b = 0; b < MAX_BATCH; ++b) {
#pragma HLS UNROLL
        grp_dot[b] = 0;
    }

DOT_FLAT:
    for (int idx = 0; idx < total_words; ++idx) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=2952 max=328000 avg=82944
        ap_uint<64> word = w_strm.read();

        if (col < s_words) {
            int s_idx = col << 1;
            row_ws[s_idx] = bits_to_float(word.range(31, 0));
            if (s_idx + 1 < MAX_GROUPS) {
                row_ws[s_idx + 1] = bits_to_float(word.range(63, 32));
            }
        } else {
            int ww = col - s_words;
            int sub = ww & 3;
            int g = ww >> 2;
            float ws_cur = (sub == 3) ? row_ws[g] : 0.0f;
            ap_uint<1> last_flag = (col == row_stride - 1) ? ap_uint<1>(1) : ap_uint<1>(0);
            GrpPacket4 pkt;
            pkt.ws = ws_cur;
            pkt.is_last = last_flag;

        BATCH_MAC:
            for (int b = 0; b < MAX_BATCH; ++b) {
#pragma HLS UNROLL
                ap_uint<64> x_word = xq_local[b][ww];
                ap_int<16> p0, p1, p2, p3, p4, p5, p6, p7;
                // Balance DSP48E1 vs LUT: batches 0..2 use DSPs, batch 3 uses fabric
                if (b < 3) {
                    p0 = mul8_dsp(ap_int<8>(word.range( 7,  0)), ap_int<8>(x_word.range( 7,  0)));
                    p1 = mul8_dsp(ap_int<8>(word.range(15,  8)), ap_int<8>(x_word.range(15,  8)));
                    p2 = mul8_dsp(ap_int<8>(word.range(23, 16)), ap_int<8>(x_word.range(23, 16)));
                    p3 = mul8_dsp(ap_int<8>(word.range(31, 24)), ap_int<8>(x_word.range(31, 24)));
                    p4 = mul8_dsp(ap_int<8>(word.range(39, 32)), ap_int<8>(x_word.range(39, 32)));
                    p5 = mul8_dsp(ap_int<8>(word.range(47, 40)), ap_int<8>(x_word.range(47, 40)));
                    p6 = mul8_dsp(ap_int<8>(word.range(55, 48)), ap_int<8>(x_word.range(55, 48)));
                    p7 = mul8_dsp(ap_int<8>(word.range(63, 56)), ap_int<8>(x_word.range(63, 56)));
                } else {
                    p0 = mul8_fab(ap_int<8>(word.range( 7,  0)), ap_int<8>(x_word.range( 7,  0)));
                    p1 = mul8_fab(ap_int<8>(word.range(15,  8)), ap_int<8>(x_word.range(15,  8)));
                    p2 = mul8_fab(ap_int<8>(word.range(23, 16)), ap_int<8>(x_word.range(23, 16)));
                    p3 = mul8_fab(ap_int<8>(word.range(31, 24)), ap_int<8>(x_word.range(31, 24)));
                    p4 = mul8_fab(ap_int<8>(word.range(39, 32)), ap_int<8>(x_word.range(39, 32)));
                    p5 = mul8_fab(ap_int<8>(word.range(47, 40)), ap_int<8>(x_word.range(47, 40)));
                    p6 = mul8_fab(ap_int<8>(word.range(55, 48)), ap_int<8>(x_word.range(55, 48)));
                    p7 = mul8_fab(ap_int<8>(word.range(63, 56)), ap_int<8>(x_word.range(63, 56)));
                }

                ap_int<19> sum8 = (ap_int<17>(p0) + ap_int<17>(p1))
                                + (ap_int<17>(p2) + ap_int<17>(p3))
                                + (ap_int<17>(p4) + ap_int<17>(p5))
                                + (ap_int<17>(p6) + ap_int<17>(p7));

                ap_int<22> next_dot = (sub == 0) ? ap_int<22>(sum8) : ap_int<22>(grp_dot[b] + sum8);
                grp_dot[b] = next_dot;
                pkt.dot[b] = next_dot;
                pkt.xs[b]  = (sub == 3) ? xs_local[b][g] : 0.0f;
            }

            if (sub == 3) {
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

// Stage 2B: Time-multiplexed FP32 scaling + single-cycle 48-bit fixed-point accumulation (1 unit/ch!)
template <int CH>
static void fp32_reduce_stage(
    hls::stream<GrpPacket4>& grp_strm,
    int total_groups,
    int batch_size,
    hls::stream<float>& row_strm
) {
#pragma HLS INLINE off
    acc_fixed_t acc[MAX_BATCH];
    bool clr[MAX_BATCH];
#pragma HLS ARRAY_PARTITION variable=acc complete
#pragma HLS ARRAY_PARTITION variable=clr complete
    for (int b = 0; b < MAX_BATCH; ++b) {
#pragma HLS UNROLL
        acc[b] = 0;
        clr[b] = true;
    }

    GrpPacket4 pkt;
    const int total_red = total_groups * batch_size;
    int b = 0;

REDUCE_FLAT:
    for (int idx = 0; idx < total_red; ++idx) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=648 max=288000 avg=73728
        if (b == 0) {
            pkt = grp_strm.read();
        }
        ap_int<22> d_cur = pkt.dot[b];
        float xs_cur = pkt.xs[b];
        float term_f = static_cast<float>(d_cur) * (pkt.ws * xs_cur);
        acc_fixed_t term_fx = static_cast<acc_fixed_t>(term_f);
        acc_fixed_t next_acc = clr[b] ? term_fx : static_cast<acc_fixed_t>(acc[b] + term_fx);
        acc[b] = next_acc;
        clr[b] = false;

        if (pkt.is_last) {
            row_strm.write(static_cast<float>(next_acc));
            clr[b] = true;
        }

        if (b == batch_size - 1) {
            b = 0;
        } else {
            b = b + 1;
        }
    }
}

// Stage 3: Fused ReLU + per-batch on-chip Argmax + contiguous DDR3 writeback
template <int CH>
static void write_and_act_stage(
    hls::stream<float>& row_strm,
    int rows_per_ch,
    int batch_size,
    int act_mode,
    ap_uint<64>* y_ch,
    int& br0, float& bv0,
    int& br1, float& bv1,
    int& br2, float& bv2,
    int& br3, float& bv3
) {
#pragma HLS INLINE off
    float y_even = 0.0f;
    int   best_r[MAX_BATCH] = {0, 0, 0, 0};
    float best_v[MAX_BATCH] = {-1e30f, -1e30f, -1e30f, -1e30f};
#pragma HLS ARRAY_PARTITION variable=best_r complete
#pragma HLS ARRAY_PARTITION variable=best_v complete

    const int total_out = rows_per_ch * batch_size;
    int r = 0;
    int b = 0;

WRITE_FLAT:
    for (int idx = 0; idx < total_out; ++idx) {
#pragma HLS PIPELINE II=2
#pragma HLS LOOP_TRIPCOUNT min=72 max=32000 avg=3072
        float val = row_strm.read();
        if (act_mode == 1 && val < 0.0f) {
            val = 0.0f;
        }

        if (r == 0 || val > best_v[b]) {
            best_v[b] = val;
            best_r[b] = r;
        }

        if ((idx & 1) == 0) {
            y_even = val;
        } else if (act_mode != 2) {
            ap_uint<64> packed;
            packed.range(31, 0)  = float_to_bits(y_even);
            packed.range(63, 32) = float_to_bits(val);
            y_ch[idx >> 1] = packed;
        }

        if (b == batch_size - 1) {
            b = 0;
            r = r + 1;
        } else {
            b = b + 1;
        }
    }

    br0 = best_r[0]; bv0 = best_v[0];
    br1 = best_r[1]; bv1 = best_v[1];
    br2 = best_r[2]; bv2 = best_v[2];
    br3 = best_r[3]; bv3 = best_v[3];
}

template <int CH>
static void run_channel_dataflow(
    const ap_uint<64>* w_ch,
    ap_uint<64>* y_ch,
    const float xs_local[MAX_BATCH][MAX_GROUPS],
    const ap_uint<64> xq_local[MAX_BATCH][MAX_W_WORDS],
    int s_words,
    int w_words,
    int rows_per_ch,
    int batch_size,
    int act_mode,
    int& br0, float& bv0,
    int& br1, float& bv1,
    int& br2, float& bv2,
    int& br3, float& bv3
) {
#pragma HLS DATAFLOW
    hls::stream<ap_uint<64>> w_strm("w_strm");
#pragma HLS STREAM variable=w_strm depth=16
    hls::stream<GrpPacket4> grp_strm("grp_strm");
#pragma HLS STREAM variable=grp_strm depth=8
    hls::stream<float> row_strm("row_strm");
#pragma HLS STREAM variable=row_strm depth=16

    const int total_words  = rows_per_ch * (s_words + w_words);
    const int total_groups = rows_per_ch * (w_words >> 2);

    read_weight_stream<CH>(w_ch, total_words, w_strm);
    int8_dot_stage<CH>(w_strm, xs_local, xq_local, s_words, w_words, total_words, grp_strm);
    fp32_reduce_stage<CH>(grp_strm, total_groups, batch_size, row_strm);
    write_and_act_stage<CH>(
        row_strm, rows_per_ch, batch_size, act_mode, y_ch,
        br0, bv0, br1, bv1, br2, bv2, br3, bv3
    );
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
    const float xs0[MAX_BATCH][MAX_GROUPS],
    const float xs1[MAX_BATCH][MAX_GROUPS],
    const float xs2[MAX_BATCH][MAX_GROUPS],
    const float xs3[MAX_BATCH][MAX_GROUPS],
    const ap_uint<64> xq0[MAX_BATCH][MAX_W_WORDS],
    const ap_uint<64> xq1[MAX_BATCH][MAX_W_WORDS],
    const ap_uint<64> xq2[MAX_BATCH][MAX_W_WORDS],
    const ap_uint<64> xq3[MAX_BATCH][MAX_W_WORDS],
    int s_words,
    int w_words,
    int rows_per_ch,
    int batch_size,
    int act_mode,
    int& br00, float& bv00, int& br01, float& bv01, int& br02, float& bv02, int& br03, float& bv03,
    int& br10, float& bv10, int& br11, float& bv11, int& br12, float& bv12, int& br13, float& bv13,
    int& br20, float& bv20, int& br21, float& bv21, int& br22, float& bv22, int& br23, float& bv23,
    int& br30, float& bv30, int& br31, float& bv31, int& br32, float& bv32, int& br33, float& bv33
) {
#pragma HLS DATAFLOW
    run_channel_dataflow<0>(w0, y0, xs0, xq0, s_words, w_words, rows_per_ch, batch_size, act_mode,
                            br00, bv00, br01, bv01, br02, bv02, br03, bv03);
    run_channel_dataflow<1>(w1, y1, xs1, xq1, s_words, w_words, rows_per_ch, batch_size, act_mode,
                            br10, bv10, br11, bv11, br12, bv12, br13, bv13);
    run_channel_dataflow<2>(w2, y2, xs2, xq2, s_words, w_words, rows_per_ch, batch_size, act_mode,
                            br20, bv20, br21, bv21, br22, bv22, br23, bv23);
    run_channel_dataflow<3>(w3, y3, xs3, xq3, s_words, w_words, rows_per_ch, batch_size, act_mode,
                            br30, bv30, br31, bv31, br32, bv32, br33, bv33);
}

inline int merge_4ch_best(
    int rows_per_ch,
    int r0, float v0, int r1, float v1, int r2, float v2, int r3, float v3
) {
#pragma HLS INLINE
    int idx = r0;
    float val = v0;
    if (v1 > val) { val = v1; idx = rows_per_ch + r1; }
    if (v2 > val) { val = v2; idx = (rows_per_ch << 1) + r2; }
    if (v3 > val) { idx = rows_per_ch * 3 + r3; }
    return idx;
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
    int batch_size,
    int act_mode,
    int* best_idx0,
    int* best_idx1,
    int* best_idx2,
    int* best_idx3
) {
#pragma HLS INTERFACE m_axi port=x_in bundle=gmem0 offset=slave depth=2880  max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=w0   bundle=gmem0 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y0   bundle=gmem0 offset=slave depth=16384 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE m_axi port=w1   bundle=gmem1 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y1   bundle=gmem1 offset=slave depth=16384 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE m_axi port=w2   bundle=gmem2 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y2   bundle=gmem2 offset=slave depth=16384 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE m_axi port=w3   bundle=gmem3 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y3   bundle=gmem3 offset=slave depth=16384 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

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
#pragma HLS INTERFACE s_axilite port=batch_size  bundle=control
#pragma HLS INTERFACE s_axilite port=act_mode    bundle=control
#pragma HLS INTERFACE s_axilite port=best_idx0   bundle=control
#pragma HLS INTERFACE s_axilite port=best_idx1   bundle=control
#pragma HLS INTERFACE s_axilite port=best_idx2   bundle=control
#pragma HLS INTERFACE s_axilite port=best_idx3   bundle=control
#pragma HLS INTERFACE s_axilite port=return      bundle=control

    float xs0[MAX_BATCH][MAX_GROUPS], xs1[MAX_BATCH][MAX_GROUPS];
    float xs2[MAX_BATCH][MAX_GROUPS], xs3[MAX_BATCH][MAX_GROUPS];
#pragma HLS ARRAY_PARTITION variable=xs0 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=xs1 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=xs2 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=xs3 dim=1 complete
#pragma HLS BIND_STORAGE variable=xs0 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=xs1 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=xs2 type=ram_2p impl=lutram
#pragma HLS BIND_STORAGE variable=xs3 type=ram_2p impl=lutram

    ap_uint<64> xq0[MAX_BATCH][MAX_W_WORDS], xq1[MAX_BATCH][MAX_W_WORDS];
    ap_uint<64> xq2[MAX_BATCH][MAX_W_WORDS], xq3[MAX_BATCH][MAX_W_WORDS];
#pragma HLS ARRAY_PARTITION variable=xq0 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=xq1 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=xq2 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=xq3 dim=1 complete
#pragma HLS BIND_STORAGE variable=xq0 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xq1 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xq2 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xq3 type=ram_2p impl=bram

    if (batch_size < 1) batch_size = 1;
    if (batch_size > MAX_BATCH) batch_size = MAX_BATCH;

    const int n_groups = n >> 5;
    const int s_words  = (n_groups + 1) >> 1;
    const int w_words  = n >> 3;

    int br00=0, br01=0, br02=0, br03=0, br10=0, br11=0, br12=0, br13=0;
    int br20=0, br21=0, br22=0, br23=0, br30=0, br31=0, br32=0, br33=0;
    float bv00=-1e30f, bv01=-1e30f, bv02=-1e30f, bv03=-1e30f;
    float bv10=-1e30f, bv11=-1e30f, bv12=-1e30f, bv13=-1e30f;
    float bv20=-1e30f, bv21=-1e30f, bv22=-1e30f, bv23=-1e30f;
    float bv30=-1e30f, bv31=-1e30f, bv32=-1e30f, bv33=-1e30f;

    load_input_x(x_in, s_words, w_words, batch_size, xs0, xs1, xs2, xs3, xq0, xq1, xq2, xq3);
    compute_all_channels(
        w0, w1, w2, w3,
        y0, y1, y2, y3,
        xs0, xs1, xs2, xs3,
        xq0, xq1, xq2, xq3,
        s_words, w_words, rows_per_ch, batch_size, act_mode,
        br00, bv00, br01, bv01, br02, bv02, br03, bv03,
        br10, bv10, br11, bv11, br12, bv12, br13, bv13,
        br20, bv20, br21, bv21, br22, bv22, br23, bv23,
        br30, bv30, br31, bv31, br32, bv32, br33, bv33
    );

    *best_idx0 = merge_4ch_best(rows_per_ch, br00, bv00, br10, bv10, br20, bv20, br30, bv30);
    *best_idx1 = merge_4ch_best(rows_per_ch, br01, bv01, br11, bv11, br21, bv21, br31, bv31);
    *best_idx2 = merge_4ch_best(rows_per_ch, br02, bv02, br12, bv12, br22, bv22, br32, bv32);
    *best_idx3 = merge_4ch_best(rows_per_ch, br03, bv03, br13, bv13, br23, bv23, br33, bv33);
}

} // extern "C"
