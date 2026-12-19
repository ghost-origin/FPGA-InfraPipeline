#include "q8_gemv_accel.hpp"
#include "act_luts.hpp"
#include <ap_fixed.h>
#include <hls_stream.h>

namespace {

using acc_fixed_t = ap_fixed<36, 16>;

struct GrpPacket4 {
    ap_int<22> dot[MAX_BATCH];
    float      ws;
    float      xs[MAX_BATCH];
    ap_uint<1> is_last;
};

struct PairPacket {
    acc_fixed_t v0;
    acc_fixed_t v1;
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

inline float bf16_to_float(ap_uint<16> h) {
#pragma HLS INLINE
    ap_uint<32> b = static_cast<ap_uint<32>>(h) << 16;
    return bits_to_float(b);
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

inline ap_int<16> mul4x8_fab(ap_int<4> a, ap_int<8> b) {
#pragma HLS INLINE
    ap_int<12> p = a * b;
#pragma HLS BIND_OP variable=p op=mul impl=fabric
    return static_cast<ap_int<16>>(p);
}

inline acc_fixed_t float_to_acc36(float f) {
#pragma HLS INLINE
    ap_uint<32> bits = float_to_bits(f);
    ap_uint<1> sign = bits[31];
    int exp = static_cast<int>(bits.range(30, 23)) - 127;
    ap_uint<24> mant = (ap_uint<1>(1), bits.range(22, 0));
    ap_int<36> raw = 0;
    if (exp >= -20) {
        ap_uint<35> mag;
        if (exp > 14) {
            mag = ap_uint<35>("0x7FFFFFFFF", 16);
        } else {
            int rshift = 14 - exp;
            mag = (ap_uint<35>(mant) << 11) >> rshift;
        }
        raw = sign ? ap_int<36>(-ap_int<36>(mag)) : ap_int<36>(mag);
    }
    acc_fixed_t res;
    res.range(35, 0) = raw.range(35, 0);
    return res;
}

inline ap_int<8> quant_round_clamp(float vf) {
#pragma HLS INLINE
    ap_uint<32> bits = float_to_bits(vf);
    ap_uint<1> sign = bits[31];
    int exp = static_cast<int>(bits.range(30, 23)) - 127;
    if (exp < -1) return ap_int<8>(0);
    if (exp >= 7) return sign ? ap_int<8>(-127) : ap_int<8>(127);
    ap_uint<24> mant = (ap_uint<1>(1), bits.range(22, 0));
    int rshift = 22 - exp;
    ap_uint<9> mag2 = static_cast<ap_uint<9>>(mant >> rshift);
    ap_uint<8> mag = static_cast<ap_uint<8>>((mag2 + 1) >> 1);
    if (mag > 127) mag = 127;
    return sign ? ap_int<8>(-ap_int<8>(mag)) : ap_int<8>(mag);
}

inline float eval_act_lut(float x, int act_mode) {
#pragma HLS INLINE
    if (act_mode == 1) {
        return (x < 0.0f) ? 0.0f : x;
    }
    if (act_mode == 3 || act_mode == 4) {
        if (x <= -8.0f) return 0.0f;
        if (x >= 8.0f) return x;
        ap_uint<32> bits = float_to_bits(x);
        ap_uint<1> sign = bits[31];
        int exp = static_cast<int>(bits.range(30, 23)) - 127;
        ap_int<16> xq11 = 0;
        if (exp >= -11 && exp <= 2) {
            ap_uint<24> mant = (ap_uint<1>(1), bits.range(22, 0));
            ap_uint<14> mag = static_cast<ap_uint<14>>(mant >> (12 - exp));
            xq11 = sign ? ap_int<16>(-ap_int<16>(mag)) : ap_int<16>(mag);
        }
        ap_uint<15> u15 = static_cast<ap_uint<15>>(xq11 + ap_int<16>(16384));
        int idx = static_cast<int>(u15.range(14, 7));               // 0..255
        ap_uint<7> frac = u15.range(6, 0);                          // 0..127
        ap_int<16> y0 = (act_mode == 3) ? ap_int<16>(GELU_Y_Q11[idx]) : ap_int<16>(SILU_Y_Q11[idx]);
        ap_int<16> dy = (act_mode == 3) ? ap_int<16>(GELU_DY_Q11[idx]) : ap_int<16>(SILU_DY_Q11[idx]);
        ap_int<24> prod = dy * ap_int<8>(frac);
#pragma HLS BIND_OP variable=prod op=mul impl=fabric
        ap_int<16> yq = y0 + static_cast<ap_int<16>>(prod >> 7);
        ap_fixed<16, 5> out_fx;
        out_fx.range(15, 0) = yq.range(15, 0);
        return static_cast<float>(out_fx);
    }
    return x;
}

static void load_input_and_bias(
    const ap_uint<64>* x_in,
    const ap_uint<64>* bias_in,
    int s_words,
    int w_words,
    int rows_per_ch,
    int batch_size,
    int has_bias,
    float xs0[MAX_BATCH][MAX_GROUPS],
    float xs1[MAX_BATCH][MAX_GROUPS],
    float xs2[MAX_BATCH][MAX_GROUPS],
    float xs3[MAX_BATCH][MAX_GROUPS],
    ap_uint<128> xq0[MAX_BATCH][MAX_W_WORDS / 2],
    ap_uint<128> xq1[MAX_BATCH][MAX_W_WORDS / 2],
    ap_uint<128> xq2[MAX_BATCH][MAX_W_WORDS / 2],
    ap_uint<128> xq3[MAX_BATCH][MAX_W_WORDS / 2],
    float bias0[MAX_BIAS_ROWS_CH],
    float bias1[MAX_BIAS_ROWS_CH],
    float bias2[MAX_BIAS_ROWS_CH],
    float bias3[MAX_BIAS_ROWS_CH]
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
            int idx = sw << 1;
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
        ap_uint<64> even_x = 0;
    LOAD_XQ:
        for (int ww = 0; ww < w_words; ++ww) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=36 max=640 avg=96
            ap_uint<64> word = x_in[offset + s_words + ww];
            if ((ww & 1) == 0) {
                even_x = word;
            } else {
                ap_uint<128> packed;
                packed.range(63, 0) = even_x;
                packed.range(127, 64) = word;
                int pw = ww >> 1;
                xq0[b][pw] = packed;
                xq1[b][pw] = packed;
                xq2[b][pw] = packed;
                xq3[b][pw] = packed;
            }
        }
        offset += (s_words + w_words);
    }

    if (has_bias && rows_per_ch <= MAX_BIAS_ROWS_CH) {
        const int b_words_ch = rows_per_ch >> 1;
    LOAD_B0:
        for (int i = 0; i < b_words_ch; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=16 max=640 avg=192
            ap_uint<64> w = bias_in[i];
            bias0[i * 2] = bits_to_float(w.range(31, 0));
            bias0[i * 2 + 1] = bits_to_float(w.range(63, 32));
        }
    LOAD_B1:
        for (int i = 0; i < b_words_ch; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=16 max=640 avg=192
            ap_uint<64> w = bias_in[b_words_ch + i];
            bias1[i * 2] = bits_to_float(w.range(31, 0));
            bias1[i * 2 + 1] = bits_to_float(w.range(63, 32));
        }
    LOAD_B2:
        for (int i = 0; i < b_words_ch; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=16 max=640 avg=192
            ap_uint<64> w = bias_in[2 * b_words_ch + i];
            bias2[i * 2] = bits_to_float(w.range(31, 0));
            bias2[i * 2 + 1] = bits_to_float(w.range(63, 32));
        }
    LOAD_B3:
        for (int i = 0; i < b_words_ch; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=16 max=640 avg=192
            ap_uint<64> w = bias_in[3 * b_words_ch + i];
            bias3[i * 2] = bits_to_float(w.range(31, 0));
            bias3[i * 2 + 1] = bits_to_float(w.range(63, 32));
        }
    }
}

// Stage 1: Flat continuous AXI read burst across all rows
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
#pragma HLS LOOP_TRIPCOUNT min=1500 max=328000 avg=46080
        w_strm.write(w_ch[idx]);
    }
}

// Stage 2A: Dual-precision Q8_0 (8 wt/cyc) + W4A8 (16 wt/cyc) weight-reuse INT MAC engine
template <int CH>
static void mac_dot_stage(
    hls::stream<ap_uint<64>>& w_strm,
    const float xs_local[MAX_BATCH][MAX_GROUPS],
    const ap_uint<128> xq_local[MAX_BATCH][MAX_W_WORDS / 2],
    int s_words,
    int w_words,
    int total_words,
    int w4_mode,
    hls::stream<GrpPacket4>& grp_strm
) {
#pragma HLS INLINE off
    float row_ws[MAX_GROUPS];
#pragma HLS ARRAY_PARTITION variable=row_ws cyclic factor=4 dim=1
#pragma HLS BIND_STORAGE variable=row_ws type=ram_2p impl=bram

    const int row_stride = s_words + w_words;
    const int sub_mask = w4_mode ? 1 : 3;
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
#pragma HLS LOOP_TRIPCOUNT min=1500 max=328000 avg=46080
        ap_uint<64> word = w_strm.read();

        if (col < s_words) {
            if (w4_mode) {
                int s_idx = col << 2;
                row_ws[s_idx] = bf16_to_float(word.range(15, 0));
                if (s_idx + 1 < MAX_GROUPS) row_ws[s_idx + 1] = bf16_to_float(word.range(31, 16));
                if (s_idx + 2 < MAX_GROUPS) row_ws[s_idx + 2] = bf16_to_float(word.range(47, 32));
                if (s_idx + 3 < MAX_GROUPS) row_ws[s_idx + 3] = bf16_to_float(word.range(63, 48));
            } else {
                int s_idx = col << 1;
                row_ws[s_idx] = bits_to_float(word.range(31, 0));
                if (s_idx + 1 < MAX_GROUPS) row_ws[s_idx + 1] = bits_to_float(word.range(63, 32));
            }
        } else {
            int ww = col - s_words;
            int sub = ww & sub_mask;
            int g = w4_mode ? (ww >> 1) : (ww >> 2);
            int pw = w4_mode ? ww : (ww >> 1);
            int hi_sel = (!w4_mode) && ((ww & 1) != 0);
            bool emit = (sub == sub_mask);
            float ws_cur = emit ? row_ws[g] : 0.0f;
            ap_uint<1> last_flag = (col == row_stride - 1) ? ap_uint<1>(1) : ap_uint<1>(0);

            GrpPacket4 pkt;
            pkt.ws = ws_cur;
            pkt.is_last = last_flag;

        BATCH_MAC:
            for (int b = 0; b < MAX_BATCH; ++b) {
#pragma HLS UNROLL
                ap_uint<128> x128 = xq_local[b][pw];
                ap_uint<64> x_lo64 = hi_sel ? ap_uint<64>(x128.range(127, 64))
                                            : ap_uint<64>(x128.range(63, 0));
                ap_uint<64> x_hi64 = ap_uint<64>(x128.range(127, 64));

                ap_int<8> a_lo[8];
                ap_int<4> a_hi[8];
                for (int k = 0; k < 8; ++k) {
#pragma HLS UNROLL
                    if (w4_mode) {
                        ap_int<4> nib_lo = ap_int<4>(word.range(4 * k + 3, 4 * k));
                        a_lo[k] = static_cast<ap_int<8>>(nib_lo);
                        a_hi[k] = ap_int<4>(word.range(32 + 4 * k + 3, 32 + 4 * k));
                    } else {
                        a_lo[k] = ap_int<8>(word.range(8 * k + 7, 8 * k));
                        a_hi[k] = 0;
                    }
                }

                ap_int<16> p0, p1, p2, p3, p4, p5, p6, p7;
                p0 = mul8_dsp(a_lo[0], ap_int<8>(x_lo64.range( 7,  0)));
                p1 = mul8_dsp(a_lo[1], ap_int<8>(x_lo64.range(15,  8)));
                p2 = mul8_dsp(a_lo[2], ap_int<8>(x_lo64.range(23, 16)));
                p3 = mul8_dsp(a_lo[3], ap_int<8>(x_lo64.range(31, 24)));
                p4 = mul8_dsp(a_lo[4], ap_int<8>(x_lo64.range(39, 32)));
                p5 = mul8_dsp(a_lo[5], ap_int<8>(x_lo64.range(47, 40)));
                p6 = mul8_dsp(a_lo[6], ap_int<8>(x_lo64.range(55, 48)));
                p7 = mul8_dsp(a_lo[7], ap_int<8>(x_lo64.range(63, 56)));

                ap_int<19> sum_lo = (ap_int<17>(p0) + ap_int<17>(p1))
                                  + (ap_int<17>(p2) + ap_int<17>(p3))
                                  + (ap_int<17>(p4) + ap_int<17>(p5))
                                  + (ap_int<17>(p6) + ap_int<17>(p7));

                ap_int<16> q0 = mul4x8_fab(a_hi[0], ap_int<8>(x_hi64.range( 7,  0)));
                ap_int<16> q1 = mul4x8_fab(a_hi[1], ap_int<8>(x_hi64.range(15,  8)));
                ap_int<16> q2 = mul4x8_fab(a_hi[2], ap_int<8>(x_hi64.range(23, 16)));
                ap_int<16> q3 = mul4x8_fab(a_hi[3], ap_int<8>(x_hi64.range(31, 24)));
                ap_int<16> q4 = mul4x8_fab(a_hi[4], ap_int<8>(x_hi64.range(39, 32)));
                ap_int<16> q5 = mul4x8_fab(a_hi[5], ap_int<8>(x_hi64.range(47, 40)));
                ap_int<16> q6 = mul4x8_fab(a_hi[6], ap_int<8>(x_hi64.range(55, 48)));
                ap_int<16> q7 = mul4x8_fab(a_hi[7], ap_int<8>(x_hi64.range(63, 56)));

                ap_int<19> sum_hi = (ap_int<17>(q0) + ap_int<17>(q1))
                                  + (ap_int<17>(q2) + ap_int<17>(q3))
                                  + (ap_int<17>(q4) + ap_int<17>(q5))
                                  + (ap_int<17>(q6) + ap_int<17>(q7));

                ap_int<20> sum16 = w4_mode ? ap_int<20>(sum_lo + sum_hi) : ap_int<20>(sum_lo);
                ap_int<22> next_dot = (sub == 0) ? ap_int<22>(sum16) : ap_int<22>(grp_dot[b] + sum16);
                grp_dot[b] = next_dot;
                pkt.dot[b] = next_dot;
                pkt.xs[b]  = emit ? xs_local[b][g] : 0.0f;
            }

            if (emit) {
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

// Stage 2B: 2-lane parallel FP32 scaling + fixed-point accumulation (2 cyc/group @ B=4 -> matches W4A8!)
template <int CH>
static void fp32_reduce_stage(
    hls::stream<GrpPacket4>& grp_strm,
    int total_groups,
    int batch_size,
    hls::stream<PairPacket>& pair_strm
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
    const int pairs_per_grp = (batch_size + 1) >> 1;
    const int total_red = total_groups * pairs_per_grp;
    int step = 0;

REDUCE_FLAT:
    for (int idx = 0; idx < total_red; ++idx) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=648 max=144000 avg=36864
        if (step == 0) {
            pkt = grp_strm.read();
        }
        int b0 = step << 1;
        int b1 = b0 + 1;

        float xs0_c = (b0 < batch_size) ? pkt.xs[b0] : 0.0f;
        float xs1_c = (b1 < batch_size) ? pkt.xs[b1] : 0.0f;
        float t0 = static_cast<float>(pkt.dot[b0]) * (pkt.ws * xs0_c);
        float t1 = static_cast<float>(pkt.dot[b1]) * (pkt.ws * xs1_c);
        acc_fixed_t fx0 = float_to_acc36(t0);
        acc_fixed_t fx1 = float_to_acc36(t1);
        acc_fixed_t n0 = clr[b0] ? fx0 : static_cast<acc_fixed_t>(acc[b0] + fx0);
        acc_fixed_t n1 = clr[b1] ? fx1 : static_cast<acc_fixed_t>(acc[b1] + fx1);
        acc[b0] = n0;
        acc[b1] = n1;
        clr[b0] = false;
        clr[b1] = false;

        if (pkt.is_last) {
            PairPacket pp;
            pp.v0 = n0;
            pp.v1 = n1;
            pair_strm.write(pp);
            clr[b0] = true;
            clr[b1] = true;
        }

        if (step == pairs_per_grp - 1) {
            step = 0;
        } else {
            step = step + 1;
        }
    }
}

// Stage 3A: Single shared on-chip bias add + ReLU / 256-entry PWL LUT GELU & SiLU per channel
template <int CH>
static void act_and_bias_stage(
    hls::stream<PairPacket>& pair_strm,
    const float bias_ch[MAX_BIAS_ROWS_CH],
    int rows_per_ch,
    int batch_size,
    int act_mode,
    int has_bias,
    hls::stream<float>& act_strm
) {
#pragma HLS INLINE off
    const int total_out = rows_per_ch * batch_size;
    const bool use_bias = (has_bias != 0) && (rows_per_ch <= MAX_BIAS_ROWS_CH);
    PairPacket pp = {acc_fixed_t(0), acc_fixed_t(0)};
    int r = 0;
    int b = 0;

ACT_FLAT:
    for (int idx = 0; idx < total_out; ++idx) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=72 max=32000 avg=3072
        if ((b & 1) == 0) {
            pp = pair_strm.read();
        }
        acc_fixed_t aval = ((b & 1) == 0) ? pp.v0 : pp.v1;
        float val = static_cast<float>(aval);
        if (use_bias) {
            val = val + bias_ch[r];
        }
        val = eval_act_lut(val, act_mode);
        act_strm.write(val);

        if (b == batch_size - 1) {
            b = 0;
            r = r + 1;
        } else {
            b = b + 1;
        }
    }
}

// Stage 3B: Dual-mode output writer (FP32 + on-chip Argmax, OR streaming group-32 Q8_0 packing)
template <int CH>
static void output_writer_stage(
    hls::stream<float>& act_strm,
    int rows_per_ch,
    int batch_size,
    int act_mode,
    int out_q8,
    ap_uint<64>* y_ch,
    int& br0, float& bv0,
    int& br1, float& bv1,
    int& br2, float& bv2,
    int& br3, float& bv3
) {
#pragma HLS INLINE off
    int best_r[MAX_BATCH] = {0, 0, 0, 0};
    float best_v[MAX_BATCH] = {-1e30f, -1e30f, -1e30f, -1e30f};
#pragma HLS ARRAY_PARTITION variable=best_r complete
#pragma HLS ARRAY_PARTITION variable=best_v complete

    if (out_q8 == 0) {
        float y_even = 0.0f;
        const int total_out = rows_per_ch * batch_size;
        int r = 0;
        int b = 0;
    WRITE_FP32:
        for (int idx = 0; idx < total_out; ++idx) {
#pragma HLS PIPELINE II=2
#pragma HLS LOOP_TRIPCOUNT min=72 max=32000 avg=3072
            float val = act_strm.read();
            if (r == 0 || val > best_v[b]) {
                best_v[b] = val;
                best_r[b] = r;
            }
            if ((idx & 1) == 0) {
                y_even = val;
            } else if (act_mode != 2) {
                ap_uint<64> packed;
                packed.range(31, 0) = float_to_bits(y_even);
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
    } else {
        // Streaming group-32 Q8_0 output: 5 x 64-bit words per (group, batch):
        //   word 0 = fp32 scale in [31:0], words 1..4 = 32 signed int8 values
        float grp_buf[MAX_BATCH][32];
#pragma HLS ARRAY_PARTITION variable=grp_buf dim=1 complete
#pragma HLS BIND_STORAGE variable=grp_buf type=ram_2p impl=bram
        const int num_grps = rows_per_ch >> 5;
        int out_word = 0;

    Q8_GRP_LOOP:
        for (int grp = 0; grp < num_grps; ++grp) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=40 avg=24
            ap_uint<31> grp_max_bits[MAX_BATCH] = {0, 0, 0, 0};
#pragma HLS ARRAY_PARTITION variable=grp_max_bits complete
            int sub_r = 0;
            int b = 0;
        READ_Q8_GRP:
            for (int i = 0; i < 32 * batch_size; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=32 max=128 avg=128
                float val = act_strm.read();
                grp_buf[b][sub_r] = val;
                ap_uint<31> mag = float_to_bits(val).range(30, 0);
                if (mag > grp_max_bits[b]) grp_max_bits[b] = mag;
                if (b == batch_size - 1) {
                    b = 0;
                    sub_r = sub_r + 1;
                } else {
                    b = b + 1;
                }
            }

            float scale[MAX_BATCH];
            float inv_s[MAX_BATCH];
#pragma HLS ARRAY_PARTITION variable=scale complete
#pragma HLS ARRAY_PARTITION variable=inv_s complete
        CALC_Q8_SCALE:
            for (int bb = 0; bb < batch_size; ++bb) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=4
                ap_uint<31> gmb = grp_max_bits[bb];
                if (gmb == 0) {
                    scale[bb] = 0.0f;
                    inv_s[bb] = 0.0f;
                } else {
                    ap_uint<32> mb = ap_uint<32>(gmb);
                    int e = static_cast<int>(mb.range(30, 23)) - 127;
                    int idx = static_cast<int>(mb.range(22, 15));
                    ap_uint<32> sb = SCALE_127_BITS[idx];
                    int se = static_cast<int>(sb.range(30, 23)) + e;
                    if (se < 1) se = 1;
                    if (se > 254) se = 254;
                    sb.range(30, 23) = static_cast<ap_uint<8>>(se);
                    scale[bb] = bits_to_float(sb);
                    ap_uint<32> rb = RECIP_127_BITS[idx];
                    int re = static_cast<int>(rb.range(30, 23)) - e;
                    if (re < 1) re = 1;
                    if (re > 254) re = 254;
                    rb.range(30, 23) = static_cast<ap_uint<8>>(re);
                    inv_s[bb] = bits_to_float(rb);
                }
            }

        WRITE_Q8_BATCH:
            for (int bb = 0; bb < batch_size; ++bb) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=4 avg=4
                ap_uint<64> sw = 0;
                sw.range(31, 0) = float_to_bits(scale[bb]);
                y_ch[out_word++] = sw;
                float inv = inv_s[bb];
                ap_uint<64> qw = 0;
            WRITE_Q8_ELEMS:
                for (int e = 0; e < 32; ++e) {
#pragma HLS PIPELINE II=1
                    ap_int<8> qv = quant_round_clamp(grp_buf[bb][e] * inv);
                    int lane = e & 7;
                    qw.range(8 * lane + 7, 8 * lane) = static_cast<ap_uint<8>>(qv);
                    if (lane == 7) {
                        y_ch[out_word++] = qw;
                    }
                }
            }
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
    const ap_uint<128> xq_local[MAX_BATCH][MAX_W_WORDS / 2],
    const float bias_ch[MAX_BIAS_ROWS_CH],
    int s_words,
    int w_words,
    int rows_per_ch,
    int batch_size,
    int act_mode,
    int w4_mode,
    int has_bias,
    int out_q8,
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
    hls::stream<PairPacket> pair_strm("pair_strm");
#pragma HLS STREAM variable=pair_strm depth=16
    hls::stream<float> act_strm("act_strm");
#pragma HLS STREAM variable=act_strm depth=16

    const int total_words  = rows_per_ch * (s_words + w_words);
    const int total_groups = rows_per_ch * (w4_mode ? (w_words >> 1) : (w_words >> 2));

    read_weight_stream<CH>(w_ch, total_words, w_strm);
    mac_dot_stage<CH>(w_strm, xs_local, xq_local, s_words, w_words, total_words, w4_mode, grp_strm);
    fp32_reduce_stage<CH>(grp_strm, total_groups, batch_size, pair_strm);
    act_and_bias_stage<CH>(pair_strm, bias_ch, rows_per_ch, batch_size, act_mode, has_bias, act_strm);
    output_writer_stage<CH>(
        act_strm, rows_per_ch, batch_size, act_mode, out_q8, y_ch,
        br0, bv0, br1, bv1, br2, bv2, br3, bv3
    );
}

static void compute_all_channels(
    const ap_uint<64>* w0, const ap_uint<64>* w1, const ap_uint<64>* w2, const ap_uint<64>* w3,
    ap_uint<64>* y0, ap_uint<64>* y1, ap_uint<64>* y2, ap_uint<64>* y3,
    const float xs0[MAX_BATCH][MAX_GROUPS], const float xs1[MAX_BATCH][MAX_GROUPS],
    const float xs2[MAX_BATCH][MAX_GROUPS], const float xs3[MAX_BATCH][MAX_GROUPS],
    const ap_uint<128> xq0[MAX_BATCH][MAX_W_WORDS / 2], const ap_uint<128> xq1[MAX_BATCH][MAX_W_WORDS / 2],
    const ap_uint<128> xq2[MAX_BATCH][MAX_W_WORDS / 2], const ap_uint<128> xq3[MAX_BATCH][MAX_W_WORDS / 2],
    const float bias0[MAX_BIAS_ROWS_CH], const float bias1[MAX_BIAS_ROWS_CH],
    const float bias2[MAX_BIAS_ROWS_CH], const float bias3[MAX_BIAS_ROWS_CH],
    int s_words, int w_words, int rows_per_ch, int batch_size,
    int act_mode, int w4_mode, int has_bias, int out_q8,
    int& br00, float& bv00, int& br01, float& bv01, int& br02, float& bv02, int& br03, float& bv03,
    int& br10, float& bv10, int& br11, float& bv11, int& br12, float& bv12, int& br13, float& bv13,
    int& br20, float& bv20, int& br21, float& bv21, int& br22, float& bv22, int& br23, float& bv23,
    int& br30, float& bv30, int& br31, float& bv31, int& br32, float& bv32, int& br33, float& bv33
) {
#pragma HLS DATAFLOW
    run_channel_dataflow<0>(w0, y0, xs0, xq0, bias0, s_words, w_words, rows_per_ch, batch_size, act_mode, w4_mode, has_bias, out_q8,
                            br00, bv00, br01, bv01, br02, bv02, br03, bv03);
    run_channel_dataflow<1>(w1, y1, xs1, xq1, bias1, s_words, w_words, rows_per_ch, batch_size, act_mode, w4_mode, has_bias, out_q8,
                            br10, bv10, br11, bv11, br12, bv12, br13, bv13);
    run_channel_dataflow<2>(w2, y2, xs2, xq2, bias2, s_words, w_words, rows_per_ch, batch_size, act_mode, w4_mode, has_bias, out_q8,
                            br20, bv20, br21, bv21, br22, bv22, br23, bv23);
    run_channel_dataflow<3>(w3, y3, xs3, xq3, bias3, s_words, w_words, rows_per_ch, batch_size, act_mode, w4_mode, has_bias, out_q8,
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
    const ap_uint<64>* bias_in,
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
    int flags,
    int* best_idx0,
    int* best_idx1,
    int* best_idx2,
    int* best_idx3
) {
#pragma HLS INTERFACE m_axi port=x_in    bundle=gmem0 offset=slave depth=2880  max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=bias_in bundle=gmem0 offset=slave depth=2560  max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=w0      bundle=gmem0 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y0      bundle=gmem0 offset=slave depth=16384 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE m_axi port=w1      bundle=gmem1 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y1      bundle=gmem1 offset=slave depth=16384 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE m_axi port=w2      bundle=gmem2 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y2      bundle=gmem2 offset=slave depth=16384 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE m_axi port=w3      bundle=gmem3 offset=slave depth=32768 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4
#pragma HLS INTERFACE m_axi port=y3      bundle=gmem3 offset=slave depth=16384 max_read_burst_length=256 num_read_outstanding=8 max_write_burst_length=64 num_write_outstanding=4

#pragma HLS INTERFACE s_axilite port=x_in        bundle=control
#pragma HLS INTERFACE s_axilite port=bias_in     bundle=control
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
#pragma HLS INTERFACE s_axilite port=flags       bundle=control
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
#pragma HLS BIND_STORAGE variable=xs0 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xs1 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xs2 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xs3 type=ram_2p impl=bram

    ap_uint<128> xq0[MAX_BATCH][MAX_W_WORDS / 2], xq1[MAX_BATCH][MAX_W_WORDS / 2];
    ap_uint<128> xq2[MAX_BATCH][MAX_W_WORDS / 2], xq3[MAX_BATCH][MAX_W_WORDS / 2];
#pragma HLS ARRAY_PARTITION variable=xq0 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=xq1 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=xq2 dim=1 complete
#pragma HLS ARRAY_PARTITION variable=xq3 dim=1 complete
#pragma HLS BIND_STORAGE variable=xq0 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xq1 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xq2 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=xq3 type=ram_2p impl=bram

    float bias0[MAX_BIAS_ROWS_CH], bias1[MAX_BIAS_ROWS_CH];
    float bias2[MAX_BIAS_ROWS_CH], bias3[MAX_BIAS_ROWS_CH];
#pragma HLS ARRAY_PARTITION variable=bias0 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=bias1 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=bias2 cyclic factor=2 dim=1
#pragma HLS ARRAY_PARTITION variable=bias3 cyclic factor=2 dim=1
#pragma HLS BIND_STORAGE variable=bias0 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=bias1 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=bias2 type=ram_2p impl=bram
#pragma HLS BIND_STORAGE variable=bias3 type=ram_2p impl=bram

    if (batch_size < 1) batch_size = 1;
    if (batch_size > MAX_BATCH) batch_size = MAX_BATCH;

    const int w4_mode  = (flags & 1);
    const int has_bias = ((flags >> 1) & 1);
    const int out_q8   = ((flags >> 2) & 1) && (act_mode != 2) && ((rows_per_ch & 31) == 0);

    const int n_groups   = n >> 5;
    const int x_s_words  = (n_groups + 1) >> 1;
    const int x_w_words  = n >> 3;
    const int wt_s_words = w4_mode ? ((n_groups + 3) >> 2) : x_s_words;
    const int wt_w_words = w4_mode ? (n >> 4) : x_w_words;

    int br00=0, br01=0, br02=0, br03=0, br10=0, br11=0, br12=0, br13=0;
    int br20=0, br21=0, br22=0, br23=0, br30=0, br31=0, br32=0, br33=0;
    float bv00=-1e30f, bv01=-1e30f, bv02=-1e30f, bv03=-1e30f;
    float bv10=-1e30f, bv11=-1e30f, bv12=-1e30f, bv13=-1e30f;
    float bv20=-1e30f, bv21=-1e30f, bv22=-1e30f, bv23=-1e30f;
    float bv30=-1e30f, bv31=-1e30f, bv32=-1e30f, bv33=-1e30f;

    load_input_and_bias(
        x_in, bias_in, x_s_words, x_w_words, rows_per_ch, batch_size, has_bias,
        xs0, xs1, xs2, xs3, xq0, xq1, xq2, xq3, bias0, bias1, bias2, bias3
    );
    compute_all_channels(
        w0, w1, w2, w3, y0, y1, y2, y3,
        xs0, xs1, xs2, xs3, xq0, xq1, xq2, xq3, bias0, bias1, bias2, bias3,
        wt_s_words, wt_w_words, rows_per_ch, batch_size, act_mode, w4_mode, has_bias, out_q8,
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
