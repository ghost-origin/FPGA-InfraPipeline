`timescale 1ns / 1ps

// PYNQ-Z2 real-time hardware activity monitor for Q8_0 GEMV accelerator.
// Drives board green LEDs (LD0..LD3):
//   led[0]: 1 Hz heartbeat proving 100 MHz FCLK0 and PL bitstream are running
//   led[1]: Stretched 150 ms pulse whenever FPGA GEMV completes (solid on during decoding)
//   led[2]: Toggles on every completed GEMV kernel call (kernel_irq rising edge)
//   led[3]: Toggles every 16 completed GEMV calls (~2.7x per token on TinyStories-15M)
module gemv_activity_led #(
    parameter integer CLK_FREQ_HZ = 100_000_000
)(
    input  wire       aclk,
    input  wire       aresetn,
    input  wire       kernel_irq,
    output wire [3:0] led
);
    localparam integer HALF_SEC = CLK_FREQ_HZ / 2;
    localparam integer STRETCH_CYCLES = (CLK_FREQ_HZ / 100) * 15; // 150 ms

    reg [26:0] hb_cnt;
    reg        hb_led;
    reg [24:0] act_stretch;
    reg        irq_prev;
    reg [4:0]  call_cnt;

    always @(posedge aclk) begin
        if (!aresetn) begin
            hb_cnt      <= 27'd0;
            hb_led      <= 1'b0;
            act_stretch <= 25'd0;
            irq_prev    <= 1'b0;
            call_cnt    <= 5'd0;
        end else begin
            if (hb_cnt >= HALF_SEC - 1) begin
                hb_cnt <= 27'd0;
                hb_led <= ~hb_led;
            end else begin
                hb_cnt <= hb_cnt + 27'd1;
            end

            irq_prev <= kernel_irq;
            if (kernel_irq && !irq_prev) begin
                act_stretch <= STRETCH_CYCLES;
                call_cnt    <= call_cnt + 5'd1;
            end else if (act_stretch != 25'd0) begin
                act_stretch <= act_stretch - 25'd1;
            end
        end
    end

    assign led[0] = hb_led;
    assign led[1] = (act_stretch != 25'd0);
    assign led[2] = call_cnt[0];
    assign led[3] = call_cnt[4];
endmodule
