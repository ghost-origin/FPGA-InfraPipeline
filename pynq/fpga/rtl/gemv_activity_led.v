`timescale 1ns / 1ps

// PYNQ-Z2 real-time hardware activity monitor for Q8_0 GEMV accelerator.
// Drives board green LEDs (LD0..LD3):
//   led[0]: 1 Hz heartbeat proving 100 MHz FCLK0 and PL bitstream are running
//   led[1]: AXI-HP DDR3 weight read burst activity (100 ms stretched pulse)
//   led[2]: AXI-HP result writeback activity (100 ms stretched pulse)
//   led[3]: Toggles on every completed kernel interrupt/writeback burst
module gemv_activity_led #(
    parameter integer CLK_FREQ_HZ = 100_000_000
)(
    input  wire       aclk,
    input  wire       aresetn,
    input  wire       axi_rvalid,
    input  wire       axi_wvalid,
    input  wire       kernel_irq,
    output wire [3:0] led
);
    localparam integer HALF_SEC = CLK_FREQ_HZ / 2;
    localparam integer STRETCH_CYCLES = CLK_FREQ_HZ / 10;

    reg [26:0] hb_cnt;
    reg        hb_led;
    reg [23:0] rd_stretch;
    reg [23:0] wr_stretch;
    reg        irq_prev;
    reg        done_toggle;

    always @(posedge aclk) begin
        if (!aresetn) begin
            hb_cnt      <= 27'd0;
            hb_led      <= 1'b0;
            rd_stretch  <= 24'd0;
            wr_stretch  <= 24'd0;
            irq_prev    <= 1'b0;
            done_toggle <= 1'b0;
        end else begin
            if (hb_cnt >= HALF_SEC - 1) begin
                hb_cnt <= 27'd0;
                hb_led <= ~hb_led;
            end else begin
                hb_cnt <= hb_cnt + 27'd1;
            end

            if (axi_rvalid) begin
                rd_stretch <= STRETCH_CYCLES;
            end else if (rd_stretch != 24'd0) begin
                rd_stretch <= rd_stretch - 24'd1;
            end

            if (axi_wvalid) begin
                wr_stretch <= STRETCH_CYCLES;
            end else if (wr_stretch != 24'd0) begin
                wr_stretch <= wr_stretch - 24'd1;
            end

            irq_prev <= kernel_irq;
            if (kernel_irq && !irq_prev) begin
                done_toggle <= ~done_toggle;
            end
        end
    end

    assign led[0] = hb_led;
    assign led[1] = (rd_stretch != 24'd0);
    assign led[2] = (wr_stretch != 24'd0);
    assign led[3] = done_toggle;
endmodule
