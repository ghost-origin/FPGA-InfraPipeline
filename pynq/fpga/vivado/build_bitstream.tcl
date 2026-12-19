# Vivado 2026.1 batch script: build 4-port 64-bit AXI-HP Q8_0 GEMV overlay for PYNQ-Z2 (xc7z020clg400-1)
set work_dir [pwd]
set ip_repo  [file join $work_dir ip_repo]
set rtl_file [file join $work_dir gemv_activity_led.v]
set xdc_file [file join $work_dir pynq_z2.xdc]

create_project -force pynq_q8_gemv [file join $work_dir vivado_proj] -part xc7z020clg400-1

set_property ip_repo_paths [list $ip_repo] [current_project]
update_ip_catalog

add_files -norecurse $rtl_file
add_files -fileset constrs_1 -norecurse $xdc_file
update_compile_order -fileset sources_1

create_bd_design "design_1"

# 1. Zynq-7000 PS configured for PYNQ-Z2: 100 MHz FCLK0, M_AXI_GP0 + four 64-bit S_AXI_HP0..HP3
create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 ps7
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP1 {1} \
    CONFIG.PCW_USE_S_AXI_HP2 {1} \
    CONFIG.PCW_USE_S_AXI_HP3 {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_S_AXI_HP1_DATA_WIDTH {64} \
    CONFIG.PCW_S_AXI_HP2_DATA_WIDTH {64} \
    CONFIG.PCW_S_AXI_HP3_DATA_WIDTH {64} \
    CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41K256M16 RE-125} \
    CONFIG.PCW_UIPARAM_DDR_BUS_WIDTH {16 Bit} \
    CONFIG.PCW_UIPARAM_DDR_FREQ_MHZ {525} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
    CONFIG.PCW_EN_RST0_PORT {1} \
] [get_bd_cells ps7]

apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" Master "Disable" Slave "Disable"} [get_bd_cells ps7]

# 2. Reset controller
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_100M
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins rst_ps7_100M/slowest_sync_clk]
connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins rst_ps7_100M/ext_reset_in]

# 3. HLS Q8_0 GEMV Accelerator IP (4x 64-bit m_axi + s_axi_control)
set gemv_vlnv [lindex [get_ipdefs -filter {NAME == q8_gemv_accel}] 0]
puts "Using HLS IP VLNV: $gemv_vlnv"
create_bd_cell -type ip -vlnv $gemv_vlnv gemv0
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins gemv0/ap_clk]
connect_bd_net [get_bd_pins rst_ps7_100M/peripheral_aresetn] [get_bd_pins gemv0/ap_rst_n]

# 4. AXI-Lite control interconnect (PS GP0 -> gemv0 s_axi_control at 0x43C00000)
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_ctrl
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells smc_ctrl]
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins smc_ctrl/aclk] [get_bd_pins ps7/M_AXI_GP0_ACLK]
connect_bd_net [get_bd_pins rst_ps7_100M/interconnect_aresetn] [get_bd_pins smc_ctrl/aresetn]
connect_bd_intf_net [get_bd_intf_pins ps7/M_AXI_GP0] [get_bd_intf_pins smc_ctrl/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_ctrl/M00_AXI] [get_bd_intf_pins gemv0/s_axi_control]

# 5. Four dedicated 64-bit SmartConnect bridges (gemv0 gmem0..3 -> PS S_AXI_HP0..3)
for {set ch 0} {$ch < 4} {incr ch} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smc_hp${ch}
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells smc_hp${ch}]
    connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins smc_hp${ch}/aclk] [get_bd_pins ps7/S_AXI_HP${ch}_ACLK]
    connect_bd_net [get_bd_pins rst_ps7_100M/interconnect_aresetn] [get_bd_pins smc_hp${ch}/aresetn]
    connect_bd_intf_net [get_bd_intf_pins gemv0/m_axi_gmem${ch}] [get_bd_intf_pins smc_hp${ch}/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins smc_hp${ch}/M00_AXI] [get_bd_intf_pins ps7/S_AXI_HP${ch}]
}

# 6. Verilog LED activity monitor module connected to external led[3:0]
create_bd_cell -type module -reference gemv_activity_led led_mon0
create_bd_port -dir O -from 3 -to 0 led
connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins led_mon0/aclk]
connect_bd_net [get_bd_pins rst_ps7_100M/peripheral_aresetn] [get_bd_pins led_mon0/aresetn]
connect_bd_net [get_bd_pins gemv0/interrupt] [get_bd_pins led_mon0/kernel_irq]
connect_bd_net [get_bd_pins led_mon0/led] [get_bd_ports led]

# 7. Assign deterministic address map (Control at 0x43C00000, DDR HP0..3 full 512MB)
assign_bd_address
set ctrl_seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data] -filter {NAME =~ *gemv0*}]
puts "Control addr seg: $ctrl_seg"
set_property offset 0x43C00000 $ctrl_seg
set_property range  64K        $ctrl_seg

foreach seg [get_bd_addr_segs] {
    puts "ADDR_SEG: $seg offset=[get_property OFFSET $seg] range=[get_property RANGE $seg]"
}

validate_bd_design
save_bd_design

# 8. Generate HDL wrapper and run Synthesis + Implementation + Bitstream
set bd_file [get_files design_1.bd]
set wrapper_file [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper_file
set_property top design_1_wrapper [current_fileset]
update_compile_order -fileset sources_1

set_property strategy Flow_AreaOptimized_high [get_runs synth_1]
set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE ExploreArea [get_runs impl_1]
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} { error "Synthesis failed!" }

launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { error "Implementation/Bitstream failed!" }

open_run impl_1
report_timing_summary -file [file join $work_dir timing_summary.rpt]
report_utilization    -file [file join $work_dir utilization.rpt]
puts "=== VIVADO BUILD COMPLETE ==="
exit
