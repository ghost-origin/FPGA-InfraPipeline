open_project -reset proj_q8_gemv
set_top q8_gemv_accel
add_files q8_gemv_accel.cpp
add_files q8_gemv_accel.hpp
add_files act_luts.hpp
add_files -tb tb_q8_gemv.cpp

open_solution -reset sol1
set_part {xc7z020clg400-1}
create_clock -period 10.0 -name default

# Run C simulation, C synthesis, and export Vivado IP repository
csim_design -clean
csynth_design
export_design -rtl verilog -format ip_catalog -output q8_gemv_ip.zip
exit
