# Figure: tb_nn_autotrain XOR - the FPGA trains itself after one go pulse (22 epochs, 4599 clocks).
vsim -onfinish stop -voptargs=+acc -gDATASET=XOR work.tb_nn_autotrain
configure wave -signalnamewidth 1
configure wave -namecolwidth 190
configure wave -valuecolwidth 60
configure wave -timelineunits ns
set D /tb_nn_autotrain/u_dut
add wave -label rst        /tb_nn_autotrain/rst
add wave -label go         /tb_nn_autotrain/go
add wave -label training   /tb_nn_autotrain/training
add wave -label finished   /tb_nn_autotrain/finished
add wave -label converged  /tb_nn_autotrain/converged
add wave -label epoch      -radix unsigned /tb_nn_autotrain/epoch
add wave -label n_correct  -radix unsigned -format analog-step -height 50 -min 0 -max 4 /tb_nn_autotrain/n_correct
add wave -label max_err    -radix unsigned -format analog-step -height 50 -min 0 -max 10 /tb_nn_autotrain/max_err
add wave -divider "query port (after training)"
add wave -label q_start    /tb_nn_autotrain/q_start
add wave -label q_x        -radix decimal /tb_nn_autotrain/q_x
add wave -label q_y        -radix decimal /tb_nn_autotrain/q_y
add wave -label q_done     /tb_nn_autotrain/q_done
run -all
source capture_common.tcl
finish_capture 1520 470 full
