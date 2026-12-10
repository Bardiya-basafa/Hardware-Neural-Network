# Figure: tb_nn_top - fixed-weight XOR network (2-2-1), the four input patterns.
vsim -onfinish stop -voptargs=+acc work.tb_nn_top
configure wave -signalnamewidth 1
configure wave -namecolwidth 190
configure wave -valuecolwidth 60
configure wave -timelineunits ns
add wave -label clk      /tb_nn_top/clk
add wave -label rst      /tb_nn_top/rst
add wave -label start    /tb_nn_top/start
add wave -label x_in     -radix decimal /tb_nn_top/x_in
add wave -divider "layer 1 (hidden, ReLU)"
add wave -label l1_out   -radix decimal /tb_nn_top/u_dut/l1_out
add wave -label l1_done  /tb_nn_top/u_dut/l1_done
add wave -divider "layer 2 (output)"
add wave -label y_out    -radix decimal /tb_nn_top/y_out
add wave -label done     /tb_nn_top/done
run -all
source capture_common.tcl
finish_capture 1520 380 {0ns 450ns}
