# Figure: tb_layer - 4 ReLU neurons in parallel on 3 inputs: done after N_INPUTS+2 clocks.
vsim -onfinish stop -voptargs=+acc work.tb_layer
configure wave -signalnamewidth 1
configure wave -namecolwidth 190
configure wave -valuecolwidth 60
configure wave -timelineunits ns
add wave -label clk      /tb_layer/clk
add wave -label start    /tb_layer/start
add wave -label x_in     -radix decimal /tb_layer/x_in
add wave -divider "layer FSM (u_relu)"
add wave -label state    /tb_layer/u_relu/state
add wave -label idx      -radix unsigned /tb_layer/u_relu/idx
add wave -label x_sel    -radix decimal /tb_layer/u_relu/x_sel
add wave -label w_sel    -radix decimal /tb_layer/u_relu/w_sel
add wave -label n_done   /tb_layer/u_relu/n_done
add wave -divider "outputs"
add wave -label y_relu   -radix decimal /tb_layer/y_relu
add wave -label done_relu /tb_layer/done_relu
run 600 ns
source capture_common.tcl
finish_capture 1520 440 {30ns 250ns}
