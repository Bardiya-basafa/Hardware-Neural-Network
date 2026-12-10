# Figure: tb_neuron - one ReLU neuron, N = 5 inputs: start, 5 MAC steps, done after N+2 clocks.
vsim -onfinish stop -voptargs=+acc work.tb_neuron
configure wave -signalnamewidth 1
configure wave -namecolwidth 190
configure wave -valuecolwidth 60
configure wave -timelineunits ns
add wave -label clk      /tb_neuron/clk
add wave -label start    /tb_neuron/start
add wave -label x_valid  /tb_neuron/x_valid
add wave -label x_last   /tb_neuron/x_last
add wave -label x_in     -radix decimal /tb_neuron/x_in
add wave -label w_in     -radix decimal /tb_neuron/w_in
add wave -label bias     -radix decimal /tb_neuron/bias
add wave -divider "inside u_relu"
add wave -label state    /tb_neuron/u_relu/state
add wave -label mac_en   /tb_neuron/u_relu/mac_en
add wave -label acc      -radix decimal /tb_neuron/u_relu/acc
add wave -label act_in   -radix decimal /tb_neuron/u_relu/act_in
add wave -divider "outputs"
add wave -label y_relu   -radix decimal /tb_neuron/y_relu
add wave -label done_relu /tb_neuron/done_relu
add wave -label y_sig    -radix decimal /tb_neuron/y_sig
add wave -label done_sig  /tb_neuron/done_sig
run 400 ns
source capture_common.tcl
finish_capture 1520 520 {20ns 210ns}
