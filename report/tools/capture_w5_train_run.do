# Figure: tb_nn_trainer XOR - the whole training run (22 epochs): score and output-layer weights.
vsim -onfinish stop -voptargs=+acc -gDATASET=XOR work.tb_nn_trainer
configure wave -signalnamewidth 1
configure wave -namecolwidth 190
configure wave -valuecolwidth 60
configure wave -timelineunits ns
set D /tb_nn_trainer/u_dut
add wave -label epoch       -radix unsigned /tb_nn_trainer/epoch
add wave -label n_correct   -radix unsigned /tb_nn_trainer/n_correct
add wave -label max_err     -radix unsigned /tb_nn_trainer/max_err
add wave -label sum_abs_err -radix unsigned -format analog-step -height 90 -min 0 -max 34 /tb_nn_trainer/sum_abs_err
add wave -divider "output-layer master weights (Q4.12)"
foreach i {8 9 10 11} {
  add wave -label "wm($i)" -radix decimal -format analog-step -height 45 -min -6000 -max 6000 $D/wm($i)
}
add wave -label "bm(4)" -radix decimal -format analog-step -height 45 -min -6000 -max 6000 $D/bm(4)
run -all
source capture_common.tcl
finish_capture 1520 660 full
