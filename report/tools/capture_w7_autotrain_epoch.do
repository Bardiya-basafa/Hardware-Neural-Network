# Figure: tb_nn_autotrain XOR - one epoch of the sequencer: 4 training steps, 4 evaluations, S_CHECK.
vsim -onfinish stop -voptargs=+acc -gDATASET=XOR work.tb_nn_autotrain
configure wave -signalnamewidth 1
configure wave -namecolwidth 190
configure wave -valuecolwidth 60
configure wave -timelineunits ns
set D /tb_nn_autotrain/u_dut
add wave -label clk        /tb_nn_autotrain/clk
add wave -label go         /tb_nn_autotrain/go
add wave -label state      $D/state
add wave -label eval_pass  $D/eval_pass
add wave -label s_cnt      -radix unsigned $D/s_cnt
add wave -label x_base     -radix unsigned $D/x_base
add wave -label tr_start   $D/tr_start
add wave -label tr_train   $D/tr_train
add wave -label "trainer state" $D/u_trainer/state
add wave -label tr_done    $D/tr_done
add wave -label corr_cnt   -radix unsigned $D/corr_cnt
add wave -label err_max    -radix unsigned $D/err_max
add wave -label ep_cnt     -radix unsigned $D/ep_cnt
run 3 us
source capture_common.tcl
finish_capture 1520 420 {30ns 2250ns}
